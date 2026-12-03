#!/usr/bin/env python3
"""Pack Gold Coverage-Reward Self-Rollouts into a standalone LeRobot v2.1 dataset + ImageWAM non-idle cache.

Strictly CPU-only (ZERO GPU usage), strictly anti-leakage verified:
  - Asserts 0 overlap (both seed AND cloth_position_sha256) against all 26 official excluded
    scenes (`expert6 + hard8 + blind12`, plus typo-guard 191902281) AND all 1,269 episodes in
    `top_mixed_1269_train`.
  - Verifies every episode passes the strict Gold Coverage-Reward gate + 3-cam MP4 & joints.npz
    frame-alignment check.
  - Builds ImageWAM `nonidle_ranges` trimmed cleanly to `min(L, motion_end + 4, round((t_laydown + 1.2) * 30))`
    so full grasp + flatten + release + retract are kept without post-retract policy jitter, while
    keeping full 254-frame MP4s so 49-frame endpoint windows never hit boundary padding!
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
REF_1269 = ROOT / "data/lerobot/top_mixed_1269_20261128/top_mixed_1269_train"
TASK = "flatten the garment on the conveyor"
CAMERAS = ("main", "wrist_left", "wrist_right")
CHUNKS_SIZE = 1000
JOINT_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER_IDX = [6, 13]

sys.path.insert(0, str(ROOT / "code/tools"))
sys.path.insert(0, str(ROOT / "experiments/ur3_cov65_20261127"))
from build_top_mixed_1269 import (
    EXCLUDED_26_OFFICIAL,
    EXCLUDED_ALL_SEEDS,
    SCHEMA,
    cloth_key,
    collect_excluded_cloth_hashes,
    get_labels,
    put_json,
    row_stats,
    video_stats,
)


def make_gold_episode(job: tuple[str, int, int, dict]) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    cv2.setNumThreads(1)
    dataset_str, i, offset, source = job
    dataset = Path(dataset_str)
    src = Path(source["case_dir"])
    state, action = get_labels(src / "joints.npz")
    n = len(state)
    assert n == int(source["training_frames"]), f"Frame mismatch for {src}: {n} != {source['training_frames']}"
    assert source.get("min_gripper_clearance_mm", 0.0) >= 8.0, f"Clearance below 8.0mm in {src}"

    entry = dict(
        source,
        episode_index=i,
        run=str(src),
        source=str(src),
        source_pool="gold_rft_unscreened",
        dataset_variant=f"gold_rft_{source['garment_type']}",
        instruction=TASK,
        asset_split="seen",
    )

    chunk_idx = i // CHUNKS_SIZE
    chunk_dir = f"chunk-{chunk_idx:03d}"
    data = {
        "observation.state": state,
        "action": action,
        "timestamp": np.arange(n, dtype=np.float32) / 30.0,
        "frame_index": np.arange(n, dtype=np.int64),
        "episode_index": np.full(n, i, dtype=np.int64),
        "index": np.arange(offset, offset + n, dtype=np.int64),
        "task_index": np.zeros(n, dtype=np.int64),
    }
    stats = {k: row_stats(v) for k, v in data.items()}
    arrays = [pa.array(data[field.name].tolist(), type=field.type) for field in SCHEMA]
    name = f"episode_{i:06d}"
    pq.write_table(
        pa.Table.from_arrays(arrays, schema=SCHEMA),
        dataset / f"data/{chunk_dir}/{name}.parquet",
    )
    for camera in CAMERAS:
        key = f"observation.images.{camera}"
        video = src / f"{camera}.mp4"
        target = dataset / f"videos/{chunk_dir}/{key}/{name}.mp4"
        shape = (480, 640, 3) if camera == "main" else (240, 320, 3)
        stats[key] = video_stats(video, n, shape)
        shutil.copyfile(video, target)
    return entry, stats, state, action


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, action="append", required=True, help="Path(s) to gold_rft_manifest.json (repeatable)")
    ap.add_argument("--out-root", type=Path, required=True, help="Output root dir (e.g. data/lerobot/ur3_gold_rft_20261129)")
    ap.add_argument("--dataset-name", type=str, default="ur3_gold_rft_train")
    ap.add_argument("--nonidle-out", type=Path, default=Path("/data2/llj_imagewam_20261127/caches/ur3_nonidle_ranges_gold_rft.json"))
    ap.add_argument("--post-laydown-s", type=float, default=1.2, help="Keep frames up to t_laydown_s + this margin")
    ap.add_argument("--max-workers", type=int, default=16)
    args = ap.parse_args()

    golds = []
    for mp in args.manifest:
        manifest = json.loads(mp.read_text())
        golds.extend(list(manifest.get("gold_episodes", [])))
    assert len(golds) > 0, f"No gold episodes in {args.manifest}"

    # Strict anti-leakage audit
    excluded_cloth = collect_excluded_cloth_hashes()
    src1269 = json.loads((REF_1269 / "meta/source_episodes.json").read_text())
    train1269_seeds = {int(ep["seed"]) for ep in src1269}
    train1269_cloth = {str(ep["cloth_position_sha256"]) for ep in src1269 if ep.get("cloth_position_sha256")}

    seen_seeds: set[int] = set()
    seen_cloth: set[str] = set()
    entries: list[dict] = []
    for g in golds:
        seed = int(g["seed"])
        case_dir = Path(g["case_dir"])
        assert g.get("is_gold") is True and g.get("media_ok") is True, f"Non-gold entry: {seed}"
        assert seed not in EXCLUDED_ALL_SEEDS, f"LEAKAGE seed in 26 excluded: {seed}"
        assert seed not in train1269_seeds, f"Duplicate seed in 1269: {seed}"
        assert seed not in seen_seeds, f"Duplicate seed in gold manifest: {seed}"
        ck = cloth_key(case_dir / "belt_start_state.npz")
        assert ck not in excluded_cloth, f"LEAKAGE cloth hash {ck} matches {excluded_cloth[ck]}"
        assert ck not in train1269_cloth, f"Duplicate cloth hash in 1269: {seed}"
        assert ck not in seen_cloth, f"Duplicate cloth hash in gold manifest: {seed}"
        seen_seeds.add(seed)
        seen_cloth.add(ck)
        entries.append(g)

    print(
        f"[anti-leakage PASSED] {len(entries)} unique GOLD episodes verified: "
        f"0/26 eval+blind overlap, 0/1269 train overlap. "
        f"garments={dict(Counter(e['garment_name'] for e in entries))} "
        f"champions={dict(Counter(e['champion'] for e in entries))}",
        flush=True,
    )

    dest = args.out_root.resolve()
    destination = dest / args.dataset_name
    staging = dest / f".{args.dataset_name}.staging"
    if staging.exists():
        shutil.rmtree(staging)
    if destination.exists():
        shutil.rmtree(destination)

    total_eps = len(entries)
    total_chunks = math.ceil(total_eps / CHUNKS_SIZE)
    (staging / "meta").mkdir(parents=True)
    for c in range(total_chunks):
        cdir = f"chunk-{c:03d}"
        (staging / f"data/{cdir}").mkdir(parents=True)
        for cam in CAMERAS:
            (staging / f"videos/{cdir}/observation.images.{cam}").mkdir(parents=True)

    jobs, offset = [], 0
    for i, entry in enumerate(entries):
        jobs.append((str(staging), i, offset, entry))
        offset += int(entry["training_frames"])

    output = []
    manifest_rows = []
    t0 = time.monotonic()
    nonidle_map: dict[str, list[list[int]]] = {}
    tot_raw = tot_kept = 0
    with ProcessPoolExecutor(max_workers=args.max_workers) as pool, \
            (staging / "meta/episodes_stats.jsonl").open("w", encoding="utf-8") as stats_file, \
            (staging / "meta/episodes.jsonl").open("w", encoding="utf-8") as episodes_file:
        for entry, stats, state, action in pool.map(make_gold_episode, jobs, chunksize=2):
            i, n = entry["episode_index"], len(state)
            output.append(entry)
            episodes_file.write(json.dumps(dict(episode_index=i, tasks=[TASK], length=n)) + "\n")
            stats_file.write(json.dumps(dict(episode_index=i, stats=stats)) + "\n")

            # Compute clean non-idle range capped at t_laydown + post_laydown_s
            dj = np.abs(np.diff(action[:, JOINT_IDX], axis=0)).max(axis=1)
            dg = np.abs(np.diff(action[:, GRIPPER_IDX], axis=0)).max(axis=1)
            moving = np.where((dj > 1e-3) | (dg > 1e-3))[0]
            motion_end = int(moving[-1]) + 2 if len(moving) else n
            t_lay = entry.get("t_laydown_s")
            lay_cap = int(round((float(t_lay) + args.post_laydown_s) * 30.0)) if t_lay is not None else n
            keep_end = max(30, min(n, motion_end + 4, lay_cap))
            nonidle_map[str(i)] = [[0, keep_end]]
            tot_raw += n
            tot_kept += keep_end
            manifest_rows.append({
                "episode_index": int(i),
                "seed": int(entry["seed"]),
                "garment_type": entry["garment_type"],
                "garment_name": entry["garment_name"],
                "material": entry["material"],
                "champion": entry["champion"],
                "body_cov": float(entry["endpoint_body_coverage"]),
                "whole_cov": float(entry["endpoint_whole_coverage"]),
                "t_laydown": float(t_lay) if t_lay is not None else None,
                "min_gripper_clearance_mm": float(entry["min_gripper_clearance_mm"]),
                "cloth_sha256": entry["cloth_position_sha256"],
                "training_frames": int(n),
                "kept_active_frames": int(keep_end),
            })
            if (i + 1) % 25 == 0 or (i + 1) == total_eps:
                print(f"[{args.dataset_name}] {i + 1}/{total_eps} ({time.monotonic() - t0:.1f}s)", flush=True)

    meta = json.loads((REF_1269 / "meta/info.json").read_text())
    meta.update(
        total_episodes=total_eps,
        total_frames=offset,
        total_videos=3 * total_eps,
        total_chunks=total_chunks,
        chunks_size=CHUNKS_SIZE,
        splits={"train": f"0:{total_eps}"},
    )
    put_json(staging / "meta/info.json", meta)
    (staging / "meta/tasks.jsonl").write_text(json.dumps(dict(task_index=0, task=TASK)) + "\n", encoding="utf-8")
    put_json(staging / "meta/source_episodes.json", output)

    clean_manifest = {
        "dataset_name": args.dataset_name,
        "dataset_path": str(destination),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_episodes": total_eps,
        "total_raw_frames": tot_raw,
        "total_kept_active_frames": tot_kept,
        "anti_leakage_overlap_26": 0,
        "anti_leakage_overlap_1269": 0,
        "garment_counts": dict(Counter(r["garment_name"] for r in manifest_rows)),
        "champion_counts": dict(Counter(r["champion"] for r in manifest_rows)),
        "mean_body_cov": round(sum(r["body_cov"] for r in manifest_rows) / max(1, len(manifest_rows)), 4),
        "episodes": manifest_rows,
    }
    put_json(staging / "meta/gold_rft_manifest.json", clean_manifest)
    staging.rename(destination)
    put_json(dest / "gold_rft_manifest.json", clean_manifest)

    # Create openpi-compatible loader_views/local/<dataset_name> symlink for Lead C cross-track reuse
    lv_local = dest / "loader_views/local"
    lv_local.mkdir(parents=True, exist_ok=True)
    lv_link = lv_local / args.dataset_name
    if lv_link.is_symlink() or lv_link.exists():
        lv_link.unlink()
    lv_link.symlink_to(destination)

    nonidle_payload = {
        "meta": {
            "train_root": str(destination),
            "post_laydown_s": args.post_laydown_s,
            "num_episodes": total_eps,
            "held_out_overlap": 0,
            "train_1269_overlap": 0,
            "total_raw_frames": tot_raw,
            "total_kept_frames": tot_kept,
            "kept_ratio": round(tot_kept / max(1, tot_raw), 4),
        },
        "episodes": nonidle_map,
    }
    put_json(args.nonidle_out, nonidle_payload)
    print(
        f"[PACK COMPLETE] {destination} ({total_eps} eps, {offset} raw frames, {tot_kept} kept active frames) "
        f"& {args.nonidle_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
