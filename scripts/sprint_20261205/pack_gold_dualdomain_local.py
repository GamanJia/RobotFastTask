#!/usr/bin/env python3
"""Self-contained CPU-only Dual-Domain (L40 + A40) packer for Cloth Gold-RFT rollouts -> LeRobot v2.1 + nonidle cache."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def get_feature_stats(array: np.ndarray, axis: int | tuple[int, ...], keepdims: bool) -> dict[str, np.ndarray]:
    return {
        "min": np.min(array, axis=axis, keepdims=keepdims),
        "max": np.max(array, axis=axis, keepdims=keepdims),
        "mean": np.mean(array, axis=axis, keepdims=keepdims),
        "std": np.std(array, axis=axis, keepdims=keepdims),
        "count": np.array([len(array)], dtype=np.int64),
    }

REF_GP = Path("/data1/zw/robotics/llj/data/cloth_unified_v1/train")
REF_SRC = Path("/data1/zw/robotics/llj/data/cloth_unified_v1/train/meta/source_episodes.json")
TASK = "flatten the garment on the conveyor"
CAMERAS = ("main", "wrist_left", "wrist_right")
CHUNKS_SIZE = 1000
JOINT_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER_IDX = [6, 13]

EXPERT6_SEEDS = {171904897, 191800983, 171903567, 191905271, 171904727, 191905052}
HARD8_SEEDS_OFFICIAL = {171904105, 191901413, 171902811, 191901074, 171902281, 191903341, 171901385, 191906885}
HARD8_EXTRA_GUARD = {191902281}
BLIND12_SEEDS = set(range(2026112801, 2026112813))
EXCLUDED_ALL_SEEDS = EXPERT6_SEEDS | HARD8_SEEDS_OFFICIAL | BLIND12_SEEDS | HARD8_EXTRA_GUARD

PARQUET_SCHEMA = pa.schema([
    pa.field("observation.state", pa.list_(pa.float32(), 14)),
    pa.field("action", pa.list_(pa.float32(), 14)),
    pa.field("timestamp", pa.float32()),
    pa.field("frame_index", pa.int64()),
    pa.field("episode_index", pa.int64()),
    pa.field("index", pa.int64()),
    pa.field("task_index", pa.int64()),
    pa.field("subgoal_prompt", pa.string()),
])


def put_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def width_from_angle(a: np.ndarray) -> np.ndarray:
    return np.clip(0.145 - 2.0 * (0.064 * (1.0 - np.cos(a)) + 0.0582 * np.sin(a)), 0.0, 0.145)


def cloth_key(npz_path: Path) -> str:
    with np.load(npz_path, allow_pickle=False) as st:
        return hashlib.sha256(st["nodal_state"][0, :, :3].tobytes()).hexdigest()


def row_stats(values: np.ndarray, axes=0) -> dict:
    return {
        k: v.tolist()
        for k, v in get_feature_stats(values, axis=axes, keepdims=values.ndim == 1 or axes != 0).items()
    }


def get_labels(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        dt_s = float(z["dt_s"])
        assert abs(dt_s - 1.0 / 90.0) < 1e-6, f"{path}: bad dt_s={dt_s}"
        ticks, ct = z["frame_tick"], z["cmd_tick"]
        assert len(ticks) > 0 and (np.diff(ticks) > 0).all() and (np.diff(ct) > 0).all()
        applied = np.searchsorted(ct, ticks, side="right") - 1
        assert applied.min() >= 0
        assert z["arms"].tolist() == ["Left", "Right"]
        q, cmd, width = z["q"], z["q_cmd"][applied], z["width_cmd"][applied]
        main_idx = z["joint_names"].tolist().index("left_main_joint")
        states = np.concatenate(
            [q[:, :, :6], width_from_angle(q[:, :, main_idx])[..., None]], axis=2
        )
        actions = np.concatenate([cmd[:, :, :6], width[..., None]], axis=2)
        state = states.reshape(len(ticks), 14).astype(np.float32)
        action = actions.reshape(len(ticks), 14).astype(np.float32)
        assert np.isfinite(state).all() and np.isfinite(action).all()
    return state, action


def video_stats_pyav(src: Path, n: int, shape: tuple[int, int, int]) -> dict:
    wanted = set(np.rint(np.linspace(0, n - 1, 12)).astype(int))
    frames = []
    cnt = 0
    with av.open(str(src)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if cnt in wanted:
                arr = frame.to_ndarray(format="rgb24")
                assert arr.shape == shape, f"{src} frame {cnt}: shape {arr.shape} != {shape}"
                frames.append(arr.transpose(2, 0, 1))
            cnt += 1
    assert cnt == n, f"{src}: decoded {cnt} frames != {n}"
    out = get_feature_stats(np.stack(frames), axis=(0, 2, 3), keepdims=True)
    return {k: (v if k == "count" else np.squeeze(v / 255.0, axis=0)).tolist() for k, v in out.items()}


def make_gold_episode(job: tuple[str, int, int, dict]) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    dataset_str, i, offset, source = job
    dataset = Path(dataset_str)
    src = Path(source["resolved_case_dir"])
    state, action = get_labels(src / "joints.npz")
    n = len(state)
    assert n == int(source["training_frames"]), f"Frame mismatch for {src}: {n} != {source['training_frames']}"
    assert float(source.get("min_gripper_clearance_mm", 0.0)) >= 8.0, f"Clearance < 8mm in {src}"

    gtype = source["garment_type"]
    prompt_str = (
        "flatten the short sleeve garment on the conveyor"
        if gtype == "short"
        else "flatten the long sleeve garment on the conveyor"
    )
    entry = dict(
        source,
        episode_index=i,
        run=str(src),
        source=str(src),
        source_pool=source.get("domain_tag", "gold_rft_dualdomain"),
        dataset_variant=f"gold_rft_{gtype}",
        instruction=TASK,
        subgoal_prompt=prompt_str,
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
    arrays = [
        pa.array(state.tolist(), type=pa.list_(pa.float32(), 14)),
        pa.array(action.tolist(), type=pa.list_(pa.float32(), 14)),
        pa.array(data["timestamp"], type=pa.float32()),
        pa.array(data["frame_index"], type=pa.int64()),
        pa.array(data["episode_index"], type=pa.int64()),
        pa.array(data["index"], type=pa.int64()),
        pa.array(data["task_index"], type=pa.int64()),
        pa.array([prompt_str] * n, type=pa.string()),
    ]
    name = f"episode_{i:06d}"
    pq.write_table(
        pa.Table.from_arrays(arrays, schema=PARQUET_SCHEMA),
        dataset / f"data/{chunk_dir}/{name}.parquet",
    )
    for camera in CAMERAS:
        key = f"observation.images.{camera}"
        video = src / f"{camera}.mp4"
        target = dataset / f"videos/{chunk_dir}/{key}/{name}.mp4"
        shape = (480, 640, 3) if camera == "main" else (240, 320, 3)
        stats[key] = video_stats_pyav(video, n, shape)
        shutil.copyfile(video, target)
    return entry, stats, state, action


def remap_path(p_str: str, remaps: list[tuple[str, str]]) -> str:
    for old, new in remaps:
        if p_str.startswith(old):
            return new + p_str[len(old):]
    return p_str


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, action="append", required=True)
    ap.add_argument("--path-remap", type=str, action="append", default=[], help="OLD_PREFIX=NEW_PREFIX")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--dataset-name", type=str, required=True)
    ap.add_argument("--nonidle-out", type=Path, required=True)
    ap.add_argument("--post-laydown-s", type=float, default=1.2)
    ap.add_argument("--garment-type-filter", choices=("all", "short", "long"), default="all")
    ap.add_argument("--max-workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.monotonic()
    remaps: list[tuple[str, str]] = []
    for item in args.path_remap:
        old, new = item.split("=", 1)
        remaps.append((old, new))

    train_seeds: set[int] = set()
    train_hashes: set[str] = set()
    if REF_SRC.is_file():
        for row in json.loads(REF_SRC.read_text()):
            if "seed" in row:
                train_seeds.add(int(row["seed"]))
            h = row.get("cloth_position_sha256") or row.get("initial_position_sha256")
            if h:
                train_hashes.add(str(h))

    raw_eps: list[dict] = []
    seen_seeds: set[int] = set()
    seen_hashes: set[str] = set()
    for mp in args.manifest:
        m = json.loads(mp.read_text())
        domain_tag = "l40" if "l40" in str(mp).lower() or "69" in str(mp).lower() else "a40"
        for e in m.get("gold_episodes", []):
            if not e.get("is_gold") or not e.get("media_ok", True) or e.get("safety_stop", False):
                continue
            if args.garment_type_filter != "all" and e.get("garment_type") != args.garment_type_filter:
                continue
            s = int(e["seed"])
            h = str(e["cloth_position_sha256"])
            assert s not in EXCLUDED_ALL_SEEDS, f"LEAKAGE: seed {s} in EXCLUDED_ALL_SEEDS!"
            assert s not in train_seeds, f"LEAKAGE: seed {s} in cloth_unified_v1 train!"
            assert h not in train_hashes, f"LEAKAGE: cloth hash {h} in cloth_unified_v1 train!"
            if s in seen_seeds or h in seen_hashes:
                continue
            rc = Path(remap_path(str(e["case_dir"]), remaps))
            assert (rc / "joints.npz").is_file(), f"Missing joints.npz at {rc}"
            bss = rc / "belt_start_state.npz"
            if bss.is_file():
                assert cloth_key(bss) == h, f"Cloth hash mismatch in {bss}"
            e_copy = dict(e)
            e_copy["resolved_case_dir"] = str(rc)
            e_copy["domain_tag"] = domain_tag
            seen_seeds.add(s)
            seen_hashes.add(h)
            raw_eps.append(e_copy)

    assert len(raw_eps) > 0, "No valid gold episodes found!"
    raw_eps.sort(key=lambda x: (int(x["seed"]), int(x.get("draw_idx", 0))))

    dest = args.out_root.resolve()
    destination = dest / args.dataset_name
    staging = dest / f".{args.dataset_name}.staging_{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    if destination.exists():
        shutil.rmtree(destination)

    total_eps = len(raw_eps)
    total_chunks = max(1, (total_eps + CHUNKS_SIZE - 1) // CHUNKS_SIZE)
    for c in range(total_chunks):
        (staging / f"data/chunk-{c:03d}").mkdir(parents=True, exist_ok=True)
        for cam in CAMERAS:
            (staging / f"videos/chunk-{c:03d}/observation.images.{cam}").mkdir(parents=True, exist_ok=True)
    (staging / "meta").mkdir(parents=True, exist_ok=True)

    jobs = []
    offset = 0
    for i, e in enumerate(raw_eps):
        n = int(e["training_frames"])
        jobs.append((str(staging), i, offset, e))
        offset += n

    output, manifest_rows, nonidle_map = [], [], {}
    tot_raw = tot_kept = 0
    with ProcessPoolExecutor(max_workers=args.max_workers) as pool, \
            (staging / "meta/episodes_stats.jsonl").open("w", encoding="utf-8") as stats_file, \
            (staging / "meta/episodes.jsonl").open("w", encoding="utf-8") as episodes_file:
        for entry, stats, state, action in pool.map(make_gold_episode, jobs, chunksize=1):
            i, n = entry["episode_index"], len(state)
            output.append(entry)
            episodes_file.write(json.dumps(dict(episode_index=i, tasks=[TASK], length=n)) + "\n")
            stats_file.write(json.dumps(dict(episode_index=i, stats=stats)) + "\n")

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
                "domain_tag": entry.get("domain_tag", "?"),
                "garment_type": entry["garment_type"],
                "garment_name": entry["garment_name"],
                "material": entry["material"],
                "body_cov": float(entry["endpoint_body_coverage"]),
                "whole_cov": float(entry["endpoint_whole_coverage"]),
                "t_laydown": float(t_lay) if t_lay is not None else None,
                "min_gripper_clearance_mm": float(entry["min_gripper_clearance_mm"]),
                "cloth_sha256": entry["cloth_position_sha256"],
                "training_frames": int(n),
                "kept_active_frames": int(keep_end),
            })

    meta = json.loads((REF_GP / "meta/info.json").read_text())
    meta.setdefault("features", {})["subgoal_prompt"] = {"dtype": "string", "shape": [1], "names": None}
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
        "anti_leakage_overlap_unified_train": 0,
        "garment_counts": dict(Counter(r["garment_name"] for r in manifest_rows)),
        "domain_counts": dict(Counter(r["domain_tag"] for r in manifest_rows)),
        "mean_body_cov": round(sum(r["body_cov"] for r in manifest_rows) / max(1, len(manifest_rows)), 4),
        "episodes": manifest_rows,
    }
    put_json(staging / "meta/gold_rft_manifest.json", clean_manifest)
    staging.rename(destination)
    put_json(dest / "gold_rft_manifest.json", clean_manifest)

    nonidle_payload = {
        "meta": {
            "train_root": str(destination),
            "post_laydown_s": args.post_laydown_s,
            "num_episodes": total_eps,
            "held_out_overlap": 0,
            "train_unified_overlap": 0,
            "total_raw_frames": tot_raw,
            "total_kept_frames": tot_kept,
            "kept_ratio": round(tot_kept / max(1, tot_raw), 4),
        },
        "episodes": nonidle_map,
    }
    put_json(args.nonidle_out, nonidle_payload)
    print(
        f"[PACK COMPLETE] {destination} ({total_eps} eps, garments={clean_manifest['garment_counts']}, "
        f"domains={clean_manifest['domain_counts']}, mean_cov={clean_manifest['mean_body_cov']*100:.2f}%, "
        f"{offset} raw frames, {tot_kept} kept active, {time.monotonic()-t0:.1f}s) -> {args.nonidle_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
