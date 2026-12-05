#!/usr/bin/env python3
"""Zero-reencode H.264 LeRobot v2.1 packer for Soft_V10_ZeroBrake125 (100% >=12.5mm articulated clearance, CPU-only)."""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import time

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REF_INFO = Path("/data2/llj_imagewam_20261127/ag_soft_v10_zerobrake125/pretrained/ref_soft_info.json")
TASK = "flip the soft courier pouch on the conveyor belt so the shipping label faces upward"
CAMERAS = ("main", "wrist_left", "wrist_right")
CHUNKS_SIZE = 1000

PARQUET_SCHEMA = pa.schema([
    pa.field("observation.state", pa.list_(pa.float32(), 14)),
    pa.field("action", pa.list_(pa.float32(), 14)),
    pa.field("subgoal_prompt", pa.string()),
    pa.field("timestamp", pa.float32()),
    pa.field("frame_index", pa.int64()),
    pa.field("episode_index", pa.int64()),
    pa.field("index", pa.int64()),
    pa.field("task_index", pa.int64()),
])


def put_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def get_feature_stats(array: np.ndarray, axis: int | tuple[int, ...], keepdims: bool) -> dict[str, np.ndarray]:
    return {
        "min": np.min(array, axis=axis, keepdims=keepdims),
        "max": np.max(array, axis=axis, keepdims=keepdims),
        "mean": np.mean(array, axis=axis, keepdims=keepdims),
        "std": np.std(array, axis=axis, keepdims=keepdims),
        "count": np.array([len(array)]),
    }


def width_from_angle(a: np.ndarray) -> np.ndarray:
    return np.clip(0.145 - 2.0 * (0.064 * (1.0 - np.cos(a)) + 0.0582 * np.sin(a)), 0.0, 0.145)


def row_stats(values: np.ndarray, axes=0) -> dict:
    return {
        k: v.tolist()
        for k, v in get_feature_stats(values, axis=axes, keepdims=values.ndim == 1 or axes != 0).items()
    }


def extract_state_action_subgoals(ep_dir: Path, n_frames: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with np.load(ep_dir / "joints.npz", allow_pickle=False) as z:
        q = z["q"][:n_frames]
        ft = z["frame_tick"][:n_frames]
        idx = np.searchsorted(z["cmd_tick"], ft, side="right") - 1
        names = z["joint_names"].tolist()
        main_idx = names.index("left_main_joint")
        state = np.concatenate(
            [np.concatenate([q[:, i, :6], width_from_angle(q[:, i, main_idx])[:, None]], axis=1) for i in range(2)],
            axis=1,
        ).astype(np.float32)
        action = np.concatenate(
            [np.concatenate([z["q_cmd"][idx, i, :6], z["width_cmd"][idx, i, None]], axis=1) for i in range(2)],
            axis=1,
        ).astype(np.float32)
        if "subgoal_idx" in z.files and "subgoal_vocab" in z.files:
            vocab = [str(s) for s in z["subgoal_vocab"].tolist()]
            sidx = z["subgoal_idx"][:n_frames]
            subgoals = [vocab[int(k)] for k in sidx]
        else:
            subgoals = [TASK] * n_frames
    assert state.shape == (n_frames, 14) and action.shape == (n_frames, 14)
    assert np.isfinite(state).all() and np.isfinite(action).all()
    return state, action, subgoals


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


def pack_one(job: tuple[str, int, int, dict]) -> tuple[dict, dict]:
    staging_str, i, offset, meta = job
    staging = Path(staging_str)
    ep_dir = Path(meta["run"])
    n = int(meta["training_frames"])
    state, action, subgoals = extract_state_action_subgoals(ep_dir, n)
    chunk_dir = f"chunk-{i // CHUNKS_SIZE:03d}"
    name = f"episode_{i:06d}"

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
        pa.array(subgoals, type=pa.string()),
        pa.array(data["timestamp"], type=pa.float32()),
        pa.array(data["frame_index"], type=pa.int64()),
        pa.array(data["episode_index"], type=pa.int64()),
        pa.array(data["index"], type=pa.int64()),
        pa.array(data["task_index"], type=pa.int64()),
    ]
    pq.write_table(pa.Table.from_arrays(arrays, schema=PARQUET_SCHEMA), staging / f"data/{chunk_dir}/{name}.parquet")
    for cam in CAMERAS:
        key = f"observation.images.{cam}"
        src = ep_dir / f"{cam}.mp4"
        dst = staging / f"videos/{chunk_dir}/{key}/{name}.mp4"
        shape = (480, 640, 3) if cam == "main" else (240, 320, 3)
        stats[key] = video_stats_pyav(src, n, shape)
        shutil.copyfile(src, dst)
    entry = dict(meta, episode_index=i)
    return entry, stats


def pack_split(selected: list[dict], out_dir: Path, max_workers: int, tag: str) -> None:
    t0 = time.monotonic()
    out_dir = out_dir.resolve()
    staging = out_dir.parent / f".{out_dir.name}.staging_{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    total_eps = len(selected)
    total_chunks = max(1, (total_eps + CHUNKS_SIZE - 1) // CHUNKS_SIZE)
    for c in range(total_chunks):
        (staging / f"data/chunk-{c:03d}").mkdir(parents=True, exist_ok=True)
        for cam in CAMERAS:
            (staging / f"videos/chunk-{c:03d}/observation.images.{cam}").mkdir(parents=True, exist_ok=True)
    (staging / "meta").mkdir(parents=True, exist_ok=True)

    jobs, offset = [], 0
    for i, m in enumerate(selected):
        jobs.append((str(staging), i, offset, m))
        offset += int(m["training_frames"])

    out_rows = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool, \
            (staging / "meta/episodes.jsonl").open("w", encoding="utf-8") as ef, \
            (staging / "meta/episodes_stats.jsonl").open("w", encoding="utf-8") as sf:
        for entry, stats in pool.map(pack_one, jobs, chunksize=2):
            out_rows.append(entry)
            ef.write(json.dumps({"episode_index": entry["episode_index"], "tasks": [TASK], "length": entry["training_frames"]}) + "\n")
            sf.write(json.dumps({"episode_index": entry["episode_index"], "stats": stats}) + "\n")

    info = json.loads(REF_INFO.read_text())
    info.update(
        total_episodes=total_eps,
        total_frames=offset,
        total_videos=3 * total_eps,
        total_chunks=total_chunks,
        chunks_size=CHUNKS_SIZE,
        splits={"train": f"0:{total_eps}"},
    )
    put_json(staging / "meta/info.json", info)
    (staging / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": TASK}) + "\n", encoding="utf-8")
    put_json(staging / "meta/source_episodes.json", out_rows)
    staging.rename(out_dir)
    pc = Counter(m["pouch_id"] for m in selected)
    angs = [m["final_label_up_angle_deg"] for m in selected]
    print(f"[SOFT PACK {tag} COMPLETE] {out_dir} ({total_eps} eps, {offset} frames, mean_ang={sum(angs)/len(angs):.2f}deg, max_ang={max(angs):.2f}deg, {time.monotonic()-t0:.1f}s) pouches={dict(sorted(pc.items()))}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--train-output-dir", type=Path, required=True)
    ap.add_argument("--val-output-dir", type=Path, required=True)
    ap.add_argument("--val-per-pouch", type=int, default=1)
    ap.add_argument("--max-angle-deg", type=float, default=6.0)
    ap.add_argument("--clearance-audit-json", type=Path, default=None)
    ap.add_argument("--min-clearance-mm", type=float, default=12.0)
    ap.add_argument("--max-workers", type=int, default=12)
    args = ap.parse_args()

    clr_map = {}
    if args.clearance_audit_json and args.clearance_audit_json.is_file():
        audit = json.loads(args.clearance_audit_json.read_text())
        for row in audit.get("episodes", audit if isinstance(audit, list) else []):
            clr_map[str(row["episode_name"])] = float(row["min_mm"])

    seen_names = set()
    by_pouch: dict[str, list[dict]] = defaultdict(list)
    rejected_clr = 0
    for raw_dir in args.raw_dirs:
        if not raw_dir.is_dir():
            print(f"[WARN] Skipping missing dir {raw_dir}", flush=True)
            continue
        for ep_dir in sorted(raw_dir.glob("ep_*")):
            if ep_dir.name in seen_names:
                continue
            rp = ep_dir / "report.json"
            if not rp.is_file():
                continue
            d = json.loads(rp.read_text())
            if d.get("asset_split") != "seen":
                continue
            succ = bool(d.get("success"))
            ang = float(d.get("final_label_up_angle_deg", 999.0))
            ik_raw = d.get("ik_failures", 0)
            ik = sum(ik_raw.values()) if isinstance(ik_raw, dict) else int(ik_raw)
            on_belt = bool(d.get("final_on_belt", False))
            proj = d.get("final_main_cam_proj") or {}
            proj_ok = bool(proj.get("all_in_frame", proj.get("in_frame", True)))
            n_frames = int(d.get("recorded_frames", 0))
            if not (succ and ik == 0 and on_belt and proj_ok and ang < args.max_angle_deg and n_frames >= 80):
                continue
            if not all((ep_dir / f"{c}.mp4").is_file() and (ep_dir / f"{c}.mp4").stat().st_size > 10000 for c in CAMERAS):
                continue
            if clr_map and ep_dir.name in clr_map and clr_map[ep_dir.name] < args.min_clearance_mm:
                rejected_clr += 1
                continue
            seen_names.add(ep_dir.name)
            by_pouch[d["pouch_id"]].append({
                "run": str(ep_dir.resolve()),
                "episode_name": ep_dir.name,
                "seed": int(d["seed"]),
                "pouch_id": d["pouch_id"],
                "asset_split": "seen",
                "face_init": d["face_init"],
                "stage1_decision": d.get("stage1_decision", "FACE_DOWN_FLIP"),
                "final_label_up_angle_deg": round(ang, 3),
                "total_frames": n_frames,
                "training_frames": n_frames,
                "instruction": TASK,
                "strict_min_mm": clr_map.get(ep_dir.name),
            })

    train_eps, val_eps = [], []
    for pouch in sorted(by_pouch.keys()):
        rows = sorted(by_pouch[pouch], key=lambda r: r["seed"])
        # Hold out the last val_per_pouch episodes per pouch for disjoint val
        n_val = min(args.val_per_pouch, max(0, len(rows) - 1))
        val_eps.extend(rows[-n_val:] if n_val > 0 else [])
        train_eps.extend(rows[:-n_val] if n_val > 0 else rows)

    print(f"[FILTER] total={len(train_eps)+len(val_eps)} train={len(train_eps)} val={len(val_eps)} rejected_clr={rejected_clr} pouches={len(by_pouch)}", flush=True)
    assert len(train_eps) >= 100 and len(val_eps) >= 5, f"Too few episodes: train={len(train_eps)} val={len(val_eps)}"

    pack_split(train_eps, args.train_output_dir, args.max_workers, "TRAIN")
    pack_split(val_eps, args.val_output_dir, args.max_workers, "VAL")


if __name__ == "__main__":
    main()
