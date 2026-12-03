#!/usr/bin/env python3
"""Build ImageWAM caches for top_mixed_1269_train on CPU (ZERO GPU usage):
  1. /data2/llj_imagewam_20261127/caches/ur3_nonidle_ranges_1269.json
  2. /data2/llj_imagewam_20261127/caches/ur3_dataset_stats_1269.json

Then runs a CPU-only RobotVideoDataset smoke test across both chunk-000 and chunk-001.
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "2"

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff")
sys.path.insert(0, str(ROOT / "third_party/ImageWAM/src"))

from omegaconf import OmegaConf
from hydra.utils import instantiate
from imagewam.datasets.lerobot.utils.normalizer import save_dataset_stats_to_json

JOINT_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER_IDX = [6, 13]
EXCLUDED_26 = {
    171904897, 191800983, 171903567, 191905271, 171904727, 191905052,
    171904105, 191901413, 171902811, 191901074, 171902281, 191903341, 171901385, 191906885,
    *range(2026112801, 2026112813),
}


def build_nonidle(train_root: Path, out_path: Path, motion_eps: float = 1e-3, settle_margin: int = 4) -> None:
    info = json.loads((train_root / "meta/info.json").read_text())
    chunks_size = int(info.get("chunks_size", 1000))
    src = json.loads((train_root / "meta/source_episodes.json").read_text())
    for ep in src:
        seed = int(ep["seed"])
        assert seed not in EXCLUDED_26, f"LEAKAGE: {seed}"

    eps = [
        json.loads(line)
        for line in (train_root / "meta/episodes.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(eps) == len(src)

    episodes_map: dict[str, list[list[int]]] = {}
    total_raw = 0
    total_kept = 0
    trimmed_list: list[int] = []

    for ep in eps:
        eid = int(ep["episode_index"])
        L = int(ep["length"])
        total_raw += L
        cidx = eid // chunks_size
        pq_path = train_root / "data" / f"chunk-{cidx:03d}" / f"episode_{eid:06d}.parquet"
        tb = pq.read_table(pq_path, columns=["action"])
        A = np.stack(tb["action"].to_pylist()).astype(np.float32)
        assert len(A) == L
        dj = np.abs(np.diff(A[:, JOINT_IDX], axis=0)).max(axis=1)
        dg = np.abs(np.diff(A[:, GRIPPER_IDX], axis=0)).max(axis=1)
        moving = np.where((dj > motion_eps) | (dg > motion_eps))[0]
        motion_end = int(moving[-1]) + 2 if len(moving) else L
        keep_end = min(L, motion_end + settle_margin)
        episodes_map[str(eid)] = [[0, keep_end]]
        total_kept += keep_end
        trimmed_list.append(L - keep_end)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "train_root": str(train_root),
            "motion_eps": motion_eps,
            "settle_margin": settle_margin,
            "num_episodes": len(eps),
            "held_out_overlap": 0,
            "total_raw_frames": total_raw,
            "total_kept_frames": total_kept,
            "kept_ratio": round(total_kept / total_raw, 4),
            "trimmed_per_ep_min_med_max": [
                int(min(trimmed_list)),
                float(np.median(trimmed_list)),
                int(max(trimmed_list)),
            ],
        },
        "episodes": episodes_map,
    }
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    print(
        f"[OK] Wrote {out_path}: {len(eps)} eps (0/26 excluded), "
        f"kept {total_kept}/{total_raw} frames ({total_kept / total_raw * 100:.1f}%), "
        f"trimmed min/med/max={payload['meta']['trimmed_per_ep_min_med_max']}",
        flush=True,
    )


def build_dataset_stats_and_smoke(config_path: Path, stats_out: Path) -> None:
    t0 = time.monotonic()
    cfg = OmegaConf.load(str(config_path))
    # Wrap under `data` so `${data.train.*}` interpolations resolve identically to Hydra
    root_cfg = OmegaConf.create({"data": cfg})
    train_cfg = OmegaConf.to_container(root_cfg.data.train, resolve=True)
    train_cfg["pretrained_norm_stats"] = None  # Force fresh computation from 1269 episodes
    train_cfg_oc = OmegaConf.create(train_cfg)

    print("Instantiating RobotVideoDataset (CPU-only) to compute exact ImageWAM stats...", flush=True)
    import shutil, tempfile
    from imagewam.utils import misc
    with tempfile.TemporaryDirectory() as tmpd:
        orig_get_work_dir = misc.get_work_dir
        misc.get_work_dir = lambda: tmpd
        try:
            ds = instantiate(train_cfg_oc)
            generated = Path(tmpd) / "dataset_stats.json"
            assert generated.is_file(), f"Expected {generated}"
            stats_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(generated, stats_out)
            stats = json.loads(stats_out.read_text())
            print(
                f"[OK] Saved {stats_out}: num_episodes={stats['num_episodes']}, "
                f"num_transition={stats['num_transition']} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )

            # Now re-instantiate with the saved pretrained_norm_stats (exact training config!) and smoke-test samples!
            print("Running ImageWAM RobotVideoDataset CPU smoke test across chunk-000 & chunk-001...", flush=True)
            train_cfg_live = OmegaConf.create(OmegaConf.to_container(root_cfg.data.train, resolve=True))
            ds_live = instantiate(train_cfg_live)
            n_total = len(ds_live)
            assert n_total > 100000, f"Unexpected dataset len: {n_total}"
            # Sample indices from start (chunk-000), middle (chunk-000), and end (chunk-001, ep 1000..1268)
            test_indices = [0, 500, n_total // 2, n_total - 5000, n_total - 1]
            for idx in test_indices:
                sample = ds_live[idx]
                for k, v in sample.items():
                    if torch.is_tensor(v):
                        assert torch.isfinite(v).all(), f"Non-finite in sample[{idx}]['{k}']"
                if idx in (0, n_total - 1):
                    shapes = {k: tuple(v.shape) if torch.is_tensor(v) else type(v).__name__ for k, v in sample.items()}
                    print(f"  sample[{idx}] shapes: {shapes}", flush=True)
            print(f"[OK] ImageWAM CPU smoke test PASSED ({len(test_indices)} samples across chunk-000 & chunk-001, len={n_total})", flush=True)
        finally:
            misc.get_work_dir = orig_get_work_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train-root",
        type=Path,
        default=ROOT / "data/lerobot/top_mixed_1269_20261128/top_mixed_1269_train",
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=ROOT / "experiments/imagewam_20261127/configs/data/ur3_conveyor_1269.yaml",
    )
    ap.add_argument(
        "--nonidle-out",
        type=Path,
        default=Path("/data2/llj_imagewam_20261127/caches/ur3_nonidle_ranges_1269.json"),
    )
    ap.add_argument(
        "--stats-out",
        type=Path,
        default=Path("/data2/llj_imagewam_20261127/caches/ur3_dataset_stats_1269.json"),
    )
    args = ap.parse_args()

    build_nonidle(args.train_root, args.nonidle_out)
    build_dataset_stats_and_smoke(args.config, args.stats_out)


if __name__ == "__main__":
    main()
