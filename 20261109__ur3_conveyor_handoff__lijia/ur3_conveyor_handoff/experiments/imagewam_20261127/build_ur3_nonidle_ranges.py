#!/usr/bin/env python3
"""Build leak-free active-frame non-idle ranges JSON for UR3 top_mixed_400_train.

Combines:
1. ur3_sa_labels.npz active stages (stages < 4, i.e. positive=True)
2. Actual robot motion completion (last frame where joint or gripper delta > 1e-3),
   plus a small settle margin (`--settle-margin`, default 4 frames),
so that BOTH active garment flattening AND full arm retraction out of camera view
are 100% preserved while trimming ~20 frames/ep of pure zero-motion trailing hold.

Strictly verifies 0/14 overlap with the held-out evaluation seeds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq


HELD_OUT_SEEDS = {
    171901385,
    171902281,
    171902811,
    171903567,
    171904105,
    171904727,
    171904897,
    191800983,
    191901074,
    191901413,
    191903341,
    191905052,
    191905271,
    191906885,
}
JOINT_IDX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER_IDX = [6, 13]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train-root",
        type=Path,
        default=Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/data/lerobot/top_mixed_400_20261123/top_mixed_400_train"),
    )
    ap.add_argument(
        "--sa-labels",
        type=Path,
        default=Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/ur3_cov65_20261127/data_bundle_p2/ur3_sa_labels.npz"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/data2/llj_imagewam_20261127/caches/ur3_nonidle_ranges.json"),
    )
    ap.add_argument("--motion-eps", type=float, default=1e-3)
    ap.add_argument("--settle-margin", type=int, default=4)
    args = ap.parse_args()

    # Anti-leakage check on source_episodes.json
    src = json.loads((args.train_root / "meta" / "source_episodes.json").read_text())
    for ep in src:
        seed = int(ep["seed"])
        assert seed not in HELD_OUT_SEEDS, f"LEAKAGE: held-out seed {seed} in train_root"
    assert len(src) == 400, f"Expected 400 episodes, got {len(src)}"

    eps = [
        json.loads(line)
        for line in (args.train_root / "meta" / "episodes.jsonl").read_text().splitlines()
        if line.strip()
    ]
    sa = np.load(args.sa_labels, allow_pickle=True)
    ep_ids = sa["episode_ids"]
    pos = sa["positive"]

    episodes_map: dict[str, list[list[int]]] = {}
    total_raw = 0
    total_kept = 0
    trimmed_list: list[int] = []

    for ep in eps:
        eid = int(ep["episode_index"])
        L = int(ep["length"])
        total_raw += L

        # Active end from SA labels (stages < 4)
        m = ep_ids == eid
        assert int(m.sum()) == L, f"SA length mismatch for episode {eid}"
        sa_active_end = int(pos[m].sum())

        # Active motion end from parquet action trajectories (includes full arm retraction)
        tb = pq.read_table(args.train_root / "data" / "chunk-000" / f"episode_{eid:06d}.parquet")
        A = np.stack(tb["action"].to_pylist()).astype(np.float32)
        dj = np.abs(np.diff(A[:, JOINT_IDX], axis=0)).max(axis=1)
        dg = np.abs(np.diff(A[:, GRIPPER_IDX], axis=0)).max(axis=1)
        moving = np.where((dj > args.motion_eps) | (dg > args.motion_eps))[0]
        motion_end = int(moving[-1]) + 2 if len(moving) else L  # exclusive end covering last moving frame

        keep_end = min(L, max(sa_active_end, motion_end + args.settle_margin))
        episodes_map[str(eid)] = [[0, keep_end]]
        total_kept += keep_end
        trimmed_list.append(L - keep_end)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "train_root": str(args.train_root),
            "sa_labels": str(args.sa_labels),
            "motion_eps": args.motion_eps,
            "settle_margin": args.settle_margin,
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
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[OK] Wrote {args.out}: {len(eps)} episodes (0/14 held-out), "
        f"kept {total_kept}/{total_raw} frames ({total_kept/total_raw*100:.1f}%), "
        f"trimmed min/med/max={payload['meta']['trimmed_per_ep_min_med_max']}"
    )


if __name__ == "__main__":
    main()
