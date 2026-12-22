#!/usr/bin/env python3
"""Turnkey On-Site Visual Jev-2B Domain Adaptation Tool (~200 Real Frames -> 5-Min LoRA Refresh).

Handles real-world belt color & factory lighting domain shift cleanly:
  1. Collect 25-30 real 640x480 overhead frames per class from live D435i (or an MP4 video).
  2. Automatically build exact stratified train/val JSONL manifests matching `train_visual_jev_lora.py`.
  3. Optionally launch incremental LoRA fine-tuning + temperature calibration (`--train`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np

KIT_DIR = Path(__file__).resolve().parent
PROJ_ROOT = KIT_DIR.parents[1]

VALID_LABELS: dict[str, dict[str, Any]] = {
    "EMPTY": {"bucket": "empty", "jev_labels": {}},
    "CLOTH_LONG_WRINKLED": {
        "bucket": "cloth",
        "jev_labels": {"Q2_subgoal": "PASS1_FLING", "Q2_garment": "LONG", "Q3_flat_done": "NO"},
    },
    "CLOTH_LONG_FLAT": {
        "bucket": "cloth",
        "jev_labels": {"Q2_subgoal": "DONE_PARK", "Q2_garment": "LONG", "Q3_flat_done": "YES"},
    },
    "CLOTH_SHORT_WRINKLED": {
        "bucket": "cloth",
        "jev_labels": {"Q2_subgoal": "PASS1_FLING", "Q2_garment": "SHORT", "Q3_flat_done": "NO"},
    },
    "CLOTH_SHORT_FLAT": {
        "bucket": "cloth",
        "jev_labels": {"Q2_subgoal": "DONE_PARK", "Q2_garment": "SHORT", "Q3_flat_done": "YES"},
    },
    "SOFT_DOWN": {
        "bucket": "soft_parcel",
        "jev_labels": {"Q1_route": "SOFT_PARCEL", "Q2_soft_parcel_stage1": "FACE_DOWN_FLIP", "Q3_soft_parcel_qr_up": "NO"},
    },
    "SOFT_UP": {
        "bucket": "soft_parcel",
        "jev_labels": {"Q1_route": "SOFT_PARCEL", "Q2_soft_parcel_stage1": "ALREADY_UP", "Q3_soft_parcel_qr_up": "YES"},
    },
    "HARD_DOWN": {
        "bucket": "parcel",
        "jev_labels": {"Q1_route": "PARCEL", "Q2_thin_box_stage1": "FACE_DOWN_FLIP", "Q3_parcel_qr_up": "NO"},
    },
    "HARD_UP": {
        "bucket": "parcel",
        "jev_labels": {"Q1_route": "PARCEL", "Q2_thin_box_stage1": "ALREADY_UP", "Q3_parcel_qr_up": "YES"},
    },
}


def collect_frames(out_dir: Path, label: str, n_frames: int = 30, video: str | None = None, interval_s: float = 0.25) -> int:
    if label not in VALID_LABELS:
        raise ValueError(f"Unknown label {label}; expected one of {sorted(VALID_LABELS)}")
    cls_dir = out_dir / label
    cls_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    if video is not None:
        cap = cv2.VideoCapture(video)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n_frames
        stride = max(1, total // max(n_frames, 1))
        idx = 0
        while saved < n_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                if bgr.shape[1] != 640 or bgr.shape[0] != 480:
                    bgr = cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(cls_dir / f"{label.lower()}_{saved:04d}.jpg"), bgr)
                saved += 1
            idx += 1
        cap.release()
    else:
        import pyrealsense2 as rs
        pipe = rs.pipeline()
        rcfg = rs.config()
        rcfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        pipe.start(rcfg)
        try:
            for _ in range(10):
                pipe.wait_for_frames()
            while saved < n_frames:
                fs = pipe.wait_for_frames()
                cf = fs.get_color_frame()
                if not cf:
                    continue
                bgr = np.asanyarray(cf.get_data())
                cv2.imwrite(str(cls_dir / f"{label.lower()}_{saved:04d}.jpg"), bgr)
                saved += 1
                time.sleep(float(interval_s))
        finally:
            pipe.stop()

    print(f"[COLLECT] Saved {saved} frames -> {cls_dir}")
    return saved


def build_manifests(data_dir: Path, val_ratio: float = 0.20) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {"empty": [], "cloth": [], "parcel": [], "soft_parcel": []}
    counts: dict[str, int] = {}

    for label, spec in VALID_LABELS.items():
        cls_dir = data_dir / label
        if not cls_dir.is_dir():
            continue
        imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        counts[label] = len(imgs)
        if not imgs:
            continue
        n_val = max(1, int(round(len(imgs) * val_ratio))) if len(imgs) >= 4 else 0
        val_stride = max(1, len(imgs) // max(n_val, 1)) if n_val > 0 else len(imgs) + 1
        for idx, img_p in enumerate(imgs):
            split = "val" if (n_val > 0 and idx % val_stride == 0 and (idx // val_stride) < n_val) else "train"
            rec: dict[str, Any] = {
                "id": f"real_{label.lower()}_{idx:04d}",
                "split": split,
                "source_image_path": str(img_p.resolve()),
            }
            if spec["jev_labels"]:
                rec["jev_labels"] = dict(spec["jev_labels"])
            buckets[spec["bucket"]].append(rec)

    man_dir = data_dir / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for bname, rows in buckets.items():
        if not rows:
            continue
        out_p = man_dir / f"{bname}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        paths[bname] = str(out_p)

    return {"counts": counts, "total_frames": sum(counts.values()), "manifests": paths}


def main() -> None:
    ap = argparse.ArgumentParser(description="On-Site Visual Jev-2B Real-Camera Data Collector & LoRA Refresher")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--collect-label", choices=sorted(VALID_LABELS.keys()), default=None)
    ap.add_argument("--n-frames", type=int, default=30)
    ap.add_argument("--video", type=str, default=None, help="Optional video source instead of live D435i")
    ap.add_argument("--build-manifests", action="store_true")
    ap.add_argument("--train", action="store_true", help="Launch 5-minute Visual Jev-2B real-site LoRA fine-tuning")
    ap.add_argument("--out-lora-dir", type=Path, default=KIT_DIR / "real_jev_lora")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=2, help="Per-step microbatch (2 fits 12 GB GPU; 4 fits 16+ GB)")
    ap.add_argument("--gpu", type=str, default="0")
    args = ap.parse_args()

    if args.collect_label:
        collect_frames(args.data_dir, args.collect_label, n_frames=args.n_frames, video=args.video)

    if args.build_manifests or args.train:
        rep = build_manifests(args.data_dir)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        man = rep["manifests"]
        jev_candidates = [
            Path(__import__("os").environ.get("JEV_PY", "")) if __import__("os").environ.get("JEV_PY") else None,
            PROJ_ROOT / ".venvs/fasttask/bin/python",
            PROJ_ROOT / ".venvs/visual_jev/bin/python",
            PROJ_ROOT / "runtime/venvs/visual_jev/bin/python",
            Path(sys.executable),
        ]
        jev_py = next((p for p in jev_candidates if p is not None and p.is_file()), Path(sys.executable))
        train_py = PROJ_ROOT / "src/offline_train/visual_jev/train_visual_jev_lora.py"
        cmd = [
            str(jev_py),
            str(train_py),
            "--model-dir", str(PROJ_ROOT / "models/pretrained_base/Jev-Vision-2B"),
            "--out-dir", str(args.out_lora_dir),
            "--steps", str(args.steps),
            "--batch-size", str(args.batch_size),
            "--eval-every", str(max(50, args.steps // 2)),
        ]
        if "cloth" in man:
            cmd += ["--cloth-jsonl", man["cloth"]]
        if "empty" in man:
            cmd += ["--empty-belt-jsonl", man["empty"]]
        if "parcel" in man:
            cmd += ["--parcel-jsonl", man["parcel"]]
        if "soft_parcel" in man:
            cmd += ["--soft-parcel-jsonl", man["soft_parcel"]]

        print("\n[TRAIN CMD] CUDA_VISIBLE_DEVICES=" + args.gpu + " " + " ".join(cmd))
        if args.train:
            env = dict(**__import__("os").environ, CUDA_VISIBLE_DEVICES=str(args.gpu))
            subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
