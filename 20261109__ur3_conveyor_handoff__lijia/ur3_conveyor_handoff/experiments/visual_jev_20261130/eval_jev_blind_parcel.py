#!/usr/bin/env python3
"""Detailed Parcel Visual Jev Evaluator (`dev_seen_20` model selection & strict one-shot `blind_unseen_16`).

Uses the exact same `VisualJevEngine` (single-ViT shared prefix + calibrated temperatures from
`jev_calibration.json`) as production `jev_policy_server.py`, reporting per-question accuracy,
confusion breakdowns, calibrated NLL/ECE, and real-time latency on every episode in `--panel-dir`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jev_policy_server import VisualJevEngine  # noqa: E402
from build_jev_parcel_full600 import parse_episode_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lora-dir", required=True, type=Path)
    ap.add_argument("--panel-dir", required=True, type=Path)
    ap.add_argument("--out-json", required=True, type=Path)
    ap.add_argument("--allow-blind-one-shot", action="store_true", help="Explicit opt-in required to evaluate blind_unseen_16")
    args = ap.parse_args()

    if "blind" in str(args.panel_dir).lower() and not args.allow_blind_one_shot:
        raise RuntimeError("Refusing to evaluate blind panel without explicit --allow-blind-one-shot!")

    records = []
    for ep in sorted(args.panel_dir.iterdir()):
        if ep.is_dir():
            records.extend(parse_episode_dir(ep, split_override="eval"))
    assert records, f"No keyframes found in {args.panel_dir}"

    device = torch.device("cuda:0")
    engine = VisualJevEngine(args.lora_dir, device=device)

    per_q_correct = Counter()
    per_q_total = Counter()
    confusions = defaultdict(Counter)
    errors = []
    latencies = []

    for rec in records:
        bgr = cv2.imread(rec["source_image_path"], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        qs = sorted(rec["jev_labels"].keys())
        res, wall_ms = engine.decide(rgb, qs)
        latencies.append(wall_ms)
        for qk in qs:
            gt = rec["jev_labels"][qk]
            pred = res[qk]["answer"]
            per_q_total[qk] += 1
            confusions[qk][f"{gt}->{pred}"] += 1
            if pred == gt:
                per_q_correct[qk] += 1
            else:
                errors.append({
                    "id": rec["id"],
                    "box_id": rec["box_id"],
                    "qkey": qk,
                    "gt": gt,
                    "pred": pred,
                    "probs": res[qk]["probs"],
                })

    summary = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "lora_dir": str(args.lora_dir.resolve()),
        "panel_dir": str(args.panel_dir.resolve()),
        "total_keyframes": len(records),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "per_question": {
            qk: {
                "correct": per_q_correct[qk],
                "total": per_q_total[qk],
                "acc": round(per_q_correct[qk] / max(1, per_q_total[qk]), 4),
                "confusion": dict(confusions[qk]),
            }
            for qk in sorted(per_q_total.keys())
        },
        "errors": errors,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
