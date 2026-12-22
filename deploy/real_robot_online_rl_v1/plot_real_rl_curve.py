#!/usr/bin/env python3
"""Render Dual-Task (Cloth Unfolding % + Parcel Sorting Success %) Real-Robot Online RL Convergence Curve."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

KIT_DIR = Path(__file__).resolve().parent
DEFAULT_LOG = KIT_DIR / "live_heads/real_rl_history.jsonl"


def summarize_and_plot(jsonl_path: Path, out_png: Path) -> dict[str, Any]:
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"No real RL history log found at {jsonl_path}")

    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[str(r.get("task", "unknown"))].append(r)

    summary: dict[str, Any] = {"total_updates": len(rows), "tasks": {}}
    for task, items in sorted(by_task.items()):
        rews = np.array([float(x["reward"]) for x in items], dtype=np.float64)
        sigs = np.array([float(x.get("sig_epi_post", 0.0)) for x in items], dtype=np.float64)
        lats = np.array([float(x.get("update_ms", 0.0)) for x in items], dtype=np.float64)
        k = max(1, min(5, len(rews) // 2)) if len(rews) >= 2 else 1

        if task == "cloth":
            succ = np.array([float(x.get("success", float(x["reward"]) >= 0.65)) for x in items], dtype=np.float64)
            metric_early = round(float(rews[:k].mean() * 100.0), 1)
            metric_late = round(float(rews[-k:].mean() * 100.0), 1)
            metric_name = "unfolding_cov_pct"
        else:
            succ = np.array([float(x.get("success", float(x["reward"]) >= 8.0)) for x in items], dtype=np.float64)
            metric_early = round(float(succ[:k].mean() * 100.0), 1)
            metric_late = round(float(succ[-k:].mean() * 100.0), 1)
            metric_name = "sort_success_pct"

        summary["tasks"][task] = {
            "n_trials": int(len(rews)),
            "early_mean_reward": round(float(rews[:k].mean()), 4),
            "late_mean_reward": round(float(rews[-k:].mean()), 4),
            f"early_{metric_name}": metric_early,
            f"late_{metric_name}": metric_late,
            "early_success_pct": round(float(succ[:k].mean() * 100.0), 1),
            "late_success_pct": round(float(succ[-k:].mean() * 100.0), 1),
            "sig_epi_start": round(float(sigs[0]), 4),
            "sig_epi_end": round(float(sigs[-1]), 4),
            "median_update_ms": round(float(np.median(lats)), 4),
        }

    tasks = sorted(by_task.keys())
    n_panels = max(1, len(tasks))
    W, H_panel = 960, 320
    canvas = np.full((H_panel * n_panels + 55, W, 3), 250, dtype=np.uint8)
    cv2.putText(
        canvas,
        f"Real-Robot Dual-Task Online RL Learning Curve (total_updates={len(rows)})",
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (30, 30, 30),
        2,
    )

    for p_idx, task in enumerate(tasks):
        items = by_task[task]
        rews = np.array([float(x["reward"]) for x in items], dtype=np.float64)
        y0 = 58 + p_idx * H_panel
        x_l, x_r, y_t, y_b = 80, W - 40, y0 + 38, y0 + H_panel - 45
        cv2.rectangle(canvas, (x_l, y_t), (x_r, y_b), (210, 210, 210), 1)
        st = summary["tasks"][task]
        if task == "cloth":
            kpi = f"Unfold: {st['early_unfolding_cov_pct']:.1f}% -> {st['late_unfolding_cov_pct']:.1f}%"
        else:
            kpi = f"SortOK: {st['early_sort_success_pct']:.1f}% -> {st['late_sort_success_pct']:.1f}%"
        hdr = (
            f"[{task}] n={st['n_trials']}  {kpi}  "
            f"sig_epi: {st['sig_epi_start']:.3f}->{st['sig_epi_end']:.3f}  upd={st['median_update_ms']:.3f}ms"
        )
        cv2.putText(canvas, hdr, (x_l, y_t - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (30, 60, 140), 1)

        r_min = float(min(rews.min(), 0.0))
        r_max = float(max(rews.max(), 1.0))
        if r_max - r_min < 1e-6:
            r_max = r_min + 1.0
        n = len(rews)

        pts = []
        for i, val in enumerate(rews):
            px = x_l + int(round((i / max(n - 1, 1)) * (x_r - x_l)))
            py = y_b - int(round(((val - r_min) / (r_max - r_min)) * (y_b - y_t)))
            pts.append((px, py))
            cv2.circle(canvas, (px, py), 4, (190, 120, 40), -1)
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], (180, 120, 40), 1)

        ma_pts = []
        for i in range(n):
            v_ma = float(rews[max(0, i - 4) : i + 1].mean())
            px = x_l + int(round((i / max(n - 1, 1)) * (x_r - x_l)))
            py = y_b - int(round(((v_ma - r_min) / (r_max - r_min)) * (y_b - y_t)))
            ma_pts.append((px, py))
        for i in range(1, len(ma_pts)):
            cv2.line(canvas, ma_pts[i - 1], ma_pts[i], (25, 145, 45), 2)

        cv2.putText(canvas, f"{r_max:.2f}", (14, y_t + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)
        cv2.putText(canvas, f"{r_min:.2f}", (14, y_b), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)
        cv2.putText(canvas, "Trial 1", (x_l, y_b + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)
        cv2.putText(canvas, f"Trial {n}", (x_r - 65, y_b + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), canvas)
    summary["plot_png"] = str(out_png)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize & plot real-robot dual-task online RL learning log")
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG)
    ap.add_argument("--out", type=Path, default=KIT_DIR / "live_heads/real_rl_curve.png")
    args = ap.parse_args()
    rep = summarize_and_plot(args.log, args.out)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
