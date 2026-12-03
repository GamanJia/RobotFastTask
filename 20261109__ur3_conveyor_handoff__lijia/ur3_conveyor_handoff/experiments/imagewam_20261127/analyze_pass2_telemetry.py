#!/usr/bin/env python3
"""Analyze Pass-2 (`fast_mini_cast`) telemetry on ImageWAM closed-loop eval directories.

Reports per-scene and aggregate:
  - Pass-1 laydown time & body coverage right after Pass-1 settles (`t_lay1 + 0.5s`)
  - Whether Pass-2 triggered (new arm attach event after Pass-1 detach, or arm departure from park)
  - Coverage gain from Pass-2 (`endpoint_body_cov - post_pass1_body_cov`)
  - False-positive Pass-2 rate on already-flat (`post_pass1_body_cov >= 0.72`) scenes
  - Confirmation time & safety aborts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "experiments/evaluation/top_mixed_400_speed_quality_20261124"
sys.path[:0] = [str(EVAL_DIR)]
from score_deadline import body_mask, cells, read


def analyze_dir(eval_dir: Path) -> dict:
    cases_dir = eval_dir / "cases"
    rows = []
    for cdir in sorted(cases_dir.iterdir()):
        mp = cdir / "metrics.json"
        rp = cdir / "report.json"
        qtp = cdir / "quality_track.npz"
        if not (mp.is_file() and rp.is_file() and qtp.is_file()):
            continue
        met = read(mp)
        rep = read(rp)
        asset = Path(rep["garment"])
        with np.load(asset / "flat.npz", allow_pickle=False) as fl:
            flat = fl["positions"]
        mask = body_mask(flat, read(asset / "keypoints.json"))
        body_ref = cells(flat[mask])

        with np.load(qtp, allow_pickle=False) as qt:
            t = qt["t_belt_s"]
            pos = qt["positions"]
            att = qt["attached"]  # [T, 2]

        # Segment grasp episodes from attach_log
        attach_events = [e for e in rep.get("attach_log", []) if e.get("event") in ("attach", "detach")]
        # Find Pass-1 detach: first time both arms have detached after at least one attach
        had_att = False
        pass1_detach_idx = None
        pass2_reattach_idx = None
        for i in range(len(t)):
            a_any = bool(att[i].any())
            if a_any:
                if not had_att:
                    had_att = True
                elif pass1_detach_idx is not None and i >= pass1_detach_idx + 10:
                    pass2_reattach_idx = i
                    break
            else:
                if had_att and pass1_detach_idx is None:
                    # Wait for at least 5 consecutive detached frames to confirm Pass-1 release
                    if i + 5 < len(t) and not att[i : i + 5].any():
                        pass1_detach_idx = i

        t_p1 = float(t[pass1_detach_idx]) if pass1_detach_idx is not None else None
        p1_settle_idx = min(len(t) - 1, pass1_detach_idx + 15) if pass1_detach_idx is not None else None
        p1_body = float(cells(pos[p1_settle_idx][mask]) / body_ref) if p1_settle_idx is not None else None
        end_body = float(met["endpoint_body_coverage"])
        p2_triggered = pass2_reattach_idx is not None
        t_p2_start = float(t[pass2_reattach_idx]) if pass2_reattach_idx is not None else None
        false_pos_p2 = bool(p2_triggered and p1_body is not None and p1_body >= 0.72)

        rows.append({
            "seed": int(met["seed"]),
            "garment_type": met["garment_type"],
            "pass70": bool(met["success"]),
            "abort": bool(met["safety_stop"]),
            "t_confirm": met.get("stable_success_confirmation_s"),
            "t_p1_detach": round(t_p1, 2) if t_p1 is not None else None,
            "p1_body": round(p1_body, 4) if p1_body is not None else None,
            "end_body": round(end_body, 4),
            "delta_body": round(end_body - p1_body, 4) if p1_body is not None else None,
            "p2_triggered": p2_triggered,
            "t_p2_start": round(t_p2_start, 2) if t_p2_start is not None else None,
            "false_pos_p2": false_pos_p2,
        })

    n = len(rows)
    p2_rows = [r for r in rows if r["p2_triggered"]]
    flat_p1 = [r for r in rows if r["p1_body"] is not None and r["p1_body"] >= 0.72]
    half_p1 = [r for r in rows if r["p1_body"] is not None and 0.45 <= r["p1_body"] < 0.72]
    print(f"=== Pass-2 Telemetry: {eval_dir.name} (n={n}) ===")
    print(f"  Mean end_body={statistics.mean(r['end_body'] for r in rows)*100:.2f}% | pass70={sum(r['pass70'] for r in rows)}/{n} | aborts={sum(r['abort'] for r in rows)}")
    print(f"  Pass-2 triggered: {len(p2_rows)}/{n} | Half-flat (45-72%) Pass-2 trigger rate: {sum(r['p2_triggered'] for r in half_p1)}/{len(half_p1)} | False-pos Pass-2 on flat (>=72%): {sum(r['false_pos_p2'] for r in flat_p1)}/{len(flat_p1)}")
    if p2_rows:
        deltas = [r["delta_body"] for r in p2_rows if r["delta_body"] is not None]
        print(f"  Pass-2 mean delta_body: {statistics.mean(deltas)*100:+.2f}% (rescued to pass70: {sum(r['pass70'] for r in p2_rows)}/{len(p2_rows)})")
    for r in rows:
        p1s = f"{r['p1_body']*100:4.1f}%" if r["p1_body"] is not None else "  N/A"
        ds = f"{r['delta_body']*100:+5.1f}%" if r["delta_body"] is not None else "   N/A"
        print(f"  [{r['seed']} {r['garment_type']:5s}] p1={p1s} -> end={r['end_body']*100:4.1f}% ({ds}) p2={int(r['p2_triggered'])}@{r['t_p2_start']} pass={r['pass70']} t={r['t_confirm']} abort={r['abort']}")
    return {"eval_dir": str(eval_dir), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", nargs="+", type=Path)
    args = ap.parse_args()
    for d in args.dirs:
        analyze_dir(d)


if __name__ == "__main__":
    main()
