#!/usr/bin/env python3
"""Dual-GPU L40 Real Wall-Clock Async Cloth Championship Evaluator (val14).
Supports:
  - mode=fk11:    --fk-guard-mm 11.0, NO desc12, single-pass Gold cadence, 55.8ms cloth-full-graph
  - mode=substep: Track B verified 90Hz substep braking + desc12 + Pass-2 demonstrated spread + 55.8ms cloth-full-graph
Every completed run is verified with clock_audit, robot_clearance.npz, and 14/14 ffmpeg -xerror."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean
import numpy as np

HARNESS = Path("/data/llj/llj_imagewam_remote_runs/ag_cloth_r39_goldrft/eval_substep_harness")
EVAL_PY = HARNESS / "cloth_control_substep/eval_jev_adaptive_cloth.py"
PY_IMG = "/data/llj/llj_remote_eval/ur3_conveyor_handoff/.venvs/imagewam/bin/python"
FFMPEG_STATIC = "/data/llj/ur3_p0_remote_20261201/ur3_conveyor_handoff/env/local/bin/ffmpeg"
JEV_DIR = "/data/llj/llj_remote_eval/models/brain_visual_jev_2b_v21_q1route"
RUN_DIR = "/data2/llj_ur3_pull_20261122/llj_imagewam_remote/runs/ur3_iwam_elite400_fastpull_s3000"

UUIDS = {
    "2": "GPU-fcf310a1-b1ff-5085-fbea-c5a8615e0474",
    "4": "GPU-4167dbe7-9549-b64e-9c7d-4de43abd35d4",
}

sys.path.insert(0, str(HARNESS / "cloth_control_substep"))
from cloth_clock_audit import audit as clock_audit


def wait_gpu_idle(gpu_id: str) -> None:
    uuid = UUIDS[gpu_id]
    streak = 0
    while streak < 3:
        ident, mem = subprocess.check_output(
            ["nvidia-smi", "-i", gpu_id, "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().split(", ")
        apps = [
            a.strip()
            for a in subprocess.check_output(
                ["nvidia-smi", "-i", gpu_id, "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
            ).splitlines()
            if a.strip()
        ]
        if ident == uuid and int(mem) < 500 and not apps:
            streak += 1
        else:
            streak = 0
        time.sleep(3)


def verify_run(out: Path, scenes: dict[int, str]) -> dict:
    rows = json.loads((out / "summary.json").read_text())["cases"]
    assert len(rows) == 14 and {r["seed"]: r["garment_type"] for r in rows} == scenes
    clk = clock_audit(out)
    assert clk["verified"], f"Clock audit failed: {clk}"
    gaps_all, gaps_short, gaps_long = [], [], []
    pass70 = 0
    for row in rows:
        case = out / "cases" / str(row["seed"])
        ep = json.loads((case / "metrics.json").read_text())
        for fld in ("safety_stop", "endpoint_body_coverage", "garment_type"):
            assert row[fld] == ep[fld]
        if row["endpoint_body_coverage"] >= 0.70 and row["safety_stop"] is None:
            pass70 += 1
        with np.load(case / "robot_clearance.npz") as tr:
            mn = min(float(tr["gripper_m"].min()), float(tr["links_m"].min())) * 1000.0
            gaps_all.append(mn)
            if row["garment_type"] == "short":
                gaps_short.append(mn)
            else:
                gaps_long.append(mn)
        clip = case / "main.mp4"
        subprocess.run(
            [FFMPEG_STATIC, "-v", "error", "-xerror", "-nostdin", "-threads", "1", "-i", str(clip), "-map", "0:v:0", "-f", "null", "-"],
            check=True,
        )
    scores = {
        k: round(mean(r["endpoint_body_coverage"] for r in rows if k == "all" or r["garment_type"] == k) * 100.0, 2)
        for k in ("all", "short", "long")
    }
    res = {
        "label": out.name,
        "scores_pct": scores,
        "pass70": pass70,
        "stops": sum(r["safety_stop"] is not None for r in rows),
        "min_clr_mm": round(min(gaps_all), 2),
        "min_clr_short_mm": round(min(gaps_short), 2),
        "min_clr_long_mm": round(min(gaps_long), 2),
        "requests": clk["requests"],
        "per_case": [
            {
                "seed": r["seed"],
                "type": r["garment_type"],
                "cov": round(r["endpoint_body_coverage"] * 100.0, 1),
                "stop": r["safety_stop"],
            }
            for r in rows
        ],
    }
    (out / "verified_evidence.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def run_one(gpu_id: str, label: str, mode: str, long_ckpt: str, short_ckpt: str, scenes: dict[int, str]) -> dict:
    runs_dir = HARNESS / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    out = runs_dir / label
    if (out / "verified_evidence.json").is_file():
        res = json.loads((out / "verified_evidence.json").read_text())
        print(f"[CACHED] {label}: ALL={res['scores_pct']['all']}% (S={res['scores_pct']['short']}%, L={res['scores_pct']['long']}%) "
              f"pass70={res['pass70']}/14 stops={res['stops']}/14 min_clr={res['min_clr_mm']}mm", flush=True)
        return res

    base_argv = [
        PY_IMG, "-Bu", str(EVAL_PY),
        "--run-dir", RUN_DIR,
        "--checkpoint", long_ckpt,
        "--short-checkpoint", short_ckpt,
        "--expert-cache-device", "cpu",
        "--jev-lora-dir", JEV_DIR,
        "--garment-prompt-mode",
        "--fast-fk",
        "--audit-fk",
        "--audit-routing",
        "--delay-ticks", "0",
        "--measured-request-delay",
        "--short-exec", "3",
        "--short-seam", "4",
        "--short-num-steps", "3",
        "--long-num-steps", "3",
        "--panel", "val14",
        "--gpu-id", gpu_id,
        "--out", str(out),
        "--label", label,
        "--batch-chunk-fk",
        "--cloth-prefill-graph",
        "--cloth-stage-timing",
        "--cloth-vae-graph",
        "--cloth-full-graph",
    ]
    if mode == "gt_fk11":
        # Replace 3/4/3 cadence with exact Gold Timing (2/5/6 short & 5/8/4 long) + lossless transfer + FK11 (no desc12)
        base_argv = [x for x in base_argv]
        for k, v in (("--short-exec", "2"), ("--short-seam", "5"), ("--short-num-steps", "6"), ("--long-num-steps", "4")):
            idx = base_argv.index(k)
            base_argv[idx + 1] = v
        mode_flags = ["--long-exec", "5", "--long-seam", "8", "--lossless-expert-transfer", "--fk-guard-mm", "11.0", "--early-stop-threshold", "0.85"]
    elif mode == "gt_trackb":
        # Exact Astra 56.32% Gold Timing single-pass flags (2/5/6 & 5/8/4 + FK10 + desc12 + forecast + lossless transfer)
        base_argv = [x for x in base_argv]
        for k, v in (("--short-exec", "2"), ("--short-seam", "5"), ("--short-num-steps", "6"), ("--long-num-steps", "4")):
            idx = base_argv.index(k)
            base_argv[idx + 1] = v
        mode_flags = [
            "--long-exec", "5", "--long-seam", "8", "--lossless-expert-transfer",
            "--max-near-belt-descent-mm", "12", "--fk-guard-mm", "10.0",
            "--early-stop-threshold", "0.85", "--measured-descent-forecast",
        ]
    elif mode == "fk11":
        mode_flags = ["--fk-guard-mm", "11", "--early-stop-threshold", ".85"]
    elif mode == "fk10":
        mode_flags = ["--fk-guard-mm", "10", "--early-stop-threshold", ".85"]
    elif mode == "substep":
        mode_flags = [
            "--max-near-belt-descent-mm", "12",
            "--fk-guard-mm", "9",
            "--early-stop-threshold", ".60",
            "--enable-pass2",
            "--pass2-duration-s", "2.47",
            "--pass2-edge-servo",
            "--pass2-bounded-transit",
            "--pass2-planned-hover",
            "--pass2-belt-follow-lay",
            "--measured-descent-forecast",
            "--pass2-execution-deadline",
            "--brake-fast-descent",
            "--pass2-demonstrated-spread",
            "--physics-step-brake",
        ]
    else:
        raise ValueError(f"Unknown mode {mode}")

    argv = base_argv + mode_flags
    env = dict(
        os.environ,
        ASTRA_PHASE2_DIR=str(HARNESS),
        PYTHONDONTWRITEBYTECODE="1",
        IMAGEIO_FFMPEG_EXE=FFMPEG_STATIC,
        TRITON_CACHE_DIR=str(HARNESS / f"triton_cache_g{gpu_id}"),
        CUDA_CACHE_PATH=str(HARNESS / f"cuda_cache_g{gpu_id}"),
    )
    for attempt in range(1, 3):
        wait_gpu_idle(gpu_id)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "launch.json").write_text(json.dumps(dict(panel="val14", mode=mode, argv=argv, uuid=UUIDS[gpu_id]), indent=2) + "\n")
        t0 = time.time()
        print(f"[G{gpu_id} START {attempt}/2] {label} mode={mode} L={Path(long_ckpt).name} S={Path(short_ckpt).name}", flush=True)
        with (out / "driver.log").open("w") as lf:
            proc = subprocess.run(argv, cwd=str(HARNESS), env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        if proc.returncode == 0 and (out / "summary.json").is_file():
            res = verify_run(out, scenes)
            print(
                f"[G{gpu_id} DONE {dt:.0f}s] {label}: ALL={res['scores_pct']['all']}% "
                f"(short={res['scores_pct']['short']}%, long={res['scores_pct']['long']}%) "
                f"pass70={res['pass70']}/14 stops={res['stops']}/14 "
                f"min_clr={res['min_clr_mm']}mm (S={res['min_clr_short_mm']}, L={res['min_clr_long_mm']})",
                flush=True,
            )
            return res
        print(f"[G{gpu_id} RETRY {attempt}/2] {label} rc={proc.returncode} dt={dt:.0f}s", flush=True)
        time.sleep(5)
    raise RuntimeError(f"Failed {label} on GPU {gpu_id}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", choices=("2", "4"), required=True)
    ap.add_argument("--job", action="append", required=True, help="label:mode:long_ckpt:short_ckpt")
    args = ap.parse_args()
    expected = json.loads((HARNESS / "cloth_val14/val_14.json").read_text())["scenarios"]
    scenes = {int(s["seed"]): s["garment_type"] for s in expected}
    for spec in args.job:
        label, mode, long_ckpt, short_ckpt = spec.split(":", 3)
        run_one(args.gpu, label, mode, long_ckpt, short_ckpt, scenes)


if __name__ == "__main__":
    main()
