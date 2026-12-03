#!/usr/bin/env python3
"""Closed-loop Isaac Sim evaluator for Visual Jev-2B Gated Hierarchical ImageWAM + 3D-FK Guard.

Launches:
  1. `jev_policy_server.py` (`.venvs/visual_jev`, ~4.2 GiB VRAM, BF16 Qwen3.5-2B Direct Logit Readout)
  2. `ur3_jev_hierarchical_imagewam_server.py` (`.venvs/imagewam`, Pass-1 + Pass-2 + 3D-FK guard)
and evaluates strictly under the official `eval_imagewam.py` / `score_speed_quality.py` protocol.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PREV = ROOT / "experiments/ur3_tda_sa_20261126"
for p in (str(HERE), str(PREV)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_imagewam as ei
import run_closed_loop_eval as base_eval


def _kill_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--pass2-run-dir", required=True, type=Path)
    parser.add_argument("--pass2-checkpoint", required=True, type=Path)
    parser.add_argument(
        "--jev-lora-dir",
        type=Path,
        default=ROOT / "experiments/visual_jev_20261130/jev_2b_dual_task_full600_lora/best_lora",
    )
    parser.add_argument("--jev-yes-threshold", type=float, default=0.13)
    parser.add_argument("--min-gate-call", type=int, default=14)
    parser.add_argument("--max-gate-call", type=int, default=16)
    parser.add_argument("--pass2-speedup", type=float, default=1.0)
    parser.add_argument("--pass2-fk-guard-mm", type=float, default=11.5)
    parser.add_argument("--pass1-fk-guard-mm", type=float, default=0.0)
    parser.add_argument("--consensus-k", type=int, default=1)
    parser.add_argument("--consensus-mode", type=str, choices=("medoid", "medoid24", "cluster3"), default="medoid")
    parser.add_argument("--panel", choices=("val14", "test12", "test26", "expert6", "hard8", "blind12"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--mode", choices=("ur3_cas", "frozen_wait", "chi0_official_43"), default="ur3_cas")
    parser.add_argument("--seam-frames", type=int, default=8)
    parser.add_argument("--execute-steps", type=int, default=5)
    parser.add_argument("--delay-ticks", type=int, default=6)
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--gpu-id", choices=("1", "2"), default="1")
    args = parser.parse_args()

    profile = ei.GPU_PROFILES[args.gpu_id]
    ei.check_gpu_numa_health(profile)
    args.out.mkdir(parents=True, exist_ok=True)
    scenes = base_eval.load_panel(args.panel)
    proto = base_eval.read(base_eval.BASE_EVAL / "protocol.json")
    entry_point = base_eval.BASE_EVAL / "source/e15_env.py"
    ffmpeg_bin = proto["ffmpeg"]
    rules = base_eval.read(ROOT / "eval/quality/policy.json")

    base_eval.sim.OUT = args.out / f"_sim_work_g{args.gpu_id}"
    base_eval.sim.OUT.mkdir(parents=True, exist_ok=True)
    base_eval.sim.PLAN = base_eval.BASE_EVAL / "protocol.json"
    env = base_eval.sim.simulation_environment()

    sock_dir = Path(tempfile.mkdtemp(prefix=f"ur3_jevhier_g{args.gpu_id}_"))
    jev_sock = sock_dir / "jev.sock"
    pol_sock = sock_dir / "policy.sock"
    gate_log = args.out / "gate_decisions.jsonl"

    jev_env = dict(os.environ)
    jev_env.update({
        "CUDA_VISIBLE_DEVICES": profile["uuid"],
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    })
    jev_cmd = [
        "taskset", "-c", profile["srv_cpus"],
        str(ROOT / ".venvs/visual_jev/bin/python"), "-B", "-u",
        str(ROOT / "experiments/visual_jev_20261130/jev_policy_server.py"),
        "--lora-dir", str(args.jev_lora_dir),
        "--socket", str(jev_sock),
    ]
    jev_log_path = args.out / f"jev_server_g{args.gpu_id}.log"
    jev_log = jev_log_path.open("w")
    jev_proc = None
    srv_proc = None
    srv_log = None
    try:
        jev_proc = subprocess.Popen(
            jev_cmd, cwd=ROOT, env=jev_env, stdout=jev_log, stderr=subprocess.STDOUT, start_new_session=True
        )
        t0 = time.monotonic()
        while not jev_sock.is_socket():
            if jev_proc.poll() is not None:
                raise RuntimeError(f"Visual Jev server exited ({jev_proc.returncode}). Check {jev_log_path}")
            if time.monotonic() - t0 > 300:
                raise TimeoutError("Visual Jev server timed out")
            time.sleep(0.5)
        print(f"Visual Jev-2B server ready on {jev_sock} ({time.monotonic()-t0:.1f}s)", flush=True)

        server_env = dict(os.environ)
        server_env.update({
            "CUDA_VISIBLE_DEVICES": profile["uuid"],
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": f"{ROOT}/third_party/ImageWAM/src:{ROOT}/third_party/flux2/src:{ROOT}/third_party/flux2",
        })
        server_cmd = [
            "taskset", "-c", profile["srv_cpus"],
            str(ROOT / ".venvs/imagewam/bin/python"), "-B", "-u",
            str(HERE / "ur3_jev_hierarchical_imagewam_server.py"),
            "--run-dir", str(args.run_dir),
            "--checkpoint", str(args.checkpoint),
            "--pass2-run-dir", str(args.pass2_run_dir),
            "--pass2-checkpoint", str(args.pass2_checkpoint),
            "--jev-socket", str(jev_sock),
            "--jev-yes-threshold", str(args.jev_yes_threshold),
            "--min-gate-call", str(args.min_gate_call),
            "--max-gate-call", str(args.max_gate_call),
            "--pass2-speedup", str(args.pass2_speedup),
            "--pass2-fk-guard-mm", str(args.pass2_fk_guard_mm),
            "--pass1-fk-guard-mm", str(args.pass1_fk_guard_mm),
            "--consensus-k", str(args.consensus_k),
            "--consensus-mode", str(args.consensus_mode),
            "--socket", str(pol_sock),
            "--gate-log", str(gate_log),
            "--num-steps", str(args.num_steps),
            "--numa-node", str(profile["numa_node"]),
        ]
        srv_log_path = args.out / f"policy_server_g{args.gpu_id}.log"
        srv_log = srv_log_path.open("w")
        srv_proc = subprocess.Popen(
            server_cmd, cwd=ROOT, env=server_env, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True
        )
        ready_file = sock_dir / "ready.json"
        t_wait = time.monotonic()
        while not ready_file.is_file():
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Jev-Hierarchical server exited ({srv_proc.returncode}). Check {srv_log_path}")
            if time.monotonic() - t_wait > 600:
                raise TimeoutError("Jev-Hierarchical server timed out")
            time.sleep(1.0)
        ready_meta = base_eval.read(ready_file)
        print("Visual Jev-2B + ImageWAM server ready:", ready_meta, flush=True)

        delay_ticks = args.delay_ticks
        if delay_ticks is None:
            steady_ms = float(ready_meta.get("steady_infer_ms", 180.0))
            delay_ticks = max(1, int(math.ceil(steady_ms / (1000.0 / 30.0))))

        exec_cfg = {
            "mode": args.mode,
            "execute_steps": args.execute_steps,
            "seam_frames": args.seam_frames,
            "blend_shape": "cosine",
            "smooth_grippers": False,
            "expected_prompt": ready_meta["prompt"],
            "override_delays": delay_ticks,
        }
        rows = []
        for scene in scenes:
            row = ei.run_scene_on_gpu(
                scene, pol_sock, args.out, exec_cfg, env, entry_point, rules, ffmpeg_bin,
                "VisualJev2B_ImageWAM_TwoPass", 0, profile,
            )
            rows.append(row)
        base_eval.summarize(rows, args.label, args.out)
    finally:
        _kill_proc(srv_proc)
        _kill_proc(jev_proc)
        if srv_log is not None:
            srv_log.close()
        jev_log.close()


if __name__ == "__main__":
    main()
