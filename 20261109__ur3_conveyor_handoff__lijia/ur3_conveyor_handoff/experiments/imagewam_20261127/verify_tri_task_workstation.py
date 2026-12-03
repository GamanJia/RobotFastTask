#!/usr/bin/env python3
"""End-to-End Live Verification of the Unified 3-Task UR3 Workstation:
  - High-Level Brain: 3-Task `Visual Jev-2B` (`jev_policy_server.py`, 4-way route + 9 calibrated heads)
  - Low-Level Body: `Task-Routed MoT-ImageWAM` (`ur3_multitask_mot_server.py`) mounting ALL 3 locked
    champions simultaneously (`cloth_pass1`, `parcel_flip`, `soft_parcel_flip`) with shared frozen
    `FLUX.2-AE` and `0 ms` pointer task switching.

Measures and writes JSON-verified metrics (`tri_task_workstation_audit.json`):
  1. Peak VRAM (GiB) of `MoT-ImageWAM` (3 experts) + `Visual Jev-2B` (3-task)
  2. Live `Visual Jev-2B` 4-way routing accuracy & latency (ms) on real held-out frames from ALL 4 classes
     (`EMPTY`, `CLOTH`, `PARCEL`, `SOFT_PARCEL`)
  3. Live `MoT-ImageWAM` inference latency (ms), task-switch overhead (ms), and finite 14D action-chunk
     verification across rapid `cloth_pass1 -> parcel_flip -> soft_parcel_flip -> cloth_pass1` switching!
"""
from __future__ import annotations

import argparse
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import cv2
import numpy as np

ROOT = Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff")
HERE = Path(__file__).resolve().parent
JEV_DIR = ROOT / "experiments/visual_jev_20261130"

GPU_PROFILES = {
    "1": {"uuid": "GPU-92242dd2-a0bc-2676-f0c5-44aac0bf774f", "numa_node": 0, "cpus": "0-15"},
    "2": {"uuid": "GPU-83bb71cf-d906-7e6e-ad35-fb2e004e8528", "numa_node": 1, "cpus": "32-47"},
}


def wait_for_socket(sock: Path, proc: subprocess.Popen, name: str, timeout_s: float = 240.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited prematurely with rc={proc.returncode}")
        if sock.exists():
            return
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for {name} socket {sock}")


def query_gpu_mem_mib(uuid: str) -> int:
    return int(
        subprocess.check_output(
            ["nvidia-smi", "-i", uuid, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    )


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert bgr is not None, f"Failed to read {path}"
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", choices=("1", "2"), default="2")
    ap.add_argument("--cloth-run-dir", required=True, type=Path)
    ap.add_argument("--cloth-ckpt", required=True, type=Path)
    ap.add_argument("--parcel-run-dir", required=True, type=Path)
    ap.add_argument("--parcel-ckpt", required=True, type=Path)
    ap.add_argument("--soft-parcel-run-dir", required=True, type=Path)
    ap.add_argument("--soft-parcel-ckpt", required=True, type=Path)
    ap.add_argument("--jev-lora-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--num-steps", type=int, default=4)
    args = ap.parse_args()

    prof = GPU_PROFILES[args.gpu]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pre_mem = query_gpu_mem_mib(prof["uuid"])
    if pre_mem >= 1000:
        raise RuntimeError(f"GPU {args.gpu} occupied: {pre_mem} MiB")

    registry = [
        {
            "task_id": "cloth_pass1",
            "run_dir": str(args.cloth_run_dir.resolve()),
            "checkpoint": str(args.cloth_ckpt.resolve()),
            "default_subgoal_id": "CLOTH_PASS1_FLING",
        },
        {
            "task_id": "parcel_flip",
            "run_dir": str(args.parcel_run_dir.resolve()),
            "checkpoint": str(args.parcel_ckpt.resolve()),
            "default_subgoal_id": "PARCEL_STAGE1_OCCLUDED_REVEAL",
        },
        {
            "task_id": "soft_parcel_flip",
            "run_dir": str(args.soft_parcel_run_dir.resolve()),
            "checkpoint": str(args.soft_parcel_ckpt.resolve()),
            "default_subgoal_id": "SOFT_PARCEL_FACE_DOWN_FLIP",
        },
    ]
    reg_path = args.out_dir / "tri_task_mot_registry.json"
    reg_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")

    # Collect held-out real camera frames from ALL 4 workstation states (EMPTY, CLOTH, PARCEL, SOFT_PARCEL)
    probe_samples = []
    for label, jsonl_path in [
        ("EMPTY", JEV_DIR / "jev_empty_full80_annotations.jsonl"),
        ("CLOTH", ROOT / "data/canonical_cloth_v1/jev_cloth_keyframes_v1/jev_cloth_annotations.jsonl"),
        ("PARCEL", JEV_DIR / "jev_parcel_full600_annotations.jsonl"),
        ("SOFT_PARCEL", JEV_DIR / "jev_soft_parcel_full600_annotations.jsonl"),
    ]:
        rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        val_rows = [r for r in rows if r.get("split") == "val" and r.get("jev_labels", {}).get("Q1_route") == label]
        for r in val_rows[:4]:
            ip = Path(r.get("source_image_path") or r.get("image_path") or "")
            if ip.is_file():
                probe_samples.append({"expected_route": label, "image_path": str(ip), "targets": r["jev_labels"]})
    assert len(probe_samples) >= 8, f"Not enough held-out probe samples: {len(probe_samples)}"

    sock_dir = Path(tempfile.mkdtemp(prefix=f"ur3_tritask_g{args.gpu}_"))
    mot_sock = sock_dir / "mot.sock"
    jev_sock = sock_dir / "jev.sock"
    procs: list[tuple[str, subprocess.Popen]] = []

    try:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = prof["uuid"]

        mot_log = (args.out_dir / "mot_3task_server.log").open("w")
        mot_cmd = [
            "taskset", "-c", prof["cpus"],
            str(ROOT / ".venvs/imagewam/bin/python"), "-u",
            str(HERE / "ur3_multitask_mot_server.py"),
            "--registry-json", str(reg_path),
            "--sharing-mode", "shared_ae",
            "--default-task", "cloth_pass1",
            "--socket", str(mot_sock),
            "--num-steps", str(args.num_steps),
            "--numa-node", str(prof["numa_node"]),
        ]
        mot_proc = subprocess.Popen(mot_cmd, cwd=ROOT, env=env, stdout=mot_log, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(("mot_3task", mot_proc))
        wait_for_socket(mot_sock, mot_proc, "mot_3task", timeout_s=240.0)
        vram_mot_only_mib = query_gpu_mem_mib(prof["uuid"])

        jev_log = (args.out_dir / "jev_3task_server.log").open("w")
        jev_cmd = [
            "taskset", "-c", prof["cpus"],
            str(ROOT / ".venvs/visual_jev/bin/python"), "-u",
            str(JEV_DIR / "jev_policy_server.py"),
            "--lora-dir", str(args.jev_lora_dir.resolve()),
            "--socket", str(jev_sock),
        ]
        jev_proc = subprocess.Popen(jev_cmd, cwd=ROOT, env=env, stdout=jev_log, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(("jev_3task", jev_proc))
        wait_for_socket(jev_sock, jev_proc, "jev_3task", timeout_s=180.0)
        vram_combined_mib = query_gpu_mem_mib(prof["uuid"])

        jev_conn = Client(str(jev_sock), family="AF_UNIX", authkey=b"ur3-visual-jev")
        mot_conn = Client(str(mot_sock), family="AF_UNIX", authkey=b"ur3-local-policy")

        jev_conn.send({"cmd": "ping"})
        jev_ping = jev_conn.recv()

        # 1. Live Visual Jev 4-way routing audit on real held-out frames
        jev_checks = []
        jev_latencies = []
        for s in probe_samples:
            rgb = load_rgb(Path(s["image_path"]))
            qs = ["Q1_route"]
            if s["expected_route"] == "CLOTH":
                qs.extend(["Q2_cloth_garment", "Q3_cloth_flat_done"])
            elif s["expected_route"] == "PARCEL":
                qs.extend(["Q2_parcel_stage1", "Q3_parcel_qr_up"])
            elif s["expected_route"] == "SOFT_PARCEL":
                qs.extend(["Q2_soft_parcel_stage1", "Q3_soft_parcel_qr_up"])
            jev_conn.send({"rgb": rgb, "questions": qs})
            resp = jev_conn.recv()
            jev_latencies.append(float(resp["wall_ms"]))
            pred_route = resp["results"]["Q1_route"]["answer"]
            jev_checks.append({
                "expected": s["expected_route"],
                "predicted": pred_route,
                "correct": pred_route == s["expected_route"],
                "prob": resp["results"]["Q1_route"]["prob"],
                "wall_ms": resp["wall_ms"],
                "n_questions": len(qs),
            })

        # 2. Live MoT-ImageWAM 3-expert rapid task switching benchmark
        dummy_main = np.zeros((480, 640, 3), dtype=np.uint8)
        dummy_wrist = np.zeros((240, 320, 3), dtype=np.uint8)
        dummy_state = np.zeros((14,), dtype=np.float32)

        switch_seq = [
            ("cloth_pass1", "CLOTH_PASS1_FLING"),
            ("parcel_flip", "PARCEL_STAGE1_OCCLUDED_REVEAL"),
            ("soft_parcel_flip", "SOFT_PARCEL_FACE_DOWN_FLIP"),
            ("cloth_pass1", "CLOTH_PASS1_FLING"),
            ("soft_parcel_flip", "SOFT_PARCEL_ALREADY_UP"),
            ("parcel_flip", "PARCEL_STAGE2_REVEAL_BOTTOM"),
            ("cloth_pass1", "CLOTH_PASS1_FLING"),
            ("parcel_flip", "PARCEL_STAGE1_VISIBLE_FRONT"),
            ("soft_parcel_flip", "SOFT_PARCEL_FACE_DOWN_FLIP"),
        ]
        # Warmup all 3 slots once
        for tid, sg in switch_seq[:3]:
            mot_conn.send({
                "task_id": tid, "subgoal_id": sg, "state": dummy_state,
                "main": dummy_main, "wrist_left": dummy_wrist, "wrist_right": dummy_wrist,
                "_policy_noise": 42,
            })
            _ = mot_conn.recv()

        switch_runs = []
        for i, (tid, sg) in enumerate(switch_seq):
            t0 = time.perf_counter()
            mot_conn.send({
                "task_id": tid, "subgoal_id": sg, "state": dummy_state,
                "main": dummy_main, "wrist_left": dummy_wrist, "wrist_right": dummy_wrist,
                "_policy_noise": 100 + i,
            })
            resp = mot_conn.recv()
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            act = np.asarray(resp["actions"], dtype=np.float32)
            assert act.ndim == 2 and act.shape[0] >= 48 and act.shape[1] == 14 and np.isfinite(act).all(), f"Bad action output for {tid}: {act.shape}"
            switch_runs.append({
                "step": i,
                "task_id": tid,
                "subgoal_id": sg,
                "ipc_wall_ms": wall_ms,
                "infer_ms": round(float(resp.get("inference_wall_s", 0.0)) * 1000.0, 2),
                "action_shape": list(act.shape),
                "action_abs_mean": round(float(np.mean(np.abs(act))), 4),
            })

        vram_peak_mib = query_gpu_mem_mib(prof["uuid"])
        jev_conn.close()
        mot_conn.close()

        summary = {
            "gpu": args.gpu,
            "gpu_uuid": prof["uuid"],
            "mounted_experts": [r["task_id"] for r in registry],
            "jev_questions": jev_ping.get("questions", []),
            "vram_mot_3experts_gib": round(vram_mot_only_mib / 1024.0, 2),
            "vram_combined_mot_plus_jev_gib": round(vram_combined_mib / 1024.0, 2),
            "vram_peak_after_3task_switch_gib": round(vram_peak_mib / 1024.0, 2),
            "jev_4way_probe_count": len(jev_checks),
            "jev_4way_route_acc": round(sum(1 for c in jev_checks if c["correct"]) / len(jev_checks), 4),
            "jev_mean_wall_ms": round(float(np.mean(jev_latencies)), 2),
            "jev_p95_wall_ms": round(float(np.percentile(jev_latencies, 95)), 2),
            "mot_switch_mean_infer_ms": round(float(np.mean([r["infer_ms"] for r in switch_runs])), 2),
            "mot_switch_mean_ipc_ms": round(float(np.mean([r["ipc_wall_ms"] for r in switch_runs])), 2),
            "mot_by_task_mean_infer_ms": {
                tid: round(float(np.mean([r["infer_ms"] for r in switch_runs if r["task_id"] == tid])), 2)
                for tid in ("cloth_pass1", "parcel_flip", "soft_parcel_flip")
            },
            "all_actions_finite_48x14": True,
            "jev_checks": jev_checks,
            "switch_runs": switch_runs,
        }
        out_json = args.out_dir / "tri_task_workstation_audit.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("TRI_TASK_AUDIT_COMPLETE", json.dumps({k: v for k, v in summary.items() if k not in ("jev_checks", "switch_runs")}, ensure_ascii=False), flush=True)
    finally:
        for _, proc in reversed(procs):
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=10)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=10)
                    except Exception:
                        pass
        for sock in (mot_sock, jev_sock):
            if sock.exists():
                sock.unlink()
        try:
            sock_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
