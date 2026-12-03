#!/usr/bin/env python3
"""One-command closed-loop Parcel evaluator orchestrating:
  1. `ur3_multitask_mot_server.py` (.venvs/imagewam) — low-level Parcel (+ optional Cloth) MoT-ImageWAM
  2. `jev_policy_server.py` (.venvs/visual_jev) — high-level Visual Jev-2B/0.8B LoRA (unless --oracle-jev)
  3. `parcel_policy_env.py` (.venvs/isaac61) — persistent-session Isaac Sim rollout + ffmpeg -xerror audit

Strict GPU Safety: Only allows GPU 1 or GPU 2 (blocks GPU 0 and GPU 3) and guarantees clean `killpg`
shutdown of every spawned microservice in `finally` so zero orphan GPU processes ever remain.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff")
HERE = Path(__file__).resolve().parent
JEV_DIR = ROOT / "experiments/visual_jev_20261130"

GPU_PROFILES = {
    "1": {
        "uuid": "GPU-92242dd2-a0bc-2676-f0c5-44aac0bf774f",
        "numa_node": 0,
        "srv_cpus": "0-15",
        "sim_cpus": "16-31",
        "kit_dir": "_kit_portable_imagewam",
    },
    "2": {
        "uuid": "GPU-83bb71cf-d906-7e6e-ad35-fb2e004e8528",
        "numa_node": 1,
        "srv_cpus": "32-39",
        "sim_cpus": "40-47",
        "kit_dir": "../ur3_tda_sa_20261126/_kit_portable",
    },
}


def wait_for_socket(sock: Path, proc: subprocess.Popen, name: str, timeout_s: float = 180.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited prematurely with code {proc.returncode}")
        if sock.exists():
            return
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for {name} socket {sock}")


def _resolve_ffmpeg() -> str:
    cand = ROOT / ".venvs/imagewam/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    if cand.is_file():
        return str(cand)
    return "ffmpeg"


def verify_mp4s(out_dir: Path) -> dict:
    ff = _resolve_ffmpeg()
    checked, failed = 0, []
    for mp4 in sorted(out_dir.rglob("*.mp4")):
        checked += 1
        r = subprocess.run(
            [ff, "-v", "error", "-xerror", "-i", str(mp4), "-f", "null", "-"],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0 or r.stderr.strip():
            failed.append({"path": str(mp4), "rc": r.returncode, "err": r.stderr.strip()[:200]})
    return {"checked": checked, "failed_count": len(failed), "failed": failed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", choices=("1", "2"), default="1")
    ap.add_argument("--parcel-run-dir", required=True, type=Path)
    ap.add_argument("--parcel-ckpt", required=True, type=Path)
    ap.add_argument("--cloth-run-dir", type=Path, default=None, help="Optional: also mount Cloth champion to test dual-task MoT server")
    ap.add_argument("--cloth-ckpt", type=Path, default=None)
    ap.add_argument("--jev-lora-dir", type=Path, default=None)
    ap.add_argument("--oracle-jev", action="store_true")
    ap.add_argument("--panel-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--num-steps", type=int, default=4, help="ImageWAM ODE steps")
    ap.add_argument("--exec-steps", type=int, default=5)
    ap.add_argument("--seam-frames", type=int, default=8)
    ap.add_argument("--async-delay", type=int, default=0)
    ap.add_argument("--smooth-all-dims", action="store_true")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--no-quad", action="store_true")
    args = ap.parse_args()

    prof = GPU_PROFILES[args.gpu]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Check GPU memory safety
    mem_used = int(
        subprocess.check_output(
            ["nvidia-smi", "-i", prof["uuid"], "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
    )
    if mem_used >= 1000:
        raise RuntimeError(f"GPU {args.gpu} ({prof['uuid']}) currently occupied: {mem_used} MiB")

    registry = [{
        "task_id": "parcel_flip",
        "run_dir": str(args.parcel_run_dir.resolve()),
        "checkpoint": str(args.parcel_ckpt.resolve()),
        "default_subgoal_id": "PARCEL_STAGE1_OCCLUDED_REVEAL",
    }]
    if args.cloth_run_dir and args.cloth_ckpt:
        registry.insert(0, {
            "task_id": "cloth_pass1",
            "run_dir": str(args.cloth_run_dir.resolve()),
            "checkpoint": str(args.cloth_ckpt.resolve()),
            "default_subgoal_id": "CLOTH_PASS1_FLING",
        })
    reg_path = args.out_dir / "mot_registry.json"
    reg_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")

    sock_dir = Path(tempfile.mkdtemp(prefix=f"ur3_parcel_eval_g{args.gpu}_"))
    mot_sock = sock_dir / "mot.sock"
    jev_sock = sock_dir / "jev.sock"

    procs: list[tuple[str, subprocess.Popen]] = []
    try:
        base_env = dict(os.environ)
        base_env["CUDA_VISIBLE_DEVICES"] = prof["uuid"]

        # 1. Start Task-Routed MoT-ImageWAM Server
        mot_log = (args.out_dir / "mot_server.log").open("w")
        mot_cmd = [
            "taskset", "-c", prof["srv_cpus"],
            str(ROOT / ".venvs/imagewam/bin/python"), "-u",
            str(HERE / "ur3_multitask_mot_server.py"),
            "--registry-json", str(reg_path),
            "--sharing-mode", "shared_ae",
            "--default-task", "parcel_flip",
            "--socket", str(mot_sock),
            "--num-steps", str(args.num_steps),
            "--numa-node", str(prof["numa_node"]),
        ]
        mot_proc = subprocess.Popen(mot_cmd, cwd=ROOT, env=base_env, stdout=mot_log, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(("mot_server", mot_proc))
        wait_for_socket(mot_sock, mot_proc, "mot_server", timeout_s=180.0)
        print(f"[driver] MoT-ImageWAM ready on {mot_sock}", flush=True)

        # 2. Start Visual Jev Server (unless --oracle-jev)
        if not args.oracle_jev:
            assert args.jev_lora_dir is not None, "Must pass --jev-lora-dir when --oracle-jev is false"
            jev_log = (args.out_dir / "jev_server.log").open("w")
            jev_cmd = [
                "taskset", "-c", prof["srv_cpus"],
                str(ROOT / ".venvs/visual_jev/bin/python"), "-u",
                str(JEV_DIR / "jev_policy_server.py"),
                "--lora-dir", str(args.jev_lora_dir.resolve()),
                "--socket", str(jev_sock),
            ]
            jev_proc = subprocess.Popen(jev_cmd, cwd=ROOT, env=base_env, stdout=jev_log, stderr=subprocess.STDOUT, start_new_session=True)
            procs.append(("jev_server", jev_proc))
            wait_for_socket(jev_sock, jev_proc, "jev_server", timeout_s=180.0)
            print(f"[driver] Visual Jev ready on {jev_sock}", flush=True)

        # 3. Run persistent-session Isaac Sim Parcel rollout
        kit_root = (HERE / prof["kit_dir"]).resolve()
        kit_root.mkdir(parents=True, exist_ok=True)
        kit_args = (
            f"--portable-root {kit_root} --/log/file={args.out_dir / 'kit.log'} "
            "--/rtx/rendermode=RaytracedLighting --/rtx/post/dlss/execMode=2 "
            "--/rtx/reflections/enabled=false --/rtx/indirectDiffuse/enabled=false "
            "--/rtx/ambientOcclusion/enabled=false --/renderer/multiGpu/enabled=false "
            "--/renderer/multiGpu/activeCudaGpus=0, --/plugins/carb.tasking.plugin/threadCount=5"
        )
        sim_cmd = [
            "taskset", "-c", prof["sim_cpus"],
            str(ROOT / ".venvs/isaac61/bin/python"), "-u",
            str(HERE / "parcel_policy_env.py"),
            "--viz", "kit",
            "--livestream", "0",
            "--headless",
            "--device", "cuda:0",
            "--kit_args=" + kit_args,
            "--panel-dir", str(args.panel_dir.resolve()),
            "--out-dir", str(args.out_dir.resolve()),
            "--policy-socket", str(mot_sock),
            "--task-id", "parcel_flip",
            "--exec-steps", str(args.exec_steps),
            "--seam-frames", str(args.seam_frames),
            "--async-delay", str(args.async_delay),
        ]
        if args.oracle_jev:
            sim_cmd.append("--oracle-jev")
        else:
            sim_cmd.extend(["--jev-socket", str(jev_sock)])
        if args.max_episodes is not None:
            sim_cmd.extend(["--max-episodes", str(args.max_episodes)])
        if args.no_quad:
            sim_cmd.append("--no-quad")
        if args.smooth_all_dims:
            sim_cmd.append("--smooth-all-dims")

        sim_env = dict(base_env)
        rt_dir = ROOT / "code/UR3_Conveyor_Scene/runtime"
        isaaclab_path = rt_dir / "vendor/IsaacLab"
        sim_env["ISAACLAB_PATH"] = str(isaaclab_path)
        pp_parts = [str(rt_dir), "/data1/zw/robotics/llj/ur3_conveyor_box_flip/src"]
        if (isaaclab_path / "source").is_dir():
            pp_parts.extend(str(d) for d in sorted((isaaclab_path / "source").iterdir()) if d.is_dir())
        if sim_env.get("PYTHONPATH"):
            pp_parts.append(sim_env["PYTHONPATH"])
        sim_env["PYTHONPATH"] = ":".join(pp_parts)
        sim_env["OMNI_KIT_ACCEPT_EULA"] = "YES"
        sim_env["OMNI_KIT_DISABLE_TELEMETRY"] = "1"
        sim_env["PYTHONNOUSERSITE"] = "1"
        if Path("/usr/share/vulkan/icd.d/nvidia_icd.json").is_file():
            sim_env.setdefault("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/nvidia_icd.json")
        if Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json").is_file():
            sim_env.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")

        sim_log = (args.out_dir / "sim_eval.log").open("w")
        sim_proc = subprocess.Popen(sim_cmd, cwd=ROOT, env=sim_env, stdout=sim_log, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(("isaac_sim", sim_proc))
        rc = sim_proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, sim_cmd)

        # 4. Verify every MP4 with ffmpeg -xerror
        mp4_audit = verify_mp4s(args.out_dir)
        (args.out_dir / "mp4_audit.json").write_text(json.dumps(mp4_audit, indent=2) + "\n", encoding="utf-8")
        print(f"[driver] MP4 audit: {mp4_audit}", flush=True)
        if mp4_audit["failed_count"] > 0:
            raise RuntimeError(f"MP4 audit failed on {mp4_audit['failed_count']} files!")
    finally:
        for name, proc in reversed(procs):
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
                try:
                    sock.unlink()
                except OSError:
                    pass
        try:
            sock_dir.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    main()
