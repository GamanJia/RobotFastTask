#!/usr/bin/env python3
"""Standardized GPU-1 / NUMA0-isolated closed-loop Isaac Sim evaluator for ImageWAM on UR3.

Strictly uses:
- Local GPU 1 ONLY (UUID GPU-92242dd2-a0bc-2676-f0c5-44aac0bf774f) for BOTH ImageWAM policy
  (~10.5 GiB BF16) and Isaac Sim renderer (~7 GiB) -> ~18 GiB / 46 GiB, zero interference
  with Track 1 on GPU 2 or other users on GPUs 0 & 3.
- NUMA0 CPUs ONLY (0-15 policy server, 16-31 Isaac Sim), zero interference with Track 1 NUMA1 (32-47).
- Exact same scoring protocol (`score_speed_quality.py`, 70% body coverage, 9.97s cap, ffmpeg mp4
  verification, `expert6` & `hard8` held-out panels, `ur3_cas` executor) for apples-to-apples
  comparison against pi0.5.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PREV = ROOT / "experiments/ur3_tda_sa_20261126"
sys.path[:0] = [str(PREV)]

import run_closed_loop_eval as base_eval

GPU_PROFILES = {
    "0": {
        "uuid": "GPU-90fd3673-10b8-33da-3bc2-15cd3a418cf2",
        "numa_node": 0,
        "srv_cpus": "0-15",
        "sim_cpus": "16-31",
        "kit_dir": "_kit_portable_imagewam_gpu0",
    },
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
    "3": {
        "uuid": "GPU-6e509d56-bc09-22b6-f396-a4c39e16a908",
        "numa_node": 1,
        "srv_cpus": "48-55",
        "sim_cpus": "56-63",
        "kit_dir": "_kit_portable_imagewam_gpu3",
    },
}


def check_gpu_numa_health(profile: dict) -> None:
    fields = Path("/proc/meminfo").read_text().splitlines()
    avail_kb = int(next(r.split()[1] for r in fields if r.startswith("MemAvailable:")))
    if avail_kb < 48 * 1024**2:
        raise RuntimeError(f"Low MemAvailable: {avail_kb / 1024**2:.1f} GiB")
    node = profile["numa_node"]
    numa = Path(f"/sys/devices/system/node/node{node}/meminfo").read_text().splitlines()
    nmap = {r.split()[2].rstrip(":"): int(r.split()[3]) for r in numa if len(r.split()) >= 4}
    n_avail_kb = nmap.get("MemFree", 0) + nmap.get("FilePages", 0)
    if n_avail_kb < 24 * 1024**2:
        raise RuntimeError(f"Low NUMA{node} MemFree+FilePages: {n_avail_kb / 1024**2:.1f} GiB")
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            profile["uuid"],
            "--query-gpu=temperature.gpu,ecc.errors.uncorrected.volatile.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=8,
    ).strip()
    temp, ecc = [int(x.strip()) for x in out.split(",")]
    if temp >= 82 or ecc != 0:
        raise RuntimeError(f"GPU {profile['uuid']} unhealthy: temp={temp}C ecc={ecc}")


def run_scene_on_gpu(
    scene,
    socket_path: Path,
    out_dir: Path,
    exec_cfg: dict,
    env: dict,
    entry_point: Path,
    rules: dict,
    ffmpeg_bin: str,
    model_name: str,
    step_num: int,
    profile: dict,
):
    case_dir = out_dir / "cases" / str(scene["seed"])
    metrics_path = case_dir / "metrics.json"
    if metrics_path.is_file():
        return base_eval.read(metrics_path)
    check_gpu_numa_health(profile)
    case_dir.mkdir(parents=True, exist_ok=True)

    delays = exec_cfg.get("override_delays")
    if delays is None:
        delays = scene["warm_latency_ticks_by_request"]
    else:
        delays = [int(delays)] * 150
    scene_exec = {k: v for k, v in exec_cfg.items() if k != "override_delays"}
    scene_exec["delays"] = delays
    cfg_path = case_dir / "execution.json"
    base_eval.write(cfg_path, scene_exec)

    kit_root = HERE / profile["kit_dir"]
    kit_root.mkdir(parents=True, exist_ok=True)
    kit = (
        f"--portable-root {kit_root} --/log/file={case_dir / 'kit.log'} "
        "--/rtx/rendermode=RaytracedLighting --/rtx/post/dlss/execMode=2 "
        "--/rtx/reflections/enabled=false --/rtx/indirectDiffuse/enabled=false "
        "--/rtx/ambientOcclusion/enabled=false --/renderer/multiGpu/enabled=false "
        "--/renderer/multiGpu/activeCudaGpus=0, --/plugins/carb.tasking.plugin/threadCount=5"
    )
    recorder = ROOT / "experiments/fullparameter/top_mixed_400_chi0_full_20261125/run_recording_main_only.py"
    args = [
        "taskset", "-c", profile["sim_cpus"],
        str(base_eval.sim.ISAAC), "-u", str(recorder), str(PREV / "run_with_ur3_cas.py"), str(entry_point),
        "--viz", "kit", "--livestream", "0", "--device", "cuda:0", "--kit_args=" + kit,
        *scene["arguments"],
        "--out", str(case_dir),
        "--policy-socket", str(socket_path),
        "--policy-experiment", model_name,
        "--policy-checkpoint-step", str(step_num),
        "--policy-model-kind", "full",
        "--policy-noise-seed", str(scene["noise_seed"]),
    ]
    run_env = dict(env)
    run_env["CUDA_VISIBLE_DEVICES"] = profile["uuid"]
    run_env["PYTHONPATH"] = f"{PREV}:{run_env.get('PYTHONPATH', '')}"
    run_env["UR3_EXECUTION_CONFIG"] = str(cfg_path)

    t0 = time.monotonic()
    with (case_dir / "run.log").open("w") as log:
        proc = subprocess.Popen(
            args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=run_env, start_new_session=True
        )
        try:
            while proc.poll() is None:
                check_gpu_numa_health(profile)
                if not socket_path.is_socket() or time.monotonic() - t0 > 900:
                    raise RuntimeError("Policy socket lost or Isaac rollout timed out")
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    continue
            if proc.returncode != 0:
                raise subprocess.CalledProcessError(proc.returncode, args)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=25)

    mp4 = case_dir / "main.mp4"
    base_eval.verify_mp4(mp4, ffmpeg_bin)
    sc_policy = {**rules, "min_body_coverage": base_eval.BODY_COVERAGE}
    res = base_eval.score(
        case_dir, scene, sc_policy, observation_cap_s=base_eval.OBSERVATION_CAP_S, include_endpoint_coverage=True
    )
    report = base_eval.read(case_dir / "report.json")
    attach = report.get("attach_log", [])
    left_att = any(e["arm"] == "Left" and e["event"] == "attach" and e["nodes"] >= 3 for e in attach)
    right_att = any(e["arm"] == "Right" and e["event"] == "attach" and e["nodes"] >= 3 for e in attach)
    actions = base_eval.read(case_dir / "policy_actions.json")
    wall_ms = [a["inference_wall_s"] * 1000.0 for a in actions if a.get("queried")][1:]
    res.update(
        seed=scene["seed"],
        garment_type=scene["garment_type"],
        left_attached=left_att,
        right_attached=right_att,
        final_phase=report.get("final_phase"),
        wall_s=round(time.monotonic() - t0, 1),
        infer_median_ms=round(statistics.median(wall_ms), 1) if wall_ms else None,
        main_mp4=str(mp4),
    )
    base_eval.write(metrics_path, res)
    print(
        f"  [{scene['seed']} {scene['garment_type']:5s}] pass={res['success']} "
        f"t={res['stable_success_confirmation_s']} body={res['endpoint_body_coverage']*100:.1f}% "
        f"whole={res['endpoint_whole_coverage']*100:.1f}% abort={bool(res['safety_stop'])} "
        f"L={left_att} R={right_att} infer={res['infer_median_ms']}ms wall={res['wall_s']}s",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--panel", choices=("val14", "test12", "test26", "expert6", "hard8", "blind12"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--mode", choices=("ur3_cas", "frozen_wait", "chi0_official_43"), default="ur3_cas")
    parser.add_argument("--seam-frames", type=int, default=8)
    parser.add_argument("--execute-steps", type=int, default=5)
    parser.add_argument("--delay-ticks", type=int, default=None, help="If None, auto-set from measured steady_infer_ms at 30Hz (min 1)")
    parser.add_argument("--num-steps", type=int, default=5)
    parser.add_argument("--consensus-k", type=int, default=1)
    parser.add_argument("--consensus-mode", type=str, choices=("medoid", "medoid24", "cluster3"), default="medoid")
    parser.add_argument("--smooth-grippers", action="store_true")
    parser.add_argument("--gpu-id", choices=("0", "1", "2", "3"), default="0")
    parser.add_argument("--scene-slice", type=str, default=None, help="Optional start:end slice for multi-GPU sharding")
    parser.add_argument("--no-summarize", action="store_true", help="Skip writing partial summary.json on shard workers")
    args = parser.parse_args()

    profile = GPU_PROFILES[args.gpu_id]
    check_gpu_numa_health(profile)
    args.out.mkdir(parents=True, exist_ok=True)
    scenes = base_eval.load_panel(args.panel)
    if args.scene_slice:
        s0, s1 = [int(x) if x else None for x in args.scene_slice.split(":")]
        scenes = scenes[slice(s0, s1)]
    proto = base_eval.read(base_eval.BASE_EVAL / "protocol.json")
    entry_point = base_eval.BASE_EVAL / "source/e15_env.py"
    ffmpeg_bin = proto["ffmpeg"]
    rules = base_eval.read(ROOT / "eval/quality/policy.json")

    base_eval.sim.OUT = args.out / f"_sim_work_g{args.gpu_id}"
    base_eval.sim.OUT.mkdir(parents=True, exist_ok=True)
    base_eval.sim.PLAN = base_eval.BASE_EVAL / "protocol.json"
    env = base_eval.sim.simulation_environment()

    sock_dir = Path(tempfile.mkdtemp(prefix=f"ur3_iwam_g{args.gpu_id}_"))
    sock_path = sock_dir / "policy.sock"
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
        str(HERE / "ur3_imagewam_policy_server.py"),
        "--run-dir", str(args.run_dir),
        "--checkpoint", str(args.checkpoint),
        "--socket", str(sock_path),
        "--num-steps", str(args.num_steps),
        "--consensus-k", str(args.consensus_k),
        "--consensus-mode", str(args.consensus_mode),
        "--numa-node", str(profile["numa_node"]),
    ]
    srv_log_path = args.out / f"policy_server_g{args.gpu_id}.log"
    srv_log = srv_log_path.open("w")
    srv = subprocess.Popen(
        server_cmd, cwd=ROOT, env=server_env, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True
    )
    try:
        ready_file = sock_dir / "ready.json"
        t_wait = time.monotonic()
        while not ready_file.is_file():
            if srv.poll() is not None:
                raise RuntimeError(f"Policy server exited early ({srv.returncode}). Check {srv_log_path}")
            if time.monotonic() - t_wait > 600:
                raise TimeoutError("Policy server timed out loading checkpoint")
            time.sleep(1.0)
        ready_meta = base_eval.read(ready_file)
        print("Policy server ready:", ready_meta, flush=True)

        delay_ticks = args.delay_ticks
        if delay_ticks is None:
            import math
            steady_ms = float(ready_meta.get("steady_infer_ms", 150.0))
            delay_ticks = max(1, int(math.ceil(steady_ms / (1000.0 / 30.0))))
            print(f"Auto delay_ticks={delay_ticks} from steady_infer_ms={steady_ms:.1f}ms (30Hz)", flush=True)

        exec_cfg = {
            "mode": args.mode,
            "execute_steps": args.execute_steps,
            "seam_frames": args.seam_frames,
            "blend_shape": "cosine",
            "smooth_grippers": bool(args.smooth_grippers),
            "expected_prompt": ready_meta["prompt"],
            "override_delays": delay_ticks,
        }
        model_name = args.run_dir.name
        stem = args.checkpoint.stem
        step_num = int(stem.split("_")[-1]) if stem.split("_")[-1].isdigit() else 0
        rows = []
        for scene in scenes:
            row = run_scene_on_gpu(
                scene, sock_path, args.out, exec_cfg, env, entry_point, rules, ffmpeg_bin, model_name, step_num, profile
            )
            rows.append(row)
        if not args.no_summarize:
            base_eval.summarize(rows, args.label, args.out)
    finally:
        try:
            os.killpg(srv.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        srv.wait(timeout=15)
        srv_log.close()


if __name__ == "__main__":
    main()
