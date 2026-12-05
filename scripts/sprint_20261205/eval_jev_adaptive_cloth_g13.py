#!/usr/bin/env python3
"""Closed-loop Isaac Sim evaluator for Visual Jev-2B Garment-Adaptive UR3-CAS + Early-Stop Park Cloth Policy."""
from __future__ import annotations

import argparse
import math
import runpy
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/imagewam_20261127")
ROOT = HERE.parents[1]
PREV = ROOT / "experiments/ur3_tda_sa_20261126"
for p in (str(HERE), str(PREV)):
    if p not in sys.path:
        sys.path.insert(0, p)


def install_request_schedule(executor, *, measure_wall, minimum_plan_age=0, clock=time.perf_counter):
    """Account for measured latency and select a minimum waypoint offset on adoption."""
    if not 0 <= minimum_plan_age < 28:
        raise ValueError("minimum waypoint offset must be within the FK-checked horizon")

    class RequestSchedule(executor.UR3CASSchedule):
        def adopt(self, frame):
            extra = 0
            if self.pending is not None and self.pending.arrival == frame:
                age = frame - self.pending.observed
                extra = max(0, minimum_plan_age - age)
                if extra:
                    self.pending.actions = self.pending.actions[extra:]
            arrival = super().adopt(frame)
            if arrival is not None and minimum_plan_age:
                arrival["additional_prediction_steps"] = extra
            return arrival

        def step(self, frame, query, fallback):
            if not measure_wall:
                return super().step(frame, query, fallback)
            wall = None

            def timed_query():
                nonlocal wall
                start = clock()
                actions = query()
                wall = clock() - start
                self.delays = [max(1, math.ceil(wall * 30))]
                return actions

            row, timing = super().step(frame, timed_query, fallback)
            if wall is not None:
                timing["request"]["measured_wall_s"] = wall
            return row, timing

    executor.UR3CASSchedule = RequestSchedule


def install_execution_guard(executor, max_drop_mm=None, fk=None, *, preserve_direction=False):
    """Wrap the final command before the executor's existing swept-clearance guard."""
    if max_drop_mm is not None and (not math.isfinite(max_drop_mm) or not 0 < max_drop_mm < 60):
        raise ValueError("near-belt descent limit must be between 0 and 60 mm per frame")
    if fk is None:
        from ur3_fk_guard import UR3FKClearanceGuard
        fk = UR3FKClearanceGuard(fast_fk=True)

    class LimitedActions(executor.LivePolicyActions):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            original_guard = self.action_guard
            self.descent_checks = {}

            if preserve_direction:
                original_step = self.schedule.step

                def remember_request(frame, query, fallback):
                    row, timing = original_step(frame, query, fallback)
                    self.requested_row = row
                    return row, timing

                self.schedule.step = remember_request

            def limit(arm, joints, width, previous_joints, previous_width):
                side = ("Left", "Right")[arm]
                start = time.perf_counter()
                direction_changed = False
                changed = False
                if preserve_direction:
                    first = 7 * arm
                    desired = self.requested_row[first:first + 6].clip(self.joint_limits[:, 0], self.joint_limits[:, 1])
                    joints, direction_changed = fk.preserve_near_belt_joint_direction(
                        side, desired, joints, previous_joints, width
                    )
                if max_drop_mm is not None:
                    joints, width, changed = fk.limit_near_belt_descent(
                        side, joints, width, previous_joints, previous_width, max_drop_mm / 1000
                    )
                self.descent_checks[side] = {"limited": changed, "direction_limited": direction_changed,
                                             "wall_ms": 1000 * (time.perf_counter() - start)}
                if original_guard is not None:
                    return original_guard(arm, joints, width, previous_joints, previous_width)
                return joints, width

            self.action_guard = limit

        def __getitem__(self, key):
            index = key[0]
            new_frame = index != self.current_index
            result = super().__getitem__(key)
            if new_frame:
                self.records[-1]["near_belt_descent"] = self.descent_checks.copy()
            return result

    executor.LivePolicyActions = LimitedActions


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
    import eval_imagewam as ei
    import run_closed_loop_eval as base_eval
    from ur3_fk_guard import sleeve_guard_mm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--short-checkpoint", type=Path, default=None)
    parser.add_argument("--long-checkpoint", type=Path, default=None)
    parser.add_argument("--expert-cache-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--jev-lora-dir",
        type=Path,
        default=ROOT / "experiments/visual_jev_20261130/jev_2b_3task_full600_lora/best_lora",
    )
    parser.add_argument("--short-exec", type=int, default=2)
    parser.add_argument("--short-seam", type=int, default=5)
    parser.add_argument("--short-num-steps", type=int, default=6)
    parser.add_argument("--short-delay-ticks", type=int, default=None)
    parser.add_argument("--long-exec", type=int, default=5)
    parser.add_argument("--long-seam", type=int, default=8)
    parser.add_argument("--long-num-steps", type=int, default=4)
    parser.add_argument("--long-delay-ticks", type=int, default=None)
    parser.add_argument("--borderline-recheck-prob", type=float, default=0.0)
    parser.add_argument("--garment-prompt-mode", action="store_true")
    parser.add_argument("--early-stop-threshold", type=float, default=0.85)
    parser.add_argument("--early-stop-min-t", type=float, default=4.5)
    parser.add_argument("--fast-fk", action="store_true", help="Use convex hull vertices and reuse clearance on safe targets")
    parser.add_argument("--short-fk-guard-mm", type=sleeve_guard_mm)
    parser.add_argument("--short-left-close-age-compensation", action="store_true")
    parser.add_argument("--short-left-close-delay-frames", type=int, choices=range(50), default=0)
    parser.add_argument("--short-release-after-s", type=float, default=None)
    parser.add_argument("--long-fk-guard-mm", type=sleeve_guard_mm)
    parser.add_argument("--after-grasp-fk-mm", type=sleeve_guard_mm)
    parser.add_argument("--audit-routing", action="store_true")
    parser.add_argument("--audit-fk", action="store_true")
    parser.add_argument("--minimum-plan-age-frames", type=int, choices=range(28), default=0,
                        help="Adopt at least this predicted waypoint when commands arrive early, without delaying the request")
    parser.add_argument("--measured-request-delay", action="store_true",
                        help="Charge wall time for observation, routing, weight switch, inference and IPC on each query")
    parser.add_argument("--fk-guard-mm", type=float, default=0.0)
    parser.add_argument("--near-belt-proportional-joints", action="store_true",
                        help="Preserve coordinated joint direction when axis clipping causes a deep near-belt dip")
    parser.add_argument("--max-near-belt-descent-mm", type=float,
                        help="Limit commanded descent per 30 Hz frame in the final 60 mm above the belt")
    parser.add_argument("--delay-ticks", type=int, default=6)
    parser.add_argument("--panel", choices=("val14", "test12", "test26", "expert6", "hard8", "blind12"), required=True)
    parser.add_argument("--scene-slice", type=str, default=None, help="Optional start:end slice for 2-GPU sharding")
    parser.add_argument("--no-summarize", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--gpu-id", choices=("0", "1", "2", "3"), default="3")
    parser.add_argument("--episode-min-free-mib", type=int, default=0,
                        help="Optional cooperative co-tenancy gate: wait for memory.free >= N MiB before startup & each scene")
    args = parser.parse_args()

    def _wait_free_mib(req_mib: int, tag: str) -> None:
        if req_mib <= 0:
            return
        tw = time.monotonic()
        while True:
            fm = int(
                subprocess.check_output(
                    ["nvidia-smi", "-i", profile["uuid"], "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
            )
            if fm >= req_mib:
                return
            if time.monotonic() - tw > 900:
                raise TimeoutError(f"Timed out waiting for GPU {args.gpu_id} free >= {req_mib} MiB at {tag} (cur={fm})")
            time.sleep(3.0)

    profile = ei.GPU_PROFILES[args.gpu_id]
    ei.check_gpu_numa_health(profile)
    if args.episode_min_free_mib > 0:
        _wait_free_mib(max(int(args.episode_min_free_mib) + 12000, 26500), "server_startup")
    args.out.mkdir(parents=True, exist_ok=True)
    scenes = base_eval.load_panel(args.panel)
    if args.scene_slice:
        s0, s1 = [int(x) if x else None for x in args.scene_slice.split(":")]
        scenes = scenes[s0:s1]

    proto = base_eval.read(base_eval.BASE_EVAL / "protocol.json")
    entry_point = base_eval.BASE_EVAL / "source/e15_env.py"
    ffmpeg_bin = proto["ffmpeg"]
    rules = base_eval.read(ROOT / "eval/quality/policy.json")

    base_eval.sim.OUT = args.out / f"_sim_work_g{args.gpu_id}"
    base_eval.sim.OUT.mkdir(parents=True, exist_ok=True)
    base_eval.sim.PLAN = base_eval.BASE_EVAL / "protocol.json"
    env = base_eval.sim.simulation_environment()
    if args.max_near_belt_descent_mm is not None:
        if not math.isfinite(args.max_near_belt_descent_mm) or not 0 < args.max_near_belt_descent_mm < 60:
            parser.error("near-belt descent limit must be between 0 and 60 mm per frame")
        env["UR3_ASTRA_DESCENT_MM"] = str(args.max_near_belt_descent_mm)
    if args.near_belt_proportional_joints:
        env["UR3_ASTRA_PROPORTIONAL_JOINTS"] = "1"
    if (args.measured_request_delay or args.minimum_plan_age_frames
            or args.max_near_belt_descent_mm is not None or args.near_belt_proportional_joints):
        if args.measured_request_delay and (args.short_delay_ticks is not None or args.long_delay_ticks is not None):
            parser.error("per-request latency and fixed sleeve delays are mutually exclusive")
        env["UR3_ASTRA_CONTROL_ENTRY"] = str(entry_point)
        env["UR3_ASTRA_MEASURE_WALL"] = str(int(args.measured_request_delay))
        env["UR3_ASTRA_MIN_PLAN_AGE"] = str(args.minimum_plan_age_frames)
        entry_point = Path(__file__).resolve()

    sock_dir = Path(tempfile.mkdtemp(prefix=f"ur3_jevadapt_g{args.gpu_id}_"))
    jev_sock = sock_dir / "jev.sock"
    pol_sock = sock_dir / "policy.sock"
    dec_log = args.out / f"adaptive_decisions_g{args.gpu_id}.jsonl"

    jev_env = dict(os.environ)
    jev_env.update({"CUDA_VISIBLE_DEVICES": profile["uuid"], "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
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
        jev_proc = subprocess.Popen(jev_cmd, cwd=ROOT, env=jev_env, stdout=jev_log, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.monotonic()
        while not jev_sock.is_socket():
            if jev_proc.poll() is not None:
                raise RuntimeError(f"Visual Jev server exited ({jev_proc.returncode}). Check {jev_log_path}")
            if time.monotonic() - t0 > 300:
                raise TimeoutError("Visual Jev server timed out")
            time.sleep(0.5)
        print(f"Visual Jev-2B (3-Task) ready on {jev_sock} ({time.monotonic()-t0:.1f}s)", flush=True)

        srv_env = dict(os.environ)
        srv_env.update({
            "CUDA_VISIBLE_DEVICES": profile["uuid"],
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": f"{ROOT}/third_party/ImageWAM/src:{ROOT}/third_party/flux2/src:{ROOT}/third_party/flux2",
        })
        srv_cmd = [
            "taskset", "-c", profile["srv_cpus"],
            str(ROOT / ".venvs/imagewam/bin/python"), "-B", "-u",
            str(HERE / "ur3_jev_adaptive_cloth_server.py"),
            "--run-dir", str(args.run_dir),
            "--checkpoint", str(args.checkpoint),
            "--jev-socket", str(jev_sock),
            "--short-exec", str(args.short_exec),
            "--short-seam", str(args.short_seam),
            "--short-num-steps", str(args.short_num_steps),
            "--long-exec", str(args.long_exec),
            "--long-seam", str(args.long_seam),
            "--long-num-steps", str(args.long_num_steps),
            "--borderline-recheck-prob", str(args.borderline_recheck_prob),
            "--early-stop-threshold", str(args.early_stop_threshold),
            "--early-stop-min-t", str(args.early_stop_min_t),
            "--fk-guard-mm", str(args.fk_guard_mm),
            "--expert-cache-device", str(args.expert_cache_device),
            "--socket", str(pol_sock),
            "--decision-log", str(dec_log),
            "--numa-node", str(profile["numa_node"]),
        ]
        for sleeve, floor in (("short", args.short_fk_guard_mm), ("long", args.long_fk_guard_mm)):
            if floor is not None:
                srv_cmd.extend([f"--{sleeve}-fk-guard-mm", str(floor)])
        if args.short_left_close_age_compensation:
            srv_cmd.append("--short-left-close-age-compensation")
        if args.short_left_close_delay_frames:
            srv_cmd.extend(["--short-left-close-delay-frames", str(args.short_left_close_delay_frames)])
        if args.short_release_after_s is not None:
            srv_cmd.extend(["--short-release-after-s", str(args.short_release_after_s)])
        if args.after_grasp_fk_mm is not None:
            srv_cmd.extend(["--after-grasp-fk-mm", str(args.after_grasp_fk_mm)])
        if args.fast_fk:
            srv_cmd.append("--fast-fk")
        if args.audit_routing:
            srv_cmd.append("--audit-routing")
        if args.audit_fk:
            srv_cmd.append("--audit-fk")
        if args.short_checkpoint is not None:
            srv_cmd.extend(["--short-checkpoint", str(args.short_checkpoint)])
        if args.long_checkpoint is not None:
            srv_cmd.extend(["--long-checkpoint", str(args.long_checkpoint)])
        if args.short_delay_ticks is not None:
            srv_cmd.extend(["--short-delay-ticks", str(args.short_delay_ticks)])
        if args.long_delay_ticks is not None:
            srv_cmd.extend(["--long-delay-ticks", str(args.long_delay_ticks)])
        if args.garment_prompt_mode:
            srv_cmd.append("--garment-prompt-mode")
        srv_log_path = args.out / f"policy_server_g{args.gpu_id}.log"
        srv_log = srv_log_path.open("w")
        srv_proc = subprocess.Popen(srv_cmd, cwd=ROOT, env=srv_env, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True)
        ready_file = sock_dir / "ready.json"
        t_wait = time.monotonic()
        while not ready_file.is_file():
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Adaptive Cloth server exited ({srv_proc.returncode}). Check {srv_log_path}")
            if time.monotonic() - t_wait > 600:
                raise TimeoutError("Adaptive Cloth server timed out")
            time.sleep(1.0)
        ready_meta = base_eval.read(ready_file)
        if args.audit_routing:
            base_eval.write(args.out / "policy_ready.json", ready_meta)
        print("Adaptive Cloth server ready:", ready_meta, flush=True)

        exec_cfg = {
            "mode": "ur3_cas",
            "execute_steps": args.long_exec,
            "seam_frames": args.long_seam,
            "blend_shape": "cosine",
            "smooth_grippers": False,
            "expected_prompt": ready_meta["prompt"],
            "override_delays": args.delay_ticks,
        }
        rows = []
        for scene in scenes:
            _wait_free_mib(int(args.episode_min_free_mib), f"scene_{scene['seed']}")
            row = ei.run_scene_on_gpu(
                scene, pol_sock, args.out, exec_cfg, env, entry_point, rules, ffmpeg_bin,
                "VisualJev2B_Adaptive_ImageWAM", 0, profile,
            )
            rows.append(row)
        if not args.no_summarize:
            base_eval.summarize(rows, args.label, args.out)
    finally:
        _kill_proc(srv_proc)
        _kill_proc(jev_proc)
        if srv_log is not None:
            srv_log.close()
        jev_log.close()


if __name__ == "__main__":
    if "live_pi05_actions" in sys.modules and "UR3_ASTRA_CONTROL_ENTRY" in os.environ:
        source = Path(os.environ.pop("UR3_ASTRA_CONTROL_ENTRY")).resolve(strict=True)
        install_request_schedule(sys.modules["live_pi05_actions"],
                                 measure_wall=bool(int(os.environ.pop("UR3_ASTRA_MEASURE_WALL"))),
                                 minimum_plan_age=int(os.environ.pop("UR3_ASTRA_MIN_PLAN_AGE")))
        descent_mm = os.environ.pop("UR3_ASTRA_DESCENT_MM", None)
        proportional = os.environ.pop("UR3_ASTRA_PROPORTIONAL_JOINTS", None) == "1"
        if descent_mm is not None or proportional:
            install_execution_guard(sys.modules["live_pi05_actions"], float(descent_mm) if descent_mm else None,
                                    preserve_direction=proportional)
        sys.path.insert(0, str(source.parent))
        sys.argv[0] = str(source)
        runpy.run_path(str(source), run_name="__main__")
    else:
        main()
