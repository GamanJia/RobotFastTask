#!/usr/bin/env python3
"""100% Isaac-Free Unified 30 Hz Real-Robot Mixed-Belt Online RL Controller.

Features for real-robot demonstration & live on-robot RL adaptation:
  - 30 Hz continuous RGB frame buffering (ensures >= 4 frames for accurate motion-parallax height)
  - Entry-zone centroid trigger gate + cooldown debounce (zero half-cropped or double triggers!)
  - Fast post-retract reward capture + FOV border-clip rejection (never corrupts online RL!)
  - Automatic sim-to-real prior discount on first real adaptation update
  - Optional annotated pre/post debug snapshots (`debug_snaps/`) for commissioning & live demo
  - Day-1 `--demo-route` manual single-task override (run cloth/parcel online RL even before Jev refresh!)
"""
from __future__ import annotations

from multiprocessing.connection import Client
from pathlib import Path
import math
import time
from typing import Any, Callable

import cv2
import numpy as np

from real_online_rl_server import UnifiedRealRLService
from real_perception import RealBeltPerception
from real_primitives import RealClothFlingPrimitive, RealParcelFlipPrimitive
from real_reward_evaluator import evaluate_real_cloth_reward, evaluate_real_parcel_reward
from real_robot_adapter import RealRobotAdapter, ShadowReplayAdapter
from ur3_pure_kinematics import ConfigurableUR3FKGuard, PureUR3AGKinematics
from workstation_config import DEFAULT_CALIB_PATH, KIT_ROOT, WorkstationConfig


DEMO_ROUTE_PRESETS: dict[str, dict[str, str]] = {
    "cloth_long": {"Q1_route": "CLOTH", "Q2_cloth_garment": "LONG"},
    "cloth_short": {"Q1_route": "CLOTH", "Q2_cloth_garment": "SHORT"},
    "soft_down": {"Q1_route": "SOFT_PARCEL", "Q2_soft_parcel_stage1": "FACE_DOWN_FLIP", "Q3_soft_parcel_qr_up": "YES"},
    "hard_down": {"Q1_route": "PARCEL", "Q2_thin_box_stage1": "FACE_DOWN_FLIP", "Q2_parcel_stage1": "FACE_DOWN_FLIP", "Q3_parcel_qr_up": "YES"},
}


class RealMixedBeltController:
    """Drop-in real-robot continuous-belt controller (zero Isaac Sim dependency)."""

    def __init__(
        self,
        cfg: WorkstationConfig,
        adapter: RealRobotAdapter,
        *,
        rl_service: UnifiedRealRLService | None = None,
        rl_socket: str | None = None,
        jev_socket: str | None = None,
        router_fn: Callable[[np.ndarray, list[str]], dict[str, str]] | None = None,
        snap_dir: str | Path | None = None,
    ):
        self.cfg = cfg
        self.adapter = adapter
        self.kin = PureUR3AGKinematics()
        self.guard = ConfigurableUR3FKGuard(cfg)
        self.perception = RealBeltPerception(cfg)
        self.cloth_prim = RealClothFlingPrimitive(cfg, self.kin, self.guard)
        self.parcel_prim = RealParcelFlipPrimitive(cfg, self.kin, self.guard)

        self.rl_service = rl_service
        self._rl_client = None
        if rl_service is None and rl_socket is not None:
            self._rl_client = Client(str(rl_socket), family="AF_UNIX", authkey=b"real-online-rl-v1")

        self._jev_client = None
        self._router_fn = router_fn
        if router_fn is None and jev_socket is not None:
            self._jev_client = Client(str(jev_socket), family="AF_UNIX", authkey=b"ur3-visual-jev")

        if snap_dir is not None:
            self.snap_dir = Path(snap_dir)
        else:
            sd = Path(cfg.safety.debug_snap_dir)
            self.snap_dir = sd if sd.is_absolute() else (KIT_ROOT / sd)
        if cfg.safety.save_debug_snaps:
            self.snap_dir.mkdir(parents=True, exist_ok=True)

        self.event_log: list[dict[str, Any]] = []
        self._event_counter = 0

    def query_router(self, rgb: np.ndarray, questions: list[str]) -> dict[str, str]:
        if self._router_fn is not None:
            return self._router_fn(rgb, questions)
        if self._jev_client is None:
            raise RuntimeError("Neither jev_socket nor router_fn was configured")
        self._jev_client.send({"rgb": rgb, "questions": questions})
        reply = self._jev_client.recv()
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return {q: v["answer"] for q, v in reply["results"].items()}

    def _call_rl(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.rl_service is not None:
            return self.rl_service.handle_request(req)
        assert self._rl_client is not None, "RL service/socket not configured"
        self._rl_client.send(req)
        return self._rl_client.recv()

    def _save_annotated_snap(
        self,
        tag: str,
        rgb: np.ndarray,
        lines: list[str],
        points_world_xy: list[tuple[np.ndarray, tuple[int, int, int], str]] | None = None,
    ) -> str | None:
        if not self.cfg.safety.save_debug_snaps:
            return None
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if points_world_xy:
            for xy, color, lbl in points_world_xy:
                uv = self.perception.cam.world_to_pixel(float(xy[0]), float(xy[1]))
                if uv is not None:
                    u, v = int(round(uv[0])), int(round(uv[1]))
                    cv2.circle(bgr, (u, v), 7, color, -1)
                    cv2.circle(bgr, (u, v), 9, (255, 255, 255), 2)
                    cv2.putText(bgr, lbl, (u + 10, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        for i, txt in enumerate(lines[:5]):
            y = 24 + 22 * i
            cv2.putText(bgr, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3)
            cv2.putText(bgr, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
        out_p = self.snap_dir / f"event_{self._event_counter:04d}_{tag}.jpg"
        cv2.imwrite(str(out_p), bgr)
        return str(out_p)

    def _execute_trajectory(self, traj14: np.ndarray, *, grasp_check_step: int | None = None) -> dict[str, Any]:
        dt = 1.0 / float(self.cfg.safety.control_hz)
        grasp_widths = (0.004, 0.004)
        min_clr = float("inf")
        peak_vel = 0.0
        prev = self.adapter.get_state14()
        self.guard.reset_velocity_state()

        for i, tgt14 in enumerate(traj14):
            if self.adapter.is_estopped():
                return {"aborted": True, "reason": "estop", "grasp_widths": grasp_widths, "min_clr_mm": min_clr, "peak_vel": peak_vel}
            safe14, info = self.guard.filter_command14(tgt14, prev, dt_s=dt)
            min_clr = min(min_clr, info["min_clearance_mm"])
            peak_vel = max(peak_vel, info["peak_joint_vel_rad_s"])
            if info["safety_stop"]:
                self.adapter.trigger_estop(f"FK clearance violation: {info['min_clearance_mm']:.2f} mm")
                return {"aborted": True, "reason": "fk_safety_stop", "grasp_widths": grasp_widths, "min_clr_mm": min_clr, "peak_vel": peak_vel}
            self.adapter.send_cmd14(safe14)
            prev = safe14
            if grasp_check_step is not None and i == int(grasp_check_step):
                st = self.adapter.get_state14()
                grasp_widths = (float(st[6]), float(st[13]))
        return {"aborted": False, "grasp_widths": grasp_widths, "min_clr_mm": min_clr, "peak_vel": peak_vel}

    def _return_home(self, mode: str = "parcel", steps: int | None = None) -> None:
        """Velocity-aware smooth return-to-home ensuring < 0.005 rad residual across consecutive trials."""
        arm_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        home = self.cfg.home_cmd14(mode)
        hz = float(self.cfg.safety.control_hz)
        max_v = max(0.5, 0.65 * float(self.cfg.safety.max_joint_vel_rad_s))
        for _ in range(2):
            cur = self.adapter.get_state14()
            max_dq = float(np.max(np.abs(home[arm_idx] - cur[arm_idx])))
            if max_dq < 0.005 and abs(home[6] - cur[6]) < 0.002 and abs(home[13] - cur[13]) < 0.002:
                break
            n_st = int(steps) if (steps is not None and max_dq < 0.6) else max(28, int(math.ceil((max_dq / max_v) * hz)) + 12)
            us = np.linspace(1.0 / n_st, 1.0, n_st)
            ss = us * us * (3.0 - 2.0 * us)
            traj = np.array([cur + s * (home - cur) for s in ss], dtype=np.float64)
            self._execute_trajectory(traj)

    def handle_incoming_item(self, rgb: np.ndarray, t_capture_s: float) -> dict[str, Any]:
        self.perception.push_frame(t_capture_s, rgb)
        speed = self.adapter.get_belt_speed()
        r1 = self.query_router(rgb, ["Q1_route"])
        route = r1.get("Q1_route", "EMPTY")

        if route == "EMPTY":
            rec = {"route": "EMPTY", "action": "pass_through", "t": t_capture_s}
            self.event_log.append(rec)
            return rec

        self._event_counter += 1

        if route == "CLOTH":
            r2 = self.query_router(rgb, ["Q2_cloth_garment"])
            is_long = str(r2.get("Q2_cloth_garment", "LONG")).upper().startswith("LONG")
            cand = self.perception.build_cloth_bev_and_candidates(rgb, t_capture_s, speed, is_long=is_long)
            if not cand["valid"]:
                return {"route": "CLOTH", "ok": False, "reason": "no_valid_cloth_candidates"}

            sel = self._call_rl({
                "cmd": "select_cloth_pair",
                "bev": cand["bev"],
                "dino_rgb": cand["dino_rgb"],
                "pL_norm": cand["pL_norm"],
                "pR_norm": cand["pR_norm"],
                "pair_geom": cand["pair_geom"],
                "mode": self.cfg.physics.online_mode,
                "beta_epi": self.cfg.physics.cloth_lcb_beta_epi,
                "beta_obs": self.cfg.physics.cloth_lcb_beta_obs,
            })
            bi = int(sel["best_idx"])
            pL_xy = cand["pL_world"][bi]
            pR_xy = cand["pR_world"][bi]
            snap_pre = self._save_annotated_snap(
                "cloth_pre",
                rgb,
                [
                    f"CLOTH ({'LONG' if is_long else 'SHORT'}) mode={self.cfg.physics.online_mode}",
                    f"mu={sel['mu_best']:.3f} sig_epi={sel['sig_epi_best']:.3f} sig_obs={sel['sig_obs_best']:.3f} p_ok={sel['p_ok_best']:.2f}",
                ],
                points_world_xy=[(pL_xy, (0, 255, 0), "L"), (pR_xy, (0, 128, 255), "R")],
            )

            plan = self.cloth_prim.plan_trajectory(
                pL_xy, pR_xy, t_capture_s, time.monotonic() if not self.cfg.safety.dry_run else t_capture_s + 0.015,
                speed, is_long=is_long, start_state14=self.adapter.get_state14(),
            )
            if not plan["ok"]:
                rec = {"route": "CLOTH", "action": "skip_ik_infeasible", "plan_ok": False, "ik_fails": plan["ik_fails"]}
                self.event_log.append(rec)
                return rec

            exec_info = self._execute_trajectory(plan["traj14"], grasp_check_step=plan["grasp_check_step"])

            # Snap post-fling RGB IMMEDIATELY after high retract (before extra 0.8s return-home transit!)
            post_rgb, _ = self.adapter.get_overhead_rgb()
            self._return_home("cloth")

            upd_info = None
            rew_info = None
            snap_post = None
            if self.cfg.physics.online_adapt_enabled and not exec_info["aborted"]:
                wL, wR = exec_info["grasp_widths"]
                rew_info = evaluate_real_cloth_reward(
                    post_rgb, wL, wR, is_long, self.cfg, self.perception, exec_info["min_clr_mm"]
                )
                snap_post = self._save_annotated_snap(
                    "cloth_post",
                    post_rgb,
                    [
                        f"POST CLOTH reward={rew_info['reward']:.3f} cov={rew_info['visual_cov']:.3f} grasp_ok={rew_info['strict_dual_grasp']}",
                        f"valid_for_rl={rew_info['valid_for_rl']} reject={rew_info['reject_reason']}",
                    ],
                )
                if rew_info["valid_for_rl"]:
                    upd_info = self._call_rl({
                        "cmd": "record_cloth_outcome",
                        "phi": sel["phi_best"],
                        "q0": sel["q0_best"],
                        "reward": rew_info["reward"],
                        "sigma_obs": sel["sig_obs_best"],
                        "auto_discount_gamma": self.cfg.physics.real_prior_discount_cloth,
                        "meta": {"mode": self.cfg.physics.online_mode, "is_long": is_long},
                    })
                else:
                    upd_info = {"skipped": True, "reason": rew_info["reject_reason"], "reward": rew_info["reward"]}

            rec = {
                "route": "CLOTH",
                "is_long": is_long,
                "pL_xy": pL_xy.tolist(),
                "pR_xy": pR_xy.tolist(),
                "mu": sel["mu_best"],
                "sig_epi": sel["sig_epi_best"],
                "sig_obs": sel["sig_obs_best"],
                "plan_ok": plan["ok"],
                "min_clr_mm": min(plan["min_clearance_mm"], exec_info["min_clr_mm"]),
                "peak_vel_rad_s": max(plan["peak_joint_vel_rad_s"], exec_info["peak_vel"]),
                "reward_info": rew_info,
                "online_update": upd_info,
                "snap_pre": snap_pre,
                "snap_post": snap_post,
            }
            self.event_log.append(rec)
            return rec

        kind = "soft" if route == "SOFT_PARCEL" else "hard"
        q_stage = "Q2_soft_parcel_stage1" if kind == "soft" else "Q2_thin_box_stage1"
        ans_raw = self.query_router(rgb, [q_stage]).get(q_stage)
        if ans_raw is None and kind == "hard":
            ans_raw = self.query_router(rgb, ["Q2_parcel_stage1"]).get("Q2_parcel_stage1")
        ans_stage = ans_raw or "FACE_DOWN_FLIP"
        if "ALREADY_UP" in str(ans_stage).upper():
            rec = {"route": route, "kind": kind, "action": "zero_contact_pass_through", "t": t_capture_s}
            self.event_log.append(rec)
            return rec

        self.perception.reset_parcel_track()
        det = self.perception.update_parcel_track(t_capture_s, rgb, kind=kind, belt_speed=speed)
        if not det.valid:
            return {"route": route, "ok": False, "reason": "parcel_not_detected"}
        if det.cx > -0.20:
            rec = {"route": route, "kind": kind, "action": "skip_late_entry", "cx": float(det.cx), "t": t_capture_s}
            self.event_log.append(rec)
            return rec

        phi4 = self.perception.build_parcel_phi4(det, kind=kind)
        sel = self._call_rl({
            "cmd": "select_parcel_arm",
            "kind": kind,
            "phi4": phi4,
            "mode": self.cfg.physics.online_mode,
            "lcb_beta": self.cfg.physics.parcel_lcb_beta_epi,
        })
        snap_pre = self._save_annotated_snap(
            f"parcel_{kind}_pre",
            rgb,
            [
                f"PARCEL ({kind.upper()}) arm={sel['arm_name']} mode={self.cfg.physics.online_mode}",
                f"cx={det.cx:.3f} cy={det.cy:.3f} yaw={det.yaw_deg:.1f} mu={sel['mu']:.2f} sig_epi={sel['sig_epi']:.2f}",
            ],
            points_world_xy=[(np.array([det.cx, det.cy]), (255, 255, 0), sel["arm_name"])],
        )

        plan = self.parcel_prim.plan_trajectory(
            det, kind, sel["params"], speed, start_state14=self.adapter.get_state14()
        )
        if not plan["ok"]:
            rec = {"route": route, "kind": kind, "action": "skip_ik_infeasible", "plan_ok": False, "ik_fails": plan["ik_fails"]}
            self.event_log.append(rec)
            return rec

        exec_info = self._execute_trajectory(plan["traj14"])
        post_rgb, _ = self.adapter.get_overhead_rgb()
        self._return_home("parcel")

        upd_info = None
        rew_info = None
        snap_post = None
        if self.cfg.physics.online_adapt_enabled and not exec_info["aborted"]:
            q_qr = "Q3_soft_parcel_qr_up" if kind == "soft" else "Q3_parcel_qr_up"
            qr_ans = str(self.query_router(post_rgb, [q_qr]).get(q_qr, "NO")).upper()
            rew_info = evaluate_real_parcel_reward(
                post_rgb, kind, jev_qr_up=("YES" in qr_ans),
                peak_joint_vel_rad_s=exec_info["peak_vel"],
                min_fk_clearance_mm=exec_info["min_clr_mm"],
                cfg=self.cfg, perception=self.perception,
            )
            snap_post = self._save_annotated_snap(
                f"parcel_{kind}_post",
                post_rgb,
                [
                    f"POST PARCEL ({kind}) qr_up={rew_info['jev_qr_up']} reward={rew_info['reward']:.2f}",
                    f"valid_for_rl={rew_info['valid_for_rl']} reject={rew_info['reject_reason']}",
                ],
            )
            if rew_info["valid_for_rl"]:
                upd_info = self._call_rl({
                    "cmd": "record_parcel_outcome",
                    "kind": kind,
                    "arm_idx": sel["arm_idx"],
                    "phi4": phi4,
                    "reward": rew_info["reward"],
                    "auto_discount_gamma": self.cfg.physics.real_prior_discount_parcel,
                    "meta": {"mode": self.cfg.physics.online_mode, "arm_name": sel["arm_name"]},
                })
            else:
                upd_info = {"skipped": True, "reason": rew_info["reject_reason"], "reward": rew_info["reward"]}

        rec = {
            "route": route,
            "kind": kind,
            "arm_idx": sel["arm_idx"],
            "arm_name": sel["arm_name"],
            "mu": sel["mu"],
            "sig_epi": sel["sig_epi"],
            "plan_ok": plan["ok"],
            "min_clr_mm": min(plan["min_clearance_mm"], exec_info["min_clr_mm"]),
            "peak_vel_rad_s": max(plan["peak_joint_vel_rad_s"], exec_info["peak_vel"]),
            "reward_info": rew_info,
            "online_update": upd_info,
            "snap_pre": snap_pre,
            "snap_post": snap_post,
        }
        self.event_log.append(rec)
        return rec

    def run_loop(
        self,
        max_events: int = 0,
        max_frames: int = 0,
        realtime_sleep: bool | None = None,
    ) -> list[dict[str, Any]]:
        """30 Hz continuous-buffer main loop with entry-zone trigger gate & cooldown debounce."""
        hz = float(self.cfg.safety.control_hz)
        period = 1.0 / max(hz, 1.0)
        is_replay = isinstance(self.adapter, ShadowReplayAdapter)
        do_sleep = (not is_replay) if realtime_sleep is None else bool(realtime_sleep)

        x_win = (float(self.cfg.belt.entry_x_min_m), float(self.cfg.belt.entry_x_max_m))
        cooldown_s = float(self.cfg.belt.trigger_cooldown_s)
        min_par = int(self.cfg.belt.min_parallax_frames)

        last_trigger_ts = -1e9
        armed = True
        empty_streak = 0
        events_done = 0
        frames_read = 0

        while not self.adapter.is_estopped():
            t_loop0 = time.monotonic()
            if is_replay:
                if self.adapter.idx >= len(self.adapter.frames):
                    break
                ts = self.adapter.idx / hz
                rgb = self.adapter.frames[self.adapter.idx]
                self.adapter.idx += 1
            else:
                rgb, ts = self.adapter.get_overhead_rgb()

            frames_read += 1
            self.perception.push_frame(ts, rgb)

            entry = self.perception.detect_entry_foreground(rgb, x_window=x_win, min_pixels=2500)
            if not entry["present"]:
                empty_streak += 1
                if empty_streak >= 3:
                    armed = True
            else:
                empty_streak = 0
                can_fire = (
                    armed
                    and len(self.perception._frame_history) >= min_par
                    and (ts - last_trigger_ts) >= cooldown_s
                )
                if can_fire:
                    rec = self.handle_incoming_item(rgb, ts)
                    last_trigger_ts = ts
                    armed = False
                    if rec.get("route") != "EMPTY":
                        events_done += 1
                        print(f"[EVENT #{events_done}] t={ts:.2f}s {rec}", flush=True)
                        if max_events > 0 and events_done >= max_events:
                            break

            if max_frames > 0 and frames_read >= max_frames:
                break
            if do_sleep:
                sleep_s = period - (time.monotonic() - t_loop0)
                if sleep_s > 0:
                    time.sleep(sleep_s)

        return self.event_log


def main() -> None:
    import argparse
    from real_robot_adapter import UR3RealSenseAdapter

    ap = argparse.ArgumentParser(description="Real-Robot 30 Hz Mixed-Belt Online RL Controller")
    ap.add_argument("--calib", type=str, default=str(DEFAULT_CALIB_PATH))
    ap.add_argument("--jev-socket", type=str, default="/tmp/ur3_real_jev.sock")
    ap.add_argument("--rl-socket", type=str, default="/tmp/ur3_real_online_rl.sock")
    ap.add_argument("--shadow-video", type=str, default=None, help="Replay recorded MP4 in safe dry-run mode")
    ap.add_argument("--left-ip", type=str, default="192.168.1.101")
    ap.add_argument("--right-ip", type=str, default="192.168.1.102")
    ap.add_argument("--live", action="store_true", help="Explicitly unlock real robot servoJ motion")
    ap.add_argument("--adapt", action="store_true", help="Enable live pure-RGB online RL adaptation (explore_ucb)")
    ap.add_argument("--deploy-lcb", action="store_true", help="Force locked conservative deploy_lcb mode")
    ap.add_argument(
        "--demo-route",
        choices=sorted(DEMO_ROUTE_PRESETS.keys()),
        default=None,
        help="Optional single-task override (run cloth/parcel RL immediately without Visual Jev)",
    )
    ap.add_argument("--max-events", type=int, default=0)
    args = ap.parse_args()

    cfg = WorkstationConfig.load(args.calib)
    if args.adapt:
        cfg.physics.online_adapt_enabled = True
        cfg.physics.online_mode = "explore_ucb"
    if args.deploy_lcb:
        cfg.physics.online_adapt_enabled = False
        cfg.physics.online_mode = "deploy_lcb"

    if args.shadow_video:
        cfg.safety.dry_run = True
        adapter: RealRobotAdapter = ShadowReplayAdapter.from_video(cfg, Path(args.shadow_video))
    else:
        if args.live and cfg.safety.dry_run:
            print(
                "[SAFE DRY-RUN INTERLOCK] workstation_calib.json has safety.dry_run=true -> "
                "live camera + Visual Jev + RL active, UR3 motors LOCKED! "
                "Set safety.dry_run=false in workstation_calib.json when ready to energize robots.",
                flush=True,
            )
        effective_dry_run = (not args.live) or bool(cfg.safety.dry_run)
        cfg.safety.dry_run = effective_dry_run
        adapter = UR3RealSenseAdapter(cfg, left_ip=args.left_ip, right_ip=args.right_ip, dry_run=effective_dry_run)

    router_fn = None
    jev_sock: str | None = args.jev_socket
    if args.demo_route is not None:
        preset = DEMO_ROUTE_PRESETS[args.demo_route]
        router_fn = lambda _rgb, qs, p=preset: {q: p.get(q, "EMPTY") for q in qs}
        jev_sock = None

    ctrl = RealMixedBeltController(
        cfg,
        adapter,
        rl_socket=args.rl_socket,
        jev_socket=jev_sock,
        router_fn=router_fn,
    )
    if cfg.physics.online_adapt_enabled:
        prep = ctrl._call_rl({
            "cmd": "prepare_real_adaptation",
            "gamma_cloth": cfg.physics.real_prior_discount_cloth,
            "gamma_parcel": cfg.physics.real_prior_discount_parcel,
        })
        print(f"[REAL_RL] Prepared sim-to-real prior discount: {prep}", flush=True)

    print(
        f"[REAL_CTRL] Started (dry_run={cfg.safety.dry_run}, mode={cfg.physics.online_mode}, "
        f"adapt={cfg.physics.online_adapt_enabled}, demo_route={args.demo_route})",
        flush=True,
    )
    try:
        ctrl.run_loop(max_events=args.max_events)
    finally:
        if hasattr(adapter, "close"):
            adapter.close()


if __name__ == "__main__":
    main()
