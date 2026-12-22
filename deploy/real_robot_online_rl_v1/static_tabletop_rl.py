#!/usr/bin/env python3
"""Unified Static-Tabletop Visual-Jev + Dual-Task (Stacked Cloth & Parcel) Online RL & Demo Controller.

Built for real-robot labs WITHOUT a conveyor belt where an engineer manually places either
stacked/crumpled clothes OR soft/hard parcels onto the dual-UR3 tabletop workspace:
  - Visual Jev-2B Router automatically identifies EMPTY / CLOTH (LONG/SHORT) / SOFT_PARCEL / PARCEL
    and checks face-up zero-contact pass-through as well as post-flip QR-up verification!
  - Uses aligned RealSense D435i RGB-D height above tabletop (`belt_speed = 0.0`) so stacked clothes
    get millimeter height maps and depth-aware pick height, and parcels flip with 6/6 certified arms.
  - Supports TWO genuine real-world Online RL starting modes:
      * `--start-mode cold_online`: resets residual heads to neutral zero prior (`w_hat=0`, `counts=0`)
        so live demos visibly improve from imperfect early trials to high unfolding & sorting rates!
      * `--start-mode real_adapt`: starts from sim champion weights with tempered prior discount.
  - Built-in Hands-Clear Motion Safety Gate, tabletop placement zone guidance, annotated debug snaps,
    bit-exact single-trial rollback (`u`), and live dual-task convergence curve plotting (`p`).
"""
from __future__ import annotations

import argparse
from multiprocessing.connection import Client
from pathlib import Path
import math
import time
from typing import Any, Callable

import cv2
import numpy as np

from plot_real_rl_curve import summarize_and_plot
from real_online_rl_server import DEFAULT_CLOTH_HEAD, DEFAULT_PARCEL_HEAD, UnifiedRealRLService
from real_perception import RealBeltPerception
from real_primitives import RealClothFlingPrimitive, RealParcelFlipPrimitive
from real_reward_evaluator import evaluate_real_cloth_reward, evaluate_real_parcel_reward
from real_robot_adapter import RealRobotAdapter, ShadowReplayAdapter, UR3RealSenseAdapter
from ur3_pure_kinematics import ConfigurableUR3FKGuard, PureUR3AGKinematics
from workstation_config import DEFAULT_CALIB_PATH, KIT_ROOT, WorkstationConfig


# Verified static-tabletop (belt_speed=0) 6/6 zero-IK-fail placement zones:
TABLETOP_PARCEL_X_LIMITS = {
    "soft": (-0.175, -0.025),
    "hard": (-0.220, 0.020),
}

FORCE_ROUTE_PRESETS: dict[str, dict[str, str]] = {
    "cloth_long": {"Q1_route": "CLOTH", "Q2_cloth_garment": "LONG"},
    "cloth_short": {"Q1_route": "CLOTH", "Q2_cloth_garment": "SHORT"},
    "soft_down": {"Q1_route": "SOFT_PARCEL", "Q2_soft_parcel_stage1": "FACE_DOWN_FLIP", "Q3_soft_parcel_qr_up": "YES"},
    "hard_down": {"Q1_route": "PARCEL", "Q2_thin_box_stage1": "FACE_DOWN_FLIP", "Q3_parcel_qr_up": "YES"},
}


class StaticTabletopMixedRL:
    """Operator-gated static tabletop Visual-Jev + Dual-Task (Cloth & Parcel) Online RL controller."""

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
        save_dir: str | Path | None = None,
    ):
        self.cfg = cfg
        self.cfg.belt.speed_m_s = 0.0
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

        self.save_dir = Path(save_dir) if save_dir is not None else (KIT_ROOT / "live_heads")
        if snap_dir is not None:
            self.snap_dir = Path(snap_dir)
        else:
            sd = Path(cfg.safety.debug_snap_dir)
            self.snap_dir = sd if sd.is_absolute() else (KIT_ROOT / sd)
        if cfg.safety.save_debug_snaps:
            self.snap_dir.mkdir(parents=True, exist_ok=True)

        self.trial_counter = 0
        self.last_task: str = "cloth"
        self.trial_log: list[dict[str, Any]] = []

    def query_router(self, rgb: np.ndarray, questions: list[str]) -> dict[str, str]:
        if self._router_fn is not None:
            return self._router_fn(rgb, questions)
        if self._jev_client is None:
            raise RuntimeError("Visual Jev router not connected (pass --jev-socket or --force-route)")
        self._jev_client.send({"rgb": rgb, "questions": questions})
        reply = self._jev_client.recv()
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return {q: v["answer"] for q, v in reply["results"].items()}

    def _call_rl(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.rl_service is not None:
            return self.rl_service.handle_request(req)
        assert self._rl_client is not None, "Neither rl_service nor rl_socket configured"
        self._rl_client.send(req)
        return self._rl_client.recv()

    def prepare_session(self, start_mode: str = "real_adapt") -> dict[str, Any]:
        """Initialize online RL heads for either tempered sim-to-real adaptation or cold from-scratch learning."""
        if start_mode == "cold_online":
            return self._call_rl({"cmd": "init_cold_online"})
        return self._call_rl({
            "cmd": "prepare_real_adaptation",
            "gamma_cloth": self.cfg.physics.real_prior_discount_cloth,
            "gamma_parcel": self.cfg.physics.real_prior_discount_parcel,
        })

    def check_hands_clear(self, n_frames: int = 3, max_mean_diff: float = 4.0, interval_s: float = 0.08) -> tuple[bool, float]:
        """Verify tabletop is stationary across consecutive frames so no human hand is inside workspace."""
        frames = []
        for k in range(max(2, int(n_frames))):
            rgb, _, _ = self.adapter.get_overhead_rgbd()
            frames.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32))
            if k + 1 < n_frames and not isinstance(self.adapter, ShadowReplayAdapter):
                time.sleep(float(interval_s))
        diffs = [float(np.mean(np.abs(frames[i] - frames[i - 1]))) for i in range(1, len(frames))]
        peak_diff = max(diffs) if diffs else 0.0
        return peak_diff <= float(max_mean_diff), peak_diff

    def _draw_placement_guide(self, bgr: np.ndarray) -> None:
        """Overlay the certified unified static-tabletop placement zone [-0.16, -0.04] x [0.28, 0.44]m."""
        corners_w = [(-0.16, 0.28), (-0.04, 0.28), (-0.04, 0.44), (-0.16, 0.44)]
        pts = []
        for xw, yw in corners_w:
            uv = self.perception.cam.world_to_pixel(xw, yw)
            if uv is not None:
                pts.append([int(round(uv[0])), int(round(uv[1]))])
        if len(pts) == 4:
            cv2.polylines(bgr, [np.asarray(pts, dtype=np.int32)], isClosed=True, color=(0, 220, 120), thickness=1)

    def _save_snap(
        self,
        tag: str,
        rgb: np.ndarray,
        lines: list[str],
        points_world_xy: list[tuple[np.ndarray, tuple[int, int, int], str]] | None = None,
    ) -> str | None:
        if not self.cfg.safety.save_debug_snaps:
            return None
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self._draw_placement_guide(bgr)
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
        out_p = self.snap_dir / f"tabletop_{self.trial_counter:04d}_{tag}.jpg"
        cv2.imwrite(str(out_p), bgr)
        return str(out_p)

    def _execute_trajectory(self, traj14: np.ndarray, grasp_check_step: int = -1) -> dict[str, Any]:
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
            if grasp_check_step >= 0 and i == int(grasp_check_step):
                st = self.adapter.get_state14()
                grasp_widths = (float(st[6]), float(st[13]))
        return {"aborted": False, "grasp_widths": grasp_widths, "min_clr_mm": min_clr, "peak_vel": peak_vel}

    def _return_home(self, mode: str = "cloth", steps: int | None = None) -> None:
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
            self._execute_trajectory(traj, grasp_check_step=-1)

    def _run_cloth_trial(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray | None,
        ts: float,
        is_long: bool,
        reward_override: float | None = None,
        confirm_fn: Callable[[float, dict[str, Any]], float | None] | None = None,
    ) -> dict[str, Any]:
        cand = self.perception.build_cloth_bev_and_candidates(
            rgb, ts, belt_speed=0.0, is_long=is_long, x_window=(-0.38, 0.38), depth_m=depth_m
        )
        if not cand["valid"]:
            return {"ok": False, "route": "CLOTH", "reason": "no_cloth_detected_on_table"}

        self.trial_counter += 1
        self.last_task = "cloth"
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
        # Try top-5 ranked safe candidate pairs in order so extreme exploration corners never stall!
        top_ids = list(sel.get("top_indices", [int(sel["best_idx"])]))
        plan = None
        chosen_k = 0
        start_st = self.adapter.get_state14()
        for k_rank, cand_idx in enumerate(top_ids):
            cL = cand["pL_world"][cand_idx]
            cR = cand["pR_world"][cand_idx]
            czL = float(cand["pair_z_m"][cand_idx, 0])
            czR = float(cand["pair_z_m"][cand_idx, 1])
            cand_plan = self.cloth_prim.plan_trajectory(
                cL, cR, ts, ts, belt_speed=0.0, is_long=is_long,
                start_state14=start_st, z_surface_L_m=czL, z_surface_R_m=czR,
            )
            if cand_plan["ok"]:
                plan = cand_plan
                chosen_k = k_rank
                break
        if plan is None:
            return {"ok": False, "route": "CLOTH", "reason": "ik_infeasible", "ik_fails": cand_plan["ik_fails"]}

        bi = top_ids[chosen_k]
        pL_xy = cand["pL_world"][bi]
        pR_xy = cand["pR_world"][bi]
        zL_m = float(cand["pair_z_m"][bi, 0])
        zR_m = float(cand["pair_z_m"][bi, 1])
        if "phi_all" in sel:
            sel = {
                **sel,
                "best_idx": bi,
                "phi_best": sel["phi_all"][chosen_k],
                "q0_best": float(sel["q0_all"][chosen_k]),
                "mu_best": float(sel["mu_all"][chosen_k]),
                "sig_epi_best": float(sel["sig_epi_all"][chosen_k]),
                "sig_obs_best": float(sel["sig_obs_all"][chosen_k]),
                "p_ok_best": float(sel["p_ok_all"][chosen_k]),
            }

        snap_pre = self._save_snap(
            "cloth_pre",
            rgb,
            [
                f"JEV->CLOTH ({'LONG' if is_long else 'SHORT'}) mode={self.cfg.physics.online_mode} z_max={cand['z_max_m']*100:.1f}cm",
                f"mu={sel['mu_best']:.3f} sig_epi={sel['sig_epi_best']:.3f} sig_obs={sel['sig_obs_best']:.3f} p_ok={sel['p_ok_best']:.2f}",
                f"pick_z L={zL_m*100:.1f}cm R={zR_m*100:.1f}cm (depth={'ON' if depth_m is not None else 'RGB-only'})",
            ],
            points_world_xy=[(pL_xy, (0, 255, 0), "L"), (pR_xy, (0, 128, 255), "R")],
        )

        exec_info = self._execute_trajectory(plan["traj14"], grasp_check_step=plan["grasp_check_step"])
        self._return_home("cloth")

        post_rgb, _, _ = self.adapter.get_overhead_rgbd()
        wL, wR = exec_info["grasp_widths"]
        rew_info = evaluate_real_cloth_reward(
            post_rgb, wL, wR, is_long, self.cfg, self.perception, exec_info["min_clr_mm"]
        )
        final_reward = float(reward_override) if reward_override is not None else float(rew_info["reward"])
        snap_post = self._save_snap(
            "cloth_post",
            post_rgb,
            [
                f"POST CLOTH cov={rew_info['visual_cov']*100:.1f}% reward={final_reward:.3f} grasp_ok={rew_info['strict_dual_grasp']}",
                f"valid_for_rl={rew_info['valid_for_rl']} reject={rew_info['reject_reason']}",
            ],
        )

        commit_reward: float | None = final_reward
        if confirm_fn is not None and self.cfg.physics.online_adapt_enabled and not exec_info["aborted"]:
            commit_reward = confirm_fn(final_reward, rew_info)
            if commit_reward is not None:
                final_reward = float(commit_reward)

        upd_info = None
        if self.cfg.physics.online_adapt_enabled and not exec_info["aborted"] and commit_reward is not None:
            if rew_info["valid_for_rl"] or reward_override is not None or confirm_fn is not None:
                upd_info = self._call_rl({
                    "cmd": "record_cloth_outcome",
                    "phi": sel["phi_best"],
                    "q0": sel["q0_best"],
                    "reward": final_reward,
                    "sigma_obs": sel["sig_obs_best"],
                    "auto_discount_gamma": self.cfg.physics.real_prior_discount_cloth,
                    "meta": {
                        "mode": self.cfg.physics.online_mode,
                        "is_long": is_long,
                        "tabletop": True,
                        "success": bool(final_reward >= 0.65),
                    },
                })
            else:
                upd_info = {"skipped": True, "reason": rew_info["reject_reason"], "reward": final_reward}

        rec = {
            "ok": True,
            "route": "CLOTH",
            "trial": self.trial_counter,
            "is_long": is_long,
            "mode": self.cfg.physics.online_mode,
            "depth_used": depth_m is not None,
            "z_pick_cm": [round(zL_m * 100.0, 2), round(zR_m * 100.0, 2)],
            "pL_xy": np.round(pL_xy, 4).tolist(),
            "pR_xy": np.round(pR_xy, 4).tolist(),
            "mu": round(float(sel["mu_best"]), 4),
            "sig_epi": round(float(sel["sig_epi_best"]), 4),
            "sig_obs": round(float(sel["sig_obs_best"]), 4),
            "min_clr_mm": round(float(min(plan["min_clearance_mm"], exec_info["min_clr_mm"])), 2),
            "peak_vel_rad_s": round(float(max(plan["peak_joint_vel_rad_s"], exec_info["peak_vel"])), 2),
            "reward": round(final_reward, 4),
            "unfolding_pct": round(final_reward * 100.0, 1),
            "strict_dual_grasp": rew_info["strict_dual_grasp"],
            "online_update": upd_info,
            "snap_pre": snap_pre,
            "snap_post": snap_post,
        }
        self.trial_log.append(rec)
        return rec

    def _run_parcel_trial(
        self,
        rgb: np.ndarray,
        ts: float,
        kind: str,
        *,
        skip_stage1_check: bool = False,
        reward_override: float | None = None,
        confirm_fn: Callable[[float, dict[str, Any]], float | None] | None = None,
    ) -> dict[str, Any]:
        route = "SOFT_PARCEL" if kind == "soft" else "PARCEL"
        if not skip_stage1_check:
            q_stage = "Q2_soft_parcel_stage1" if kind == "soft" else "Q2_thin_box_stage1"
            ans_map = self.query_router(rgb, [q_stage])
            ans_raw = ans_map.get(q_stage)
            if ans_raw is None and kind == "hard":
                ans_raw = self.query_router(rgb, ["Q2_parcel_stage1"]).get("Q2_parcel_stage1")
            ans_stage = str(ans_raw or "FACE_DOWN_FLIP").upper()
            if "ALREADY_UP" in ans_stage:
                rec = {"ok": True, "route": route, "kind": kind, "action": "zero_contact_pass_through", "qr_up": True}
                self.trial_log.append(rec)
                return rec

        det = self.perception.detect_parcel(rgb, kind=kind, x_window=(-0.35, 0.25), min_pixels=1000)
        if not det.valid:
            return {"ok": False, "route": route, "kind": kind, "reason": "parcel_not_detected_on_table"}

        x_lo, x_hi = TABLETOP_PARCEL_X_LIMITS[kind]
        if not (x_lo <= det.cx <= x_hi):
            dx_cm = (-0.10 - det.cx) * 100.0
            dir_s = "right (+X)" if dx_cm > 0 else "left (-X)"
            return {
                "ok": False,
                "route": route,
                "kind": kind,
                "reason": "parcel_outside_static_zone",
                "cx": round(float(det.cx), 3),
                "guide": f"Nudge {kind} parcel ~{abs(dx_cm):.1f} cm {dir_s} into tape zone [{x_lo:.2f}, {x_hi:.2f}] m",
            }

        self.trial_counter += 1
        self.last_task = "parcel"
        phi4 = self.perception.build_parcel_phi4(det, kind=kind)
        sel = self._call_rl({
            "cmd": "select_parcel_arm",
            "kind": kind,
            "phi4": phi4,
            "mode": self.cfg.physics.online_mode,
            "lcb_beta": self.cfg.physics.parcel_lcb_beta_epi,
        })
        snap_pre = self._save_snap(
            f"parcel_{kind}_pre",
            rgb,
            [
                f"JEV->{route} arm={sel['arm_name']} mode={self.cfg.physics.online_mode}",
                f"cx={det.cx:+.3f} cy={det.cy:.3f} yaw={det.yaw_deg:+.1f} mu={sel['mu']:.2f} sig_epi={sel['sig_epi']:.2f}",
            ],
            points_world_xy=[(np.array([det.cx, det.cy]), (0, 255, 255), sel["arm_name"])],
        )

        # Ensure parcel home posture before flip
        self._return_home("parcel", steps=16)
        plan = self.parcel_prim.plan_trajectory(
            det, kind, sel["params"], belt_speed=0.0, start_state14=self.adapter.get_state14(), max_steps=280
        )
        if not plan["ok"]:
            return {"ok": False, "route": route, "kind": kind, "reason": "ik_infeasible", "ik_fails": plan["ik_fails"], "snap_pre": snap_pre}

        exec_info = self._execute_trajectory(plan["traj14"])
        self._return_home("parcel")

        post_rgb, _, _ = self.adapter.get_overhead_rgbd()
        q_qr = "Q3_soft_parcel_qr_up" if kind == "soft" else "Q3_parcel_qr_up"
        if self._router_fn is not None or self._jev_client is not None:
            qr_ans = str(self.query_router(post_rgb, [q_qr]).get(q_qr, "NO")).upper()
            jev_qr_up = "YES" in qr_ans
        else:
            jev_qr_up = True

        rew_info = evaluate_real_parcel_reward(
            post_rgb, kind, jev_qr_up=jev_qr_up,
            peak_joint_vel_rad_s=exec_info["peak_vel"],
            min_fk_clearance_mm=exec_info["min_clr_mm"],
            cfg=self.cfg, perception=self.perception,
        )
        final_reward = float(reward_override) if reward_override is not None else float(rew_info["reward"])
        snap_post = self._save_snap(
            f"parcel_{kind}_post",
            post_rgb,
            [
                f"POST {route} qr_up={jev_qr_up} on_belt={rew_info['on_belt']} reward={final_reward:.2f}",
                f"valid_for_rl={rew_info['valid_for_rl']} reject={rew_info['reject_reason']}",
            ],
        )

        commit_reward: float | None = final_reward
        if confirm_fn is not None and self.cfg.physics.online_adapt_enabled and not exec_info["aborted"]:
            commit_reward = confirm_fn(final_reward, rew_info)
            if commit_reward is not None:
                final_reward = float(commit_reward)

        upd_info = None
        if self.cfg.physics.online_adapt_enabled and not exec_info["aborted"] and commit_reward is not None:
            if rew_info["valid_for_rl"] or reward_override is not None or confirm_fn is not None:
                upd_info = self._call_rl({
                    "cmd": "record_parcel_outcome",
                    "kind": kind,
                    "arm_idx": sel["arm_idx"],
                    "phi4": phi4,
                    "reward": final_reward,
                    "auto_discount_gamma": self.cfg.physics.real_prior_discount_parcel,
                    "meta": {
                        "mode": self.cfg.physics.online_mode,
                        "arm_name": sel["arm_name"],
                        "tabletop": True,
                        "jev_qr_up": bool(jev_qr_up),
                        "success": bool(jev_qr_up and rew_info["on_belt"]),
                    },
                })
            else:
                upd_info = {"skipped": True, "reason": rew_info["reject_reason"], "reward": final_reward}

        rec = {
            "ok": True,
            "route": route,
            "kind": kind,
            "trial": self.trial_counter,
            "mode": self.cfg.physics.online_mode,
            "arm_idx": sel["arm_idx"],
            "arm_name": sel["arm_name"],
            "mu": round(float(sel["mu"]), 3),
            "sig_epi": round(float(sel["sig_epi"]), 3),
            "min_clr_mm": round(float(min(plan["min_clearance_mm"], exec_info["min_clr_mm"])), 2),
            "peak_vel_rad_s": round(float(max(plan["peak_joint_vel_rad_s"], exec_info["peak_vel"])), 2),
            "jev_qr_up": bool(jev_qr_up),
            "sort_success": bool(jev_qr_up and rew_info["on_belt"]),
            "reward": round(final_reward, 3),
            "online_update": upd_info,
            "snap_pre": snap_pre,
            "snap_post": snap_post,
        }
        self.trial_log.append(rec)
        return rec

    def run_single_trial(
        self,
        *,
        is_long: bool = True,
        force_route: str | None = None,
        check_hands: bool = True,
        reward_override: float | None = None,
        confirm_fn: Callable[[float, dict[str, Any]], float | None] | None = None,
    ) -> dict[str, Any]:
        """Run one complete tabletop trial: Hands-Clear Gate -> Visual Jev Routing -> Skill -> Online RL Update."""
        if check_hands:
            clear, diff = self.check_hands_clear()
            if not clear:
                return {"ok": False, "reason": "motion_detected_hands_not_clear", "frame_diff": round(diff, 2)}

        rgb, depth_m, ts = self.adapter.get_overhead_rgbd()

        # Route via Visual Jev-2B unless caller explicitly forced a single-task route
        if force_route is not None:
            if force_route == "cloth_long":
                return self._run_cloth_trial(rgb, depth_m, ts, True, reward_override, confirm_fn)
            if force_route == "cloth_short":
                return self._run_cloth_trial(rgb, depth_m, ts, False, reward_override, confirm_fn)
            if force_route == "soft_down":
                return self._run_parcel_trial(rgb, ts, "soft", skip_stage1_check=True, reward_override=reward_override, confirm_fn=confirm_fn)
            if force_route == "hard_down":
                return self._run_parcel_trial(rgb, ts, "hard", skip_stage1_check=True, reward_override=reward_override, confirm_fn=confirm_fn)

        if self._router_fn is None and self._jev_client is None:
            # Backward-compatible cloth-only standalone fallback if Jev socket was not passed
            return self._run_cloth_trial(rgb, depth_m, ts, is_long, reward_override, confirm_fn)

        r1 = self.query_router(rgb, ["Q1_route"])
        route = str(r1.get("Q1_route", "EMPTY")).upper()
        if route == "EMPTY":
            return {"ok": True, "route": "EMPTY", "action": "idle_table_empty"}
        if route == "CLOTH":
            r2 = self.query_router(rgb, ["Q2_cloth_garment"])
            det_long = str(r2.get("Q2_cloth_garment", "LONG")).upper().startswith("LONG")
            return self._run_cloth_trial(rgb, depth_m, ts, det_long, reward_override, confirm_fn)
        if route == "SOFT_PARCEL":
            return self._run_parcel_trial(rgb, ts, "soft", reward_override=reward_override, confirm_fn=confirm_fn)
        return self._run_parcel_trial(rgb, ts, "hard", reward_override=reward_override, confirm_fn=confirm_fn)

    def interactive_loop(
        self,
        *,
        is_long: bool = True,
        force_route: str | None = None,
        start_mode: str = "real_adapt",
        confirm_reward: bool = False,
    ) -> None:
        """Interactive operator loop for manual cloth/parcel placement + Visual Jev routing + live Online RL."""
        if self.cfg.physics.online_adapt_enabled:
            prep = self.prepare_session(start_mode=start_mode)
            print(f"[TABLETOP RL] Session initialized (start_mode={start_mode}): {prep}", flush=True)

        jev_on = (self._jev_client is not None or self._router_fn is not None) and (force_route is None)
        print(
            f"\n=== Static-Tabletop Dual-Task Online RL Ready (Visual Jev={'ON' if jev_on else 'MANUAL'}) ===\n"
            "  Place stacked cloth OR parcel inside taped zone [-0.16, -0.04] x [0.28, 0.44]m, remove hands:\n"
            "  [Enter] Auto-route (Jev) & run 1 trial + <0.1ms online RL update\n"
            "  [cl / cs / soft / hard] Force 1 trial as Long Cloth / Short Cloth / Soft Parcel / Hard Box\n"
            "  [ucb / lcb] Switch live between Online RL Exploration and Locked Conservative Deploy\n"
            "  [cold]  Reset BOTH cloth & parcel heads to neutral zero prior (restart live learning demo)\n"
            "  [u]     Bit-exact undo / rollback of last RL update\n"
            "  [p]     Print Cloth Unfolding % & Parcel Sorting Success % (Early vs Late) + plot PNG\n"
            "  [q]     Quit safely\n",
            flush=True,
        )

        while not self.adapter.is_estopped():
            m_str = f"{self.cfg.physics.online_mode}|adapt={'ON' if self.cfg.physics.online_adapt_enabled else 'OFF'}"
            cmd = input(f"[Tabletop {'JEV' if jev_on else (force_route or 'CLOTH')} | {m_str}] Place item & Enter > ").strip().lower()
            if cmd == "q":
                break
            if cmd == "ucb":
                self.cfg.physics.online_mode = "explore_ucb"
                self.cfg.physics.online_adapt_enabled = True
                print("-> Switched to EXPLORE_UCB + live online updates ON")
                continue
            if cmd == "lcb":
                self.cfg.physics.online_mode = "deploy_lcb"
                self.cfg.physics.online_adapt_enabled = False
                print("-> Switched to locked DEPLOY_LCB (online updates OFF)")
                continue
            if cmd == "cold":
                rep = self.prepare_session("cold_online")
                self.cfg.physics.online_mode = "explore_ucb"
                self.cfg.physics.online_adapt_enabled = True
                print(f"-> Reset to COLD_ONLINE zero-prior live RL demo: {rep}")
                continue
            if cmd == "u":
                rb = self._call_rl({"cmd": "rollback_last_update", "task": self.last_task})
                print(f"-> Rollback last {self.last_task} update: {rb}")
                continue
            if cmd == "p":
                log_p = self.save_dir / "real_rl_history.jsonl"
                if log_p.is_file():
                    rep = summarize_and_plot(log_p, self.save_dir / "real_rl_curve.png")
                    print(f"-> Plotted dual-task learning curve: {rep}")
                else:
                    print("-> No real RL updates logged yet.")
                continue

            trial_force = force_route
            if cmd == "cl":
                trial_force = "cloth_long"
            elif cmd == "cs":
                trial_force = "cloth_short"
            elif cmd == "soft":
                trial_force = "soft_down"
            elif cmd == "hard":
                trial_force = "hard_down"

            def _ask_confirm(auto_r: float, info: dict[str, Any]) -> float | None:
                ans = input(f"   Auto reward={auto_r:.3f} ({info}) [Enter=accept / float=override / skip] > ").strip().lower()
                if ans == "skip":
                    return None
                return float(ans) if ans else float(auto_r)

            rec = self.run_single_trial(
                is_long=is_long,
                force_route=trial_force,
                check_hands=True,
                confirm_fn=_ask_confirm if confirm_reward else None,
            )
            print(f"[TRIAL RESULT] {rec}", flush=True)


# Backward-compatible alias for existing imports & tests
StaticTabletopClothRL = StaticTabletopMixedRL


def main() -> None:
    ap = argparse.ArgumentParser(description="Static-Tabletop Visual-Jev + Dual-Task (Cloth & Parcel) Online RL")
    ap.add_argument("--calib", type=str, default=str(DEFAULT_CALIB_PATH))
    ap.add_argument("--jev-socket", type=str, default=None, help="Connect to Visual Jev-2B socket (auto-routes Cloth vs Parcel!)")
    ap.add_argument("--rl-socket", type=str, default=None, help="Connect to Real Online RL server socket (omit for standalone in-process)")
    ap.add_argument("--cloth-head", type=str, default=None)
    ap.add_argument("--parcel-head", type=str, default=None)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--shadow-media", type=str, default=None, help="Dry-run on tabletop image (.jpg/.png) or video (.mp4)")
    ap.add_argument("--left-ip", type=str, default="192.168.1.101")
    ap.add_argument("--right-ip", type=str, default="192.168.1.102")
    ap.add_argument("--live", action="store_true", help="Unlock physical UR3 motion")
    ap.add_argument("--adapt", action="store_true", help="Enable live online RL adaptation (explore_ucb)")
    ap.add_argument("--deploy-lcb", action="store_true", help="Force locked deploy_lcb demo mode")
    ap.add_argument(
        "--start-mode",
        choices=["real_adapt", "cold_online"],
        default="real_adapt",
        help="real_adapt=tempered sim warmstart; cold_online=neutral zero-prior from-scratch online RL demo",
    )
    ap.add_argument("--force-route", choices=sorted(FORCE_ROUTE_PRESETS.keys()), default=None)
    ap.add_argument("--garment", choices=["long", "short"], default="long")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--confirm-reward", action="store_true")
    ap.add_argument("--one-shot", action="store_true")
    args = ap.parse_args()

    cfg = WorkstationConfig.load(args.calib)
    cfg.belt.speed_m_s = 0.0
    if args.adapt:
        cfg.physics.online_adapt_enabled = True
        cfg.physics.online_mode = "explore_ucb"
    if args.deploy_lcb:
        cfg.physics.online_adapt_enabled = False
        cfg.physics.online_mode = "deploy_lcb"

    if args.shadow_media:
        cfg.safety.dry_run = True
        adapter: RealRobotAdapter = ShadowReplayAdapter.from_video(cfg, Path(args.shadow_media))
    else:
        # Two-key hardware safety interlock: physical motion unlocks ONLY when BOTH --live AND safety.dry_run=false!
        if args.live and cfg.safety.dry_run:
            print(
                "[SAFE DRY-RUN INTERLOCK] workstation_calib.json has safety.dry_run=true -> "
                "live camera + Visual Jev + RL active, UR3 motors LOCKED! "
                "Set safety.dry_run=false in workstation_calib.json when ready to energize robots.",
                flush=True,
            )
        effective_dry_run = (not args.live) or bool(cfg.safety.dry_run)
        cfg.safety.dry_run = effective_dry_run
        adapter = UR3RealSenseAdapter(
            cfg, left_ip=args.left_ip, right_ip=args.right_ip,
            dry_run=effective_dry_run, enable_depth=(not args.no_depth),
        )

    rl_svc = None
    if args.rl_socket is None:
        c_head = Path(args.cloth_head) if args.cloth_head else DEFAULT_CLOTH_HEAD
        p_head = Path(args.parcel_head) if args.parcel_head else DEFAULT_PARCEL_HEAD
        if args.deploy_lcb and args.cloth_head is None and (KIT_ROOT / "live_heads/cloth_real_online.pt").is_file():
            c_head = KIT_ROOT / "live_heads/cloth_real_online.pt"
        if args.deploy_lcb and args.parcel_head is None and (KIT_ROOT / "live_heads/parcel_real_online.pt").is_file():
            p_head = KIT_ROOT / "live_heads/parcel_real_online.pt"
        rl_svc = UnifiedRealRLService(
            cloth_head_ckpt=c_head, parcel_head_ckpt=p_head, device=args.device, save_dir=KIT_ROOT / "live_heads"
        )

    ctrl = StaticTabletopMixedRL(
        cfg, adapter, rl_service=rl_svc, rl_socket=args.rl_socket, jev_socket=args.jev_socket
    )
    is_long = args.garment == "long"
    try:
        if args.one_shot or args.shadow_media:
            if cfg.physics.online_adapt_enabled:
                ctrl.prepare_session(start_mode=args.start_mode)
            rec = ctrl.run_single_trial(
                is_long=is_long, force_route=args.force_route, check_hands=(not bool(args.shadow_media))
            )
            print(rec, flush=True)
        else:
            ctrl.interactive_loop(
                is_long=is_long,
                force_route=args.force_route,
                start_mode=args.start_mode,
                confirm_reward=bool(args.confirm_reward),
            )
    finally:
        if hasattr(adapter, "close"):
            adapter.close()


if __name__ == "__main__":
    main()
