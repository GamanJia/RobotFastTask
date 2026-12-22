"""Real-Robot Safe Action Primitives (1g Cloth Fling + Pure-Physics Parcel Flip).

Fixes two critical sim-to-real physics assumptions:
  1. Cloth: uses exact certified UR3 radial wrist-pitch kinematics (`_tool_rot` from V9)
     combined with real 1g (9.81 m/s^2) gravity fling presets (`real_1g_long`, `real_1g_short`)
     featuring ~sqrt(2)x hang-stabilization dwell, wall-clock timestamp belt feedforward,
     and real gripper closing dwell + encoder width confirmation (ZERO sim attach!).
  2. Parcel: wraps certified 6-arm soft-bag bilateral page-turn (`CaseV2ClothesFlickExpert`)
     and hard-box fulcrum-flip (`CaseV2BoxPivotExpert`) trajectories with configurable
     real-friction offsets and USD-free `PureUR3AGKinematics` (ZERO `V3PadHinge` sim proxy!).
  3. Every single waypoint passes through `ConfigurableUR3FKGuard` (vel/acc + 90 Hz FK guard).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

PROJ_ROOT = Path(__file__).resolve().parents[2]
V3_RUNTIME_DIR = PROJ_ROOT / "src/rl/parcel_v3/runtime_src"
if str(V3_RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(V3_RUNTIME_DIR))

from case_v2_topdown_experts import CaseV2BoxPivotExpert, CaseV2ClothesFlickExpert  # noqa: E402
from real_perception import RealParcelDetection  # noqa: E402
from ur3_pure_kinematics import ConfigurableUR3FKGuard, PureUR3AGKinematics  # noqa: E402
from workstation_config import WorkstationConfig  # noqa: E402


def _smoothstep(u: float) -> float:
    u = min(max(float(u), 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


# Real 1g (9.81 m/s^2) gravity-calibrated cloth fling presets (compared to 2g sim neg_350/short_280):
# Longer hang_dwell_ticks (~sqrt(2)x gravity fall time) + radial wrist tilt + belt-matched ironing drag.
REAL_1G_FLING_PRESETS: dict[str, dict[str, float | int]] = {
    "real_1g_long": dict(
        z_pick=0.038,
        z_hover=0.110,
        z_apex=0.335,
        y_apex=0.490,
        y_end=0.250,
        z_lay=0.036,
        tilt_grasp=24.0,
        tilt_apex=60.0,
        tilt_end=24.0,
        approach_ticks=14,
        descend_ticks=10,
        lift_ticks=15,
        hang_dwell_ticks=5,   # Real 1g hang stabilization before belt-matched ironing drag
        drag_ticks=23,
        release_ticks=4,
        up_ticks=4,
        z_pow=0.85,
        y_pow=1.12,
        sep_min=0.26,
        sep_max=0.33,
    ),
    "real_1g_short": dict(
        z_pick=0.038,
        z_hover=0.104,
        z_apex=0.295,
        y_apex=0.492,
        y_end=0.262,
        z_lay=0.036,
        tilt_grasp=22.0,
        tilt_apex=50.0,
        tilt_end=24.0,
        approach_ticks=13,
        descend_ticks=10,
        lift_ticks=13,
        hang_dwell_ticks=4,
        drag_ticks=21,
        release_ticks=4,
        up_ticks=4,
        z_pow=0.85,
        y_pow=1.12,
        sep_min=0.24,
        sep_max=0.31,
    ),
}


class RealClothFlingPrimitive:
    """100% USD-free, real-1g cloth intercept-grasp-fling-laydown trajectory planner."""

    def __init__(self, cfg: WorkstationConfig, kin: PureUR3AGKinematics, guard: ConfigurableUR3FKGuard):
        self.cfg = cfg
        self.kin = kin
        self.guard = guard
        self._down = Rotation.from_rotvec([np.pi, 0.0, 0.0])

    def _tool_rot(self, side: str, pos: np.ndarray, tilt_deg: float) -> np.ndarray:
        """Exact certified V9 radial wrist-pitch orientation toward each UR3 base."""
        tw = self.guard.bases[side][:2, 3] - np.asarray(pos, dtype=np.float64)[:2]
        tw = tw / max(float(np.linalg.norm(tw)), 1e-6)
        axis = np.array([-tw[1], tw[0], 0.0], dtype=np.float64)
        k = min(1.0, float(tilt_deg) / 15.0)
        yaw = (np.arctan2(axis[1], axis[0]) + np.pi / 2.0) % np.pi - np.pi / 2.0
        rot = Rotation.from_rotvec([0.0, 0.0, yaw * k]) * self._down
        if tilt_deg:
            rot = Rotation.from_rotvec(axis * np.radians(float(tilt_deg))) * rot
        return rot.as_matrix()

    def _make_pose(self, side: str, pos: np.ndarray, tilt_deg: float) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self._tool_rot(side, pos, tilt_deg)
        T[:3, 3] = np.asarray(pos, dtype=np.float64)
        return T

    def _solve_arm_pose(self, side: str, T_w: np.ndarray, seed_q6: np.ndarray, width_m: float) -> np.ndarray | None:
        Binv = np.linalg.inv(self.guard.bases[side])
        target = Binv @ T_w
        res = self.kin.inverse(
            target, seed_q6, float(width_m),
            position_tolerance=0.002, orientation_tolerance=0.04, max_evaluations=100,
        )
        if not res.success:
            res, _ = self.kin.inverse_with_restarts(
                target, seed_q6, float(width_m),
                position_tolerance=0.002, orientation_tolerance=0.04,
                max_evaluations=100, restart_count=4, max_joint_step=1.2,
            )
        return res.joints if res.success else None

    def plan_trajectory(
        self,
        pL_xy_at_capture: np.ndarray,
        pR_xy_at_capture: np.ndarray,
        t_capture_s: float,
        t_start_s: float,
        belt_speed: float,
        is_long: bool,
        start_state14: np.ndarray,
        z_surface_L_m: float = 0.0,
        z_surface_R_m: float = 0.0,
    ) -> dict[str, Any]:
        """Generate complete FK-guarded, velocity-clamped 30 Hz joint trajectory for 1g cloth fling."""
        preset_name = self.cfg.physics.cloth_fling_preset_long if is_long else self.cfg.physics.cloth_fling_preset_short
        pm = REAL_1G_FLING_PRESETS[preset_name]
        dt = 1.0 / float(self.cfg.safety.control_hz)
        close_ticks = max(2, int(round(float(self.cfg.physics.cloth_close_dwell_s) / dt)))
        vel_scale = max(1.0, 2.30 / max(float(self.cfg.safety.max_joint_vel_rad_s), 0.8))
        approach_ticks = int(math.ceil(int(pm["approach_ticks"]) * vel_scale))
        descend_ticks = int(math.ceil(int(pm["descend_ticks"]) * vel_scale))
        belt_z = float(self.cfg.belt.top_z_m)

        # Wall-clock feedforward: predict exact garment world-X at grasp closure instant!
        t_to_grasp = max(0.0, float(t_start_s) - float(t_capture_s)) + (
            approach_ticks + descend_ticks
        ) * dt
        dx_ff = float(belt_speed) * t_to_grasp

        # Depth-aware pick height for stacked/piled clothes on static tabletop (falls back to pm["z_pick"] when 0)
        z_pick_L = float(np.clip(max(float(pm["z_pick"]), float(z_surface_L_m) - 0.008), float(pm["z_pick"]), 0.085))
        z_pick_R = float(np.clip(max(float(pm["z_pick"]), float(z_surface_R_m) - 0.008), float(pm["z_pick"]), 0.085))
        pL_g = np.array([float(pL_xy_at_capture[0]) + dx_ff, float(pL_xy_at_capture[1]), belt_z + z_pick_L])
        pR_g = np.array([float(pR_xy_at_capture[0]) + dx_ff, float(pR_xy_at_capture[1]), belt_z + z_pick_R])
        # Clamp grasp points safely inside reachable dual-UR3 belt corridor
        pL_g[0] = float(np.clip(pL_g[0], -0.26, 0.04))
        pR_g[0] = float(np.clip(pR_g[0], -0.04, 0.26))
        pL_g[1] = float(np.clip(pL_g[1], self.guard.y0 + 0.055, self.guard.y1 - 0.085))
        pR_g[1] = float(np.clip(pR_g[1], self.guard.y0 + 0.055, self.guard.y1 - 0.085))

        x_mid = float(np.clip(0.5 * (pL_g[0] + pR_g[0]), -0.04, 0.02))
        sep_target = float(np.clip(np.linalg.norm(pR_g[:2] - pL_g[:2]) * 1.15, float(pm["sep_min"]), float(pm["sep_max"])))
        xL_apex = x_mid - 0.5 * sep_target
        xR_apex = x_mid + 0.5 * sep_target

        open_w = 0.068
        close_w = 0.004  # Real parallel-jaw full pinch on fabric; encoder checks actual thickness

        qL = np.asarray(start_state14[:6], dtype=np.float64).copy()
        qR = np.asarray(start_state14[7:13], dtype=np.float64).copy()
        pL_home = (self.guard.bases["Left"] @ self.kin.forward(qL, open_w))[:3, 3]
        pR_home = (self.guard.bases["Right"] @ self.kin.forward(qR, open_w))[:3, 3]
        prev14 = np.asarray(start_state14, dtype=np.float64).copy()
        self.guard.reset_velocity_state()

        tilt_g = float(pm["tilt_grasp"])
        tilt_a = float(pm["tilt_apex"])
        tilt_e = float(pm["tilt_end"])

        raw_waypoints: list[tuple[np.ndarray, np.ndarray, float, float, str]] = []

        # 1) Smooth approach from start TCP to hover above moving grasp target
        pL_hov = np.array([
            pL_g[0] - descend_ticks * dt * float(belt_speed),
            pL_g[1],
            belt_z + max(float(pm["z_hover"]), z_pick_L + 0.075),
        ])
        pR_hov = np.array([
            pR_g[0] - descend_ticks * dt * float(belt_speed),
            pR_g[1],
            belt_z + max(float(pm["z_hover"]), z_pick_R + 0.075),
        ])
        for k in range(approach_ticks):
            u = _smoothstep((k + 1) / approach_ticks)
            aL = pL_home + u * (pL_hov - pL_home)
            aR = pR_home + u * (pR_hov - pR_home)
            t_cur = 18.0 + u * (tilt_g - 18.0)
            raw_waypoints.append((self._make_pose("Left", aL, t_cur), self._make_pose("Right", aR, t_cur), open_w, open_w, "approach"))

        # 2) Descend while tracking belt velocity
        for k in range(descend_ticks):
            u = _smoothstep((k + 1) / descend_ticks)
            rem = (descend_ticks - 1 - k) * dt * float(belt_speed)
            aL = np.array([pL_g[0] - rem, pL_g[1], pL_hov[2] + u * (pL_g[2] - pL_hov[2])])
            aR = np.array([pR_g[0] - rem, pR_g[1], pR_hov[2] + u * (pR_g[2] - pR_hov[2])])
            raw_waypoints.append((self._make_pose("Left", aL, tilt_g), self._make_pose("Right", aR, tilt_g), open_w, open_w, "descend"))

        # 3) Real gripper close dwell while tracking moving belt (smooth ramp + 2-tick full pinch dwell)!
        ramp_ticks = max(1, close_ticks - 2)
        for k in range(close_ticks):
            adv = (k + 1) * dt * float(belt_speed)
            aL = pL_g + np.array([adv, 0.0, 0.0])
            aR = pR_g + np.array([adv, 0.0, 0.0])
            u_c = min(1.0, (k + 1) / float(ramp_ticks))
            w_c = open_w + u_c * (close_w - open_w)
            raw_waypoints.append((self._make_pose("Left", aL, tilt_g), self._make_pose("Right", aR, tilt_g), w_c, w_c, "grasp_close"))

        pL_lift0 = pL_g + np.array([close_ticks * dt * float(belt_speed), 0.0, 0.0])
        pR_lift0 = pR_g + np.array([close_ticks * dt * float(belt_speed), 0.0, 0.0])
        pL_apex = np.array([xL_apex, float(pm["y_apex"]), belt_z + float(pm["z_apex"])])
        pR_apex = np.array([xR_apex, float(pm["y_apex"]), belt_z + float(pm["z_apex"])])

        # 4) Lift to high apex with certified V9 radial wrist pitch
        for k in range(int(pm["lift_ticks"])):
            u = (k + 1) / int(pm["lift_ticks"])
            us = _smoothstep(u)
            uy = u ** float(pm["y_pow"])
            aL = np.array([
                pL_lift0[0] + us * (pL_apex[0] - pL_lift0[0]),
                pL_lift0[1] + uy * (pL_apex[1] - pL_lift0[1]),
                pL_lift0[2] + us * (pL_apex[2] - pL_lift0[2]),
            ])
            aR = np.array([
                pR_lift0[0] + us * (pR_apex[0] - pR_lift0[0]),
                pR_lift0[1] + uy * (pR_apex[1] - pR_lift0[1]),
                pR_lift0[2] + us * (pR_apex[2] - pR_lift0[2]),
            ])
            tilt = tilt_g + us * (tilt_a - tilt_g)
            raw_waypoints.append((self._make_pose("Left", aL, tilt), self._make_pose("Right", aR, tilt), close_w, close_w, "lift"))

        # 5) Real 1g gravity hang stabilization dwell
        for _ in range(int(pm["hang_dwell_ticks"])):
            raw_waypoints.append((
                self._make_pose("Left", pL_apex, tilt_a),
                self._make_pose("Right", pR_apex, tilt_a),
                close_w, close_w, "hang_1g",
            ))

        # 6) Smooth belt-matched ironing drag & laydown onto belt
        z_lay_w = belt_z + float(pm["z_lay"])
        y_end = float(pm["y_end"])
        for k in range(int(pm["drag_ticks"])):
            tau = (k + 1) * dt
            us = _smoothstep((k + 1) / int(pm["drag_ticks"]))
            uz = us ** float(pm["z_pow"])
            dx_belt = min(float(belt_speed) * tau, 0.095)
            aL = np.array([pL_apex[0] + dx_belt, pL_apex[1] + us * (y_end - pL_apex[1]), pL_apex[2] + uz * (z_lay_w - pL_apex[2])])
            aR = np.array([pR_apex[0] + dx_belt, pR_apex[1] + us * (y_end - pR_apex[1]), pR_apex[2] + uz * (z_lay_w - pR_apex[2])])
            tilt = tilt_a + us * (tilt_e - tilt_a)
            raw_waypoints.append((self._make_pose("Left", aL, tilt), self._make_pose("Right", aR, tilt), close_w, close_w, "drag_lay"))

        # 7) Belt-matched release & vertical retract
        dx_drag_end = min(float(belt_speed) * int(pm["drag_ticks"]) * dt, 0.095)
        pL_end = np.array([pL_apex[0] + dx_drag_end, y_end, z_lay_w])
        pR_end = np.array([pR_apex[0] + dx_drag_end, y_end, z_lay_w])
        for k in range(int(pm["release_ticks"])):
            u = _smoothstep((k + 1) / int(pm["release_ticks"]))
            w_cmd = close_w + u * (0.095 - close_w)
            tau = (k + 1) * dt
            aL = pL_end + np.array([float(belt_speed) * tau, 0.0, 0.0])
            aR = pR_end + np.array([float(belt_speed) * tau, 0.0, 0.0])
            raw_waypoints.append((self._make_pose("Left", aL, tilt_e), self._make_pose("Right", aR, tilt_e), w_cmd, w_cmd, "release"))

        pL_up0 = pL_end + np.array([float(belt_speed) * int(pm["release_ticks"]) * dt, 0.0, 0.0])
        pR_up0 = pR_end + np.array([float(belt_speed) * int(pm["release_ticks"]) * dt, 0.0, 0.0])
        for k in range(int(pm["up_ticks"])):
            u = _smoothstep((k + 1) / int(pm["up_ticks"]))
            aL = pL_up0 + np.array([0.0, 0.0, 0.115 * u])
            aR = pR_up0 + np.array([0.0, 0.0, 0.115 * u])
            raw_waypoints.append((self._make_pose("Left", aL, tilt_e), self._make_pose("Right", aR, tilt_e), 0.095, 0.095, "retract_up"))

        # Solve IK + enforce hard FK clearance & velocity/acceleration limits
        traj14: list[np.ndarray] = []
        phases: list[str] = []
        ik_fails = 0
        min_clr_mm = float("inf")
        peak_vel = 0.0
        grasp_check_step = -1
        arm_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]

        static_table = abs(float(belt_speed)) < 0.015
        for idx_wp, (TL, TR, wL, wR, ph) in enumerate(raw_waypoints):
            qL_sol = self._solve_arm_pose("Left", TL, qL, wL)
            qR_sol = self._solve_arm_pose("Right", TR, qR, wR)
            if qL_sol is None or qR_sol is None:
                ik_fails += 1
                qL_sol = qL if qL_sol is None else qL_sol
                qR_sol = qR if qR_sol is None else qR_sol
            cand14 = np.array([*qL_sol, wL, *qR_sol, wR], dtype=np.float64)
            safe14, info = self.guard.filter_command14(
                cand14, prev14, dt_s=dt, brake_to_stop=(ph == "descend")
            )
            traj14.append(safe14)
            phases.append(ph)
            qL, qR = safe14[:6].copy(), safe14[7:13].copy()
            prev14 = safe14
            min_clr_mm = min(min_clr_mm, info["min_clearance_mm"])
            peak_vel = max(peak_vel, info["peak_joint_vel_rad_s"])

            # On static tabletop, wait for velocity/acc-clamped arms to settle at z_pick BEFORE closing grippers!
            is_end_of_descend = static_table and (ph == "descend") and (
                idx_wp + 1 < len(raw_waypoints) and raw_waypoints[idx_wp + 1][4] == "grasp_close"
            )
            if is_end_of_descend:
                for _ in range(24):
                    dq_err = float(np.max(np.abs(cand14[arm_idx] - prev14[arm_idx])))
                    if dq_err < 0.02 and info["peak_joint_vel_rad_s"] < 0.25:
                        break
                    safe14, info = self.guard.filter_command14(cand14, prev14, dt_s=dt, brake_to_stop=True)
                    traj14.append(safe14)
                    phases.append("descend_settle")
                    qL, qR = safe14[:6].copy(), safe14[7:13].copy()
                    prev14 = safe14
                    min_clr_mm = min(min_clr_mm, info["min_clearance_mm"])
                    peak_vel = max(peak_vel, info["peak_joint_vel_rad_s"])
            if ph == "grasp_close":
                grasp_check_step = len(traj14) - 1

        return {
            "ok": ik_fails == 0,
            "preset": preset_name,
            "traj14": np.asarray(traj14, dtype=np.float64),
            "phases": phases,
            "grasp_check_step": grasp_check_step,
            "ik_fails": ik_fails,
            "min_clearance_mm": float(min_clr_mm),
            "peak_joint_vel_rad_s": float(peak_vel),
        }


class RealParcelFlipPrimitive:
    """Pure-physics 6-arm parcel flip planner (ZERO V3PadHinge sim proxy, USD-free IK + FK guard)."""

    def __init__(self, cfg: WorkstationConfig, kin: PureUR3AGKinematics, guard: ConfigurableUR3FKGuard):
        self.cfg = cfg
        self.kin = kin
        self.guard = guard

    def _solve_endpoint_ik(self, side: str, T_world: np.ndarray, q_seed: np.ndarray, width_m: float) -> np.ndarray | None:
        Binv = np.linalg.inv(self.guard.bases[side])
        res = self.kin.inverse(
            Binv @ np.asarray(T_world, dtype=np.float64),
            np.asarray(q_seed, dtype=np.float64),
            float(width_m),
            position_tolerance=0.002,
            orientation_tolerance=0.03,
            max_evaluations=100,
        )
        if not res.success:
            res, _ = self.kin.inverse_with_restarts(
                Binv @ np.asarray(T_world, dtype=np.float64),
                np.asarray(q_seed, dtype=np.float64),
                float(width_m),
                position_tolerance=0.002,
                orientation_tolerance=0.03,
                max_evaluations=100,
                restart_count=4,
            )
        return res.joints if res.success else None

    def plan_trajectory(
        self,
        det: RealParcelDetection,
        kind: str,
        rl_params: dict[str, float],
        belt_speed: float,
        start_state14: np.ndarray,
        max_steps: int = 280,
    ) -> dict[str, Any]:
        """Generate FK-guarded, velocity-clamped 30 Hz pure-physics trajectory for soft/hard parcel flip."""
        p = self.cfg.physics
        dt = 1.0 / float(self.cfg.safety.control_hz)
        home_q = {
            "Left": np.asarray(start_state14[:6], dtype=np.float64).copy(),
            "Right": np.asarray(start_state14[7:13], dtype=np.float64).copy(),
        }
        home_w = float(self.cfg.robot.home_width_parcel_m)
        home_T = {
            side: self.guard.bases[side] @ self.kin.forward(home_q[side], home_w)
            for side in ("Left", "Right")
        }

        p_rl = dict(rl_params)
        static_table = abs(float(belt_speed)) < 0.015
        fast_belt = float(belt_speed) >= 0.08
        cad = float(p_rl.get("cadence_scale", 1.0)) * float(p.parcel_cadence_scale)
        if kind == "soft":
            h_nom = 0.064
            size_xyz = np.array([float(det.length_m), float(det.width_m), h_nom], dtype=np.float64)
            adj = {
                "pick_trigger_x": -0.60 if static_table else -0.35,
                "right_assist_push": False,
                "arc_drop_power": 0.45,
                "arc_release_dx_m": 0.0,
                "arc_release_lift_m": 0.026,
                "carry_lane_y_m": float(p_rl.get("carry_lane_y_m", 0.360)),
                "center_line_grasp": True,
                "flick_open_fraction": float(p_rl.get("flick_open_fraction", 0.82)),
                "flick_over_azimuth_deg": 38.0,
                "flick_over_tilt_deg": 28.0,
                "fulcrum_height_m": 0.068,
                "fulcrum_low_slide_exit": True,
                "fulcrum_retreat_frac": 0.80,
                "fulcrum_retreat_y_m": 0.245,
                "fulcrum_tap_dx_m": 0.062,
                "fulcrum_tap_min_x_m": -0.042,
                "keep_release_y_near_bag": True,
                "max_carry_dy_m": 0.020 if fast_belt else float(p_rl.get("max_carry_dy_m", 0.016)),
                "release_clear_dx_m": 0.0,
                "release_clear_z_m": 0.146,
                "release_dwell_frac": 0.0,
                "release_lift_frac": 0.42,
                "release_slide_first": False,
                "return_clear_fraction": 0.58,
                "strike_x": -0.60 if static_table else (-0.255 if fast_belt else -0.165),
                "w_release_m": 0.044,
                "release_pat_w_m": 0.095 if fast_belt else 0.044,
                "release_pat_w_start": 0.02,
                "x_over_max_m": 0.108 if fast_belt else 0.092,
                "z_over_above_belt_m": 0.084,
                "edge_bite_m": float(p_rl.get("edge_bite_m", 0.011)) + float(p.parcel_soft_bite_offset_m),
                "z_pick_above_belt_m": float(p_rl.get("z_pick_above_belt_m", 0.048)) + float(p.parcel_soft_z_offset_m),
                "z_hang_above_belt_m": float(p_rl.get("z_hang_above_belt_m", 0.222)),
                "t_to_hover": (0.46 if fast_belt else 0.72) * cad,
                "t_strike": (0.58 if fast_belt else 0.78) * cad,
                "t_pinch": (0.24 if fast_belt else 0.30) * cad,
                "t_lift_hang": 1.04 * cad,
                "t_hang_pause": 0.26 * cad,
                "t_assist_turn": 1.00 * cad,
                "t_release_pat": (1.12 if fast_belt else 1.25) * cad,
                "t_retreat": (0.54 if fast_belt else 0.68) * cad,
            }
            exp_cls = CaseV2ClothesFlickExpert
        else:
            h_nom = float(np.clip(0.042 + 0.35 * (float(det.length_m) - 0.215), 0.035, 0.050))
            size_xyz = np.array([float(det.length_m), float(det.width_m), h_nom], dtype=np.float64)
            adj = {
                "pick_trigger_x": -0.60 if static_table else -0.35,
                "brace_until": float(p_rl.get("brace_until", 0.30)),
                "stop_out_m": float(p_rl.get("stop_out_m", 0.020)),
                "release_frac": 0.92 if fast_belt else 0.84,
                "scale_pivot_reach": False,
                "rim_open_tilt_deg": 99.0 if fast_belt else 93.0,
                "release_at_measured_balance": True,
                "balance_trigger_offset_deg": (float(p_rl.get("balance_trigger_offset_deg", 0.5)) + 2.5) if fast_belt else float(p_rl.get("balance_trigger_offset_deg", 0.5)),
                "clear_measured_carton_tip": True,
                "release_rim_backoff_m": float(p_rl.get("release_rim_backoff_m", 0.030)) + (0.005 if fast_belt else 0.0),
                "release_rim_lift_m": 0.002,
                "thickness_relief": True,
                "thickness_relief_clearance_m": float(p_rl.get("thickness_relief_clearance_m", 0.014)),
                "thickness_relief_start_deg": 8.0,
                "w_release_m": 0.118,
                "edge_bite_m": float(p_rl.get("edge_bite_m", 0.018)) + float(p.parcel_hard_bite_offset_m),
                "z_pick_above_belt_m": float(p_rl.get("z_pick_above_belt_m", 0.050)) + float(p.parcel_hard_z_offset_m),
                "tip_angle_deg": 112.0 if fast_belt else float(p_rl.get("tip_angle_deg", 108.0)),
                "t_pivot_tip": float(p_rl.get("t_pivot_tip", 1.48)) * float(p.parcel_cadence_scale),
                "t_to_hover": (0.38 if fast_belt else 0.72) * float(p.parcel_cadence_scale),
                "t_strike": (0.52 if fast_belt else 0.88) * float(p.parcel_cadence_scale),
                "t_pinch": (0.24 if fast_belt else 0.30) * float(p.parcel_cadence_scale),
                "t_release_catch": (0.62 if fast_belt else 0.72) * float(p.parcel_cadence_scale),
                "t_retreat": (0.54 if fast_belt else 0.68) * float(p.parcel_cadence_scale),
            }
            exp_cls = CaseV2BoxPivotExpert

        expert = exp_cls(
            belt_speed=float(belt_speed),
            belt_top_z=float(self.cfg.belt.top_z_m),
            pouch_size_xyz=size_xyz,
            home_tcp_poses=home_T,
            home_width_m=home_w,
            home_joints=home_q,
            ik_solve_fn=self._solve_endpoint_ik,
            params=adj,
        )

        # Face-down parcel orientation (n_label_z = -1.0 -> FACE_DOWN_FLIP)
        yaw_rad = math.radians(float(det.yaw_deg))
        p_rot = Rotation.from_euler("zx", [yaw_rad, np.pi]).as_matrix()

        q_seed = {"Left": home_q["Left"].copy(), "Right": home_q["Right"].copy()}
        prev14 = np.asarray(start_state14, dtype=np.float64).copy()
        self.guard.reset_velocity_state()

        traj14: list[np.ndarray] = []
        phases: list[str] = []
        ik_fails = 0
        min_clr_mm = float("inf")
        peak_vel = 0.0

        for step in range(int(max_steps)):
            t_s = step * dt
            # Propagate parcel center along moving conveyor (+X)
            p_pos = np.array([
                float(det.cx) + float(belt_speed) * t_s,
                float(det.cy),
                float(self.cfg.belt.top_z_m) + 0.5 * float(size_xyz[2]),
            ], dtype=np.float64)
            arm_q_now = {"Left": prev14[:7].copy(), "Right": prev14[7:14].copy()}
            spec = expert.step(t_s, p_pos, p_rot, arm_q_now=arm_q_now, pixel_visible_ok=False)

            q_out = {}
            w_out = {}
            for side in ("Left", "Right"):
                mode_s, tgt, w_m = spec[side]
                w_out[side] = float(w_m)
                if mode_s == "joint":
                    q_out[side] = np.asarray(tgt, dtype=np.float64)[:6]
                else:
                    q_sol = self._solve_endpoint_ik(side, np.asarray(tgt, dtype=np.float64), q_seed[side], float(w_m))
                    if q_sol is not None:
                        q_out[side] = q_sol
                    else:
                        ik_fails += 1
                        q_out[side] = q_seed[side]
                q_seed[side] = q_out[side].copy()

            cand14 = np.array([*q_out["Left"], w_out["Left"], *q_out["Right"], w_out["Right"]], dtype=np.float64)
            safe14, info = self.guard.filter_command14(cand14, prev14, dt_s=dt)
            traj14.append(safe14)
            phases.append(str(expert.phase))
            prev14 = safe14
            min_clr_mm = min(min_clr_mm, info["min_clearance_mm"])
            peak_vel = max(peak_vel, info["peak_joint_vel_rad_s"])
            if expert.is_done():
                break

        return {
            "ok": ik_fails == 0 and expert.is_done(),
            "kind": kind,
            "traj14": np.asarray(traj14, dtype=np.float64),
            "phases": phases,
            "finished": bool(expert.is_done()),
            "ik_fails": ik_fails,
            "min_clearance_mm": float(min_clr_mm),
            "peak_joint_vel_rad_s": float(peak_vel),
        }
