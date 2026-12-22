"""100% USD-Free & Isaac-Free UR3 + AG-105-145 Kinematics, IK & 90 Hz 3D-FK Clearance Guard.

Loads static joint frames & convex-hull mesh caches from local  files with ZERO  / 
dependencies, and dynamically honors real workstation calibration ().
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from workstation_config import KIT_ROOT, WorkstationConfig


DEFAULT_KIN_CACHE = KIT_ROOT / "assets/ur3_ag_kinematics_cache.npz"
DEFAULT_FK_CACHE = KIT_ROOT / "assets/ur3_fk_clearance_cache.npz"


def command_width_to_angle(width_m: float) -> float:
    w = float(np.clip(width_m, 0.0, 0.145))
    lo, hi = 0.0, 1.04
    for _ in range(30):
        q = 0.5 * (lo + hi)
        gap = 0.145 - 2.0 * (0.064 * (1.0 - np.cos(q)) + 0.0582 * np.sin(q))
        if gap > w:
            lo = q
        else:
            hi = q
    return 0.5 * (lo + hi)


def _rot4(axis: np.ndarray, angle: float) -> np.ndarray:
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    t = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array(
        [
            [t * x * x + c, t * x * y - z * s, t * x * z + y * s, 0.0],
            [t * x * y + z * s, t * y * y + c, t * y * z - x * s, 0.0],
            [t * x * z - y * s, t * y * z + x * s, t * z * z + c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _make_base_transform(xyz: list[float], rpy_deg: list[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", np.deg2rad(rpy_deg)).as_matrix()
    T[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return T


@dataclass(frozen=True)
class IKResult:
    success: bool
    joints: np.ndarray
    position_error: float
    orientation_error: float
    reason: str
    evaluations: int
    max_joint_step: float


@dataclass(frozen=True)
class _CachedJoint:
    name: str
    parent: str
    child: str
    frame_parent: np.ndarray
    inverse_frame_child: np.ndarray
    axis: np.ndarray

    def relative(self, angle: float) -> np.ndarray:
        return self.frame_parent @ _rot4(self.axis, float(angle)) @ self.inverse_frame_child


class PureUR3AGKinematics:
    """Drop-in USD-free replacement for SleeveKinematics (bit-exact FK & seeded Levenberg-Marquardt IK)."""

    def __init__(self, cache_path: str | Path = DEFAULT_KIN_CACHE):
        z = np.load(cache_path, allow_pickle=False)
        self.limits = z["limits"].astype(np.float64)
        self._mount = z["mount"].astype(np.float64)
        self._gripper_base = str(z["gripper_base"].item())

        self._joints: list[_CachedJoint] = []
        for i in range(6):
            self._joints.append(
                _CachedJoint(
                    str(z["joint_names"][i]),
                    str(z["joint_parents"][i]),
                    str(z["joint_children"][i]),
                    z["joint_fp"][i].astype(np.float64),
                    z["joint_ifc"][i].astype(np.float64),
                    z["joint_axes"][i].astype(np.float64),
                )
            )
        self._parent_frames = z["joint_fp"].astype(np.float64)
        self._child_frames = z["joint_ifc"].astype(np.float64)
        self._joint_axes = z["joint_axes"].astype(np.float64)

        self._ag_joints: list[_CachedJoint] = []
        for i in range(4):
            self._ag_joints.append(
                _CachedJoint(
                    str(z["ag_names"][i]),
                    str(z["ag_parents"][i]),
                    str(z["ag_children"][i]),
                    z["ag_fp"][i].astype(np.float64),
                    z["ag_ifc"][i].astype(np.float64),
                    z["ag_axes"][i].astype(np.float64),
                )
            )
        self._pad_centers = [
            (str(z["pad_bodies"][i]), z["pad_points"][i].astype(np.float64))
            for i in range(len(z["pad_bodies"]))
        ]

    def forward_wrist(self, joints: np.ndarray) -> np.ndarray:
        q = np.asarray(joints, dtype=np.float64).reshape(6)
        T = np.eye(4, dtype=np.float64)
        for i in range(6):
            T = T @ (self._parent_frames[i] @ _rot4(self._joint_axes[i], float(q[i])) @ self._child_frames[i])
        return T

    def _ag_contacts(self, command_width: float) -> np.ndarray:
        ang = command_width_to_angle(float(command_width))
        poses = {self._gripper_base: np.eye(4, dtype=np.float64)}
        for joint, q in zip(self._ag_joints, (ang, -ang, -ang, ang)):
            poses[joint.child] = poses[joint.parent] @ joint.relative(q)
        return np.array([poses[path][:3, :3] @ pt + poses[path][:3, 3] for path, pt in self._pad_centers])

    def tcp_in_gripper(self, command_width: float = 0.12) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = self._ag_contacts(command_width).mean(axis=0)
        return T

    def tool_transform(self, command_width: float = 0.12) -> np.ndarray:
        return self._mount @ self.tcp_in_gripper(command_width)

    def forward(self, joints: np.ndarray, command_width: float = 0.12) -> np.ndarray:
        return self.forward_wrist(joints) @ self.tool_transform(command_width)

    def inverse(
        self,
        target: np.ndarray,
        seed: np.ndarray,
        command_width: float = 0.12,
        *,
        position_tolerance: float = 0.001,
        orientation_tolerance: float = 0.01,
        max_evaluations: int = 120,
        max_joint_step: float | None = None,
    ) -> IKResult:
        T_tgt = np.asarray(target, dtype=np.float64)
        q0 = np.clip(np.asarray(seed, dtype=np.float64).reshape(6), self.limits[:, 0], self.limits[:, 1])
        T_tool = self.tool_transform(command_width)
        R_tgt = T_tgt[:3, :3]
        p_tgt = T_tgt[:3, 3]

        def residual(q: np.ndarray) -> np.ndarray:
            T = self.forward_wrist(q) @ T_tool
            dp = (T[:3, 3] - p_tgt) * 100.0
            rot_err = Rotation.from_matrix(R_tgt.T @ T[:3, :3]).as_rotvec() * 10.0
            reg = (q - q0) * 1e-3
            return np.concatenate([dp, rot_err, reg])

        sol = least_squares(
            residual,
            q0,
            bounds=(self.limits[:, 0], self.limits[:, 1]),
            max_nfev=int(max_evaluations),
            ftol=1e-9,
            xtol=1e-9,
            gtol=1e-9,
        )
        q_sol = sol.x.copy()
        T_sol = self.forward_wrist(q_sol) @ T_tool
        p_err = float(np.linalg.norm(T_sol[:3, 3] - p_tgt))
        o_err = float(np.linalg.norm(Rotation.from_matrix(R_tgt.T @ T_sol[:3, :3]).as_rotvec()))
        step = float(np.max(np.abs(q_sol - q0)))
        reasons = []
        if p_err > position_tolerance:
            reasons.append("position_residual")
        if o_err > orientation_tolerance:
            reasons.append("orientation_residual")
        if max_joint_step is not None and step > max_joint_step:
            reasons.append("joint_step_limit")
        return IKResult(not reasons, q_sol, p_err, o_err, ",".join(reasons) or "converged", int(sol.nfev), step)

    def inverse_with_restarts(
        self,
        target: np.ndarray,
        seed: np.ndarray,
        command_width: float = 0.12,
        *,
        position_tolerance: float = 0.001,
        orientation_tolerance: float = 0.01,
        max_evaluations: int = 120,
        max_joint_step: float | None = None,
        restart_count: int = 6,
    ) -> tuple[IKResult, dict[str, Any]]:
        ref = np.asarray(seed, dtype=np.float64).reshape(6)
        best = self.inverse(
            target,
            ref,
            command_width,
            position_tolerance=position_tolerance,
            orientation_tolerance=orientation_tolerance,
            max_evaluations=max_evaluations,
            max_joint_step=max_joint_step,
        )
        if best.success:
            return best, {"restarts": 0}
        rng = np.random.default_rng(42)
        for r in range(int(restart_count)):
            s_try = np.clip(ref + rng.normal(0.0, 0.35, size=6), self.limits[:, 0], self.limits[:, 1])
            cand = self.inverse(
                target,
                s_try,
                command_width,
                position_tolerance=position_tolerance,
                orientation_tolerance=orientation_tolerance,
                max_evaluations=max_evaluations,
                max_joint_step=max_joint_step,
            )
            # Rewrap angles nearest to reference
            q = cand.joints.copy()
            for j in range(6):
                eq = q[j] + 2.0 * np.pi * np.arange(-2, 3)
                eq = eq[(eq >= self.limits[j, 0] - 1e-9) & (eq <= self.limits[j, 1] + 1e-9)]
                if eq.size > 0:
                    q[j] = eq[int(np.argmin(np.abs(eq - ref[j])))]
            step = float(np.max(np.abs(q - ref)))
            ok = (
                cand.position_error <= position_tolerance
                and cand.orientation_error <= orientation_tolerance
                and (max_joint_step is None or step <= max_joint_step)
            )
            cand_w = IKResult(ok, q, cand.position_error, cand.orientation_error, "converged" if ok else cand.reason, cand.evaluations, step)
            if cand_w.success and (not best.success or cand_w.max_joint_step < best.max_joint_step):
                best = cand_w
            elif (not best.success) and (cand_w.position_error + 0.1 * cand_w.orientation_error < best.position_error + 0.1 * best.orientation_error):
                best = cand_w
        return best, {"restarts": int(restart_count)}


class ConfigurableUR3FKGuard:
    """Dynamically calibrated 90 Hz / 30 Hz 3D-FK belt clearance & joint velocity/acc safety guard."""

    def __init__(self, cfg: WorkstationConfig, cache_path: str | Path = DEFAULT_FK_CACHE, fast_fk: bool = True):
        self.cfg = cfg
        z = np.load(cache_path, allow_pickle=False)
        self.arm_parents = [str(x) for x in z["arm_parents"]]
        self.arm_children = [str(x) for x in z["arm_children"]]
        self.arm_fp = z["arm_fp"].astype(np.float64)
        self.arm_ifc = z["arm_ifc"].astype(np.float64)
        self.arm_axes = z["arm_axes"].astype(np.float64)
        self.mount = z["mount"].astype(np.float64)
        self.gripper_base = str(z["gripper_base"].item())
        self.ag_parents = [str(x) for x in z["ag_parents"]]
        self.ag_children = [str(x) for x in z["ag_children"]]
        self.ag_fp = z["ag_fp"].astype(np.float64)
        self.ag_ifc = z["ag_ifc"].astype(np.float64)
        self.ag_axes = z["ag_axes"].astype(np.float64)
        n_m = int(z["n_meshes"].item())
        self.meshes = [
            (str(z["mesh_paths"][i]), z[f"mesh_pts_{i}"].astype(np.float64), bool(z["mesh_is_gripper"][i]))
            for i in range(n_m)
        ]
        if fast_fk:
            for idx, (path, pts, is_g) in enumerate(self.meshes):
                try:
                    verts = ConvexHull(pts).vertices
                    self.meshes[idx] = (path, pts[verts], is_g)
                except QhullError:
                    pass

        self.belt_top = float(cfg.belt.top_z_m)
        self.x0 = float(cfg.belt.center_x_m - 0.5 * cfg.belt.length_x_m)
        self.x1 = float(cfg.belt.center_x_m + 0.5 * cfg.belt.length_x_m)
        self.y0 = float(cfg.belt.center_y_m - 0.5 * cfg.belt.width_y_m)
        self.y1 = float(cfg.belt.center_y_m + 0.5 * cfg.belt.width_y_m)
        self.bases = {
            "Left": _make_base_transform(cfg.robot.base_left_xyz, cfg.robot.base_left_rpy_deg),
            "Right": _make_base_transform(cfg.robot.base_right_xyz, cfg.robot.base_right_rpy_deg),
        }
        self._prev_vel14 = np.zeros(14, dtype=np.float64)

    def reset_velocity_state(self) -> None:
        self._prev_vel14[:] = 0.0

    def kinematic_gaps(self, side: str, q6: np.ndarray, width_m: float) -> tuple[float, float]:
        base = self.bases[side]
        poses = {self.arm_parents[0]: base}
        cur = base
        for i in range(6):
            cur = cur @ (self.arm_fp[i] @ _rot4(self.arm_axes[i], float(q6[i])) @ self.arm_ifc[i])
            poses[self.arm_children[i]] = cur
        poses[self.gripper_base] = cur @ self.mount
        ang = command_width_to_angle(width_m)
        for i, q in enumerate((ang, -ang, -ang, ang)):
            poses[self.ag_children[i]] = poses[self.ag_parents[i]] @ (
                self.ag_fp[i] @ _rot4(self.ag_axes[i], q) @ self.ag_ifc[i]
            )
        g_gap = float("inf")
        l_gap = float("inf")
        for path, pts, is_g in self.meshes:
            pose = poses[path]
            w = pts @ pose[:3, :3].T + pose[:3, 3]
            if w[:, 0].min() <= self.x1 and w[:, 0].max() >= self.x0 and w[:, 1].min() <= self.y1 and w[:, 1].max() >= self.y0:
                gap = float(w[:, 2].min() - self.belt_top)
                if is_g:
                    g_gap = min(g_gap, gap)
                else:
                    l_gap = min(l_gap, gap)
        return g_gap, l_gap

    def min_clearance_mm(self, cmd14: np.ndarray) -> float:
        c = np.asarray(cmd14, dtype=np.float64).reshape(14)
        gl, ll = self.kinematic_gaps("Left", c[:6], c[6])
        gr, lr = self.kinematic_gaps("Right", c[7:13], c[13])
        return min(gl, ll, gr, lr) * 1000.0

    def filter_command14(
        self,
        target14: np.ndarray,
        prev14: np.ndarray,
        *,
        dt_s: float | None = None,
        guard_mm: float | None = None,
        substeps: int = 3,
        brake_to_stop: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Enforce gripper bounds, joint velocity/acc limits, and 90 Hz interpolated FK belt clearance."""
        dt = float(dt_s) if dt_s is not None else 1.0 / float(self.cfg.safety.control_hz)
        floor_mm = float(guard_mm) if guard_mm is not None else float(self.cfg.safety.fk_guard_mm)
        max_v = float(self.cfg.safety.max_joint_vel_rad_s)
        max_a = float(self.cfg.safety.max_joint_acc_rad_s2)

        prev = np.asarray(prev14, dtype=np.float64).reshape(14).copy()
        cmd = np.asarray(target14, dtype=np.float64).reshape(14).copy()
        cmd[6] = float(np.clip(cmd[6], self.cfg.robot.gripper_min_m, self.cfg.robot.gripper_max_m))
        cmd[13] = float(np.clip(cmd[13], self.cfg.robot.gripper_min_m, self.cfg.robot.gripper_max_m))

        # 1) Joint velocity + acceleration clamping (optional zero-overshoot braking when stopping at a fixed target)
        arm_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        err = cmd[arm_idx] - prev[arm_idx]
        raw_vel = err / max(dt, 1e-4)
        if brake_to_stop:
            v_cap = np.minimum(max_v, np.sqrt(2.0 * max_a * np.abs(err)))
            vel_clipped = np.clip(raw_vel, -v_cap, v_cap)
        else:
            vel_clipped = np.clip(raw_vel, -max_v, max_v)
        dv = np.clip(vel_clipped - self._prev_vel14[arm_idx], -max_a * dt, max_a * dt)
        safe_vel = np.clip(self._prev_vel14[arm_idx] + dv, -max_v, max_v)
        cmd[arm_idx] = prev[arm_idx] + safe_vel * dt

        # 2) Per-arm decoupled 90 Hz FK clearance guard (Left arm NEVER freezes Right arm or vice versa!)
        clamped_fk = False
        min_mm = float("inf")
        for side, sl in (("Left", slice(0, 7)), ("Right", slice(7, 14))):
            p_arm = prev[sl]
            c_arm = cmd[sl]

            def _arm_seg_min_mm(c_end: np.ndarray, _s: str = side, _p: np.ndarray = p_arm) -> float:
                mm = float("inf")
                for a in np.linspace(1.0 / substeps, 1.0, substeps):
                    mid = _p + a * (c_end - _p)
                    g_gap, l_gap = self.kinematic_gaps(_s, mid[:6], float(mid[6]))
                    mm = min(mm, min(g_gap, l_gap) * 1000.0)
                return mm

            arm_mm = _arm_seg_min_mm(c_arm)
            if arm_mm < floor_mm:
                clamped_fk = True
                lo, hi = 0.0, 1.0
                for _ in range(10):
                    m = 0.5 * (lo + hi)
                    cand = p_arm + m * (c_arm - p_arm)
                    if _arm_seg_min_mm(cand) >= floor_mm:
                        lo = m
                    else:
                        hi = m
                c_bt = p_arm + lo * (c_arm - p_arm)
                # Preserve gripper command if safe across all substeps at backtracked arm pose
                c_try_g = c_bt.copy()
                c_try_g[6] = c_arm[6]
                if _arm_seg_min_mm(c_try_g) >= floor_mm:
                    c_arm = c_try_g
                else:
                    c_arm = c_bt
                cmd[sl] = c_arm
                arm_mm = _arm_seg_min_mm(c_arm)
            min_mm = min(min_mm, arm_mm)

        self._prev_vel14[arm_idx] = (cmd[arm_idx] - prev[arm_idx]) / max(dt, 1e-4)
        peak_vel = float(np.max(np.abs(self._prev_vel14[arm_idx])))
        return cmd, {
            "min_clearance_mm": float(min_mm),
            "fk_clamped": bool(clamped_fk),
            "safety_stop": bool(min_mm < float(self.cfg.safety.safety_stop_mm)),
            "peak_joint_vel_rad_s": peak_vel,
        }
