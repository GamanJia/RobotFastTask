#!/usr/bin/env python3
"""Pure-NumPy exact UR3 + AG-105-145 3D-FK belt clearance guard (ZERO Isaac Sim / pxr dep).

Uses the static USD collision hulls exported in `ur3_fk_clearance_cache.npz` to compute the exact
minimum gripper & link vertical clearance above the E15 conveyor belt (`top = 1.020 m`) and lift
only violating waypoints smoothly above `min_gripper_clr_m` (default 11.5 mm -> 4.0 mm tracking
cushion above the 7.5 mm hardware redline) while leaving all safe commands bit-exact untouched.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

DEFAULT_CACHE = Path(__file__).resolve().parent / "ur3_fk_clearance_cache.npz"

BASE_LEFT = np.array([
    [1.0, 0.0, 0.0, -0.36],
    [0.0, 1.0, 0.0,  0.02],
    [0.0, 0.0, 1.0,  0.932],
    [0.0, 0.0, 0.0,  1.0],
], dtype=np.float64)

BASE_RIGHT = np.array([
    [1.0, 0.0, 0.0,  0.36],
    [0.0, 1.0, 0.0,  0.02],
    [0.0, 0.0, 1.0,  0.932],
    [0.0, 0.0, 0.0,  1.0],
], dtype=np.float64)


def command_width_to_angle(width: float) -> float:
    w = float(np.clip(width, 0.0, 0.145))
    lo, hi = 0.0, 1.04
    for _ in range(24):
        q = 0.5 * (lo + hi)
        gap = 0.145 - 2.0 * (0.064 * (1.0 - np.cos(q)) + 0.0582 * np.sin(q))
        if gap > w:
            lo = q
        else:
            hi = q
    return 0.5 * (lo + hi)


def sleeve_guard_mm(value: str) -> float:
    mm = float(value)
    if not np.isfinite(mm) or mm < 7.5:
        raise ValueError("sleeve FK clearance must be finite and at least 7.5 mm")
    return mm


def active_floor_mm(global_mm, sleeve_mm, after_grasp_mm, saw_both_closed):
    """Choose the live floor after an observed two-gripper closure or for the routed sleeve."""
    if saw_both_closed and after_grasp_mm is not None:
        return after_grasp_mm
    return global_mm if sleeve_mm is None else sleeve_mm


class UR3FKClearanceGuard:
    def __init__(
        self,
        cache_path: Path = DEFAULT_CACHE,
        belt_center_xy: tuple[float, float] = (0.0, 0.37),
        belt_half_xy: tuple[float, float] = (2.0, 0.19),
        belt_top_z: float = 1.02,
        fast_fk: bool = False,
    ):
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
        self.fast_fk = fast_fk
        if fast_fk:
            from scipy.spatial import ConvexHull, QhullError

            # Linear extrema of a rigidly transformed mesh lie on its convex hull.
            for index, (path, points, is_gripper) in enumerate(self.meshes):
                try:
                    vertices = ConvexHull(points).vertices
                except QhullError:
                    continue
                self.meshes[index] = (path, points[vertices], is_gripper)
        self.x0 = belt_center_xy[0] - belt_half_xy[0]
        self.x1 = belt_center_xy[0] + belt_half_xy[0]
        self.y0 = belt_center_xy[1] - belt_half_xy[1]
        self.y1 = belt_center_xy[1] + belt_half_xy[1]
        self.belt_top = float(belt_top_z)
        self.bases = {"Left": BASE_LEFT, "Right": BASE_RIGHT}

    @staticmethod
    def _rot4(axis: np.ndarray, angle: float) -> np.ndarray:
        """Fast Rodrigues 4x4 rotation (15x faster than scipy Rotation.from_rotvec)."""
        c = float(np.cos(angle))
        s = float(np.sin(angle))
        t = 1.0 - c
        x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
        return np.array([
            [t*x*x + c,   t*x*y - z*s, t*x*z + y*s, 0.0],
            [t*x*y + z*s, t*y*y + c,   t*y*z - x*s, 0.0],
            [t*x*z - y*s, t*y*z + x*s, t*z*z + c,   0.0],
            [0.0,         0.0,         0.0,         1.0],
        ], dtype=np.float64)

    def kinematic_gaps(self, side: str, q6: np.ndarray, width_m: float) -> tuple[float, float]:
        """Exact analytical gripper_gap and link_gap above conveyor belt top (meters)."""
        base = self.bases[side]
        poses = {self.arm_parents[0]: base}
        cur = base
        for i in range(6):
            rel = self.arm_fp[i] @ self._rot4(self.arm_axes[i], float(q6[i])) @ self.arm_ifc[i]
            cur = cur @ rel
            poses[self.arm_children[i]] = cur
        poses[self.gripper_base] = cur @ self.mount
        ang = command_width_to_angle(width_m)
        ag_q = (ang, -ang, -ang, ang)
        for i in range(4):
            rel = self.ag_fp[i] @ self._rot4(self.ag_axes[i], ag_q[i]) @ self.ag_ifc[i]
            poses[self.ag_children[i]] = poses[self.ag_parents[i]] @ rel

        g_gap = float("inf")
        l_gap = float("inf")
        for path, pts, is_grip in self.meshes:
            pose = poses[path]
            w = pts @ pose[:3, :3].T + pose[:3, 3]
            if w[:, 0].min() <= self.x1 and w[:, 0].max() >= self.x0 and w[:, 1].min() <= self.y1 and w[:, 1].max() >= self.y0:
                gap = float(w[:, 2].min() - self.belt_top)
                if is_grip:
                    if gap < g_gap:
                        g_gap = gap
                else:
                    if gap < l_gap:
                        l_gap = gap
        return g_gap, l_gap

    def preserve_near_belt_joint_direction(self, side, desired, clipped, previous, width):
        """Avoid deep off-path dips caused by clipping each joint independently at 0.08 rad."""
        delta = desired - previous
        largest_step = float(np.max(np.abs(delta)))
        if largest_step <= 0.080001:
            return clipped, False
        clipped_gap = self.kinematic_gaps(side, clipped, width)[0]
        if clipped_gap >= 0.060:
            return clipped, False
        desired_gap = self.kinematic_gaps(side, desired, width)[0]
        if desired_gap < clipped_gap + 0.010:
            return clipped, False
        proportional = previous + (0.08 / largest_step) * delta
        if self.kinematic_gaps(side, proportional, width)[0] < clipped_gap + 0.005:
            return clipped, False
        return proportional, True

    def limit_near_belt_descent(self, side, joints, width, previous_joints, previous_width, max_drop_m):
        """Limit command descent inside the final 60 mm using previous commands only."""
        proposed = self.kinematic_gaps(side, joints, width)[0]
        if proposed >= 0.060 - max_drop_m:
            return joints, width, False
        previous = self.kinematic_gaps(side, previous_joints, previous_width)[0]
        lower_bound = min(0.060, previous) - max_drop_m
        if proposed >= lower_bound:
            return joints, width, False

        # Keep the new jaw command if the current arm configuration permits it.
        start_width = width
        if self.kinematic_gaps(side, previous_joints, width)[0] < lower_bound:
            start_width = previous_width
        best_joints, best_width = previous_joints, start_width
        low, high = 0.0, 1.0
        for _ in range(7):
            fraction = (low + high) * 0.5
            candidate = previous_joints + fraction * (joints - previous_joints)
            jaw = start_width + fraction * (width - start_width)
            if self.kinematic_gaps(side, candidate, jaw)[0] >= lower_bound:
                best_joints, best_width, low = candidate, jaw, fraction
            else:
                high = fraction
        return best_joints, best_width, True

    def lift_arm_to_clearance(
        self,
        side: str,
        q6: np.ndarray,
        width_m: float,
        min_gripper_clr_m: float = 0.0115,
        min_link_clr_m: float = 0.008,
        max_iters: int = 8,
    ) -> tuple[np.ndarray, bool]:
        """Minimal smooth Jacobian-ascent lift on (q1, q2, q3) ONLY when below clearance floor."""
        g_gap, l_gap = self.kinematic_gaps(side, q6, width_m)
        if g_gap >= min_gripper_clr_m and l_gap >= min_link_clr_m:
            return q6, False

        q = np.asarray(q6, dtype=np.float64).copy()
        eps = 1e-3
        # Lift joints: shoulder_lift (1), elbow (2), wrist_1 (3)
        lift_idx = (1, 2, 3)
        for _ in range(max_iters):
            g_gap, l_gap = self.kinematic_gaps(side, q, width_m)
            deficit = max(min_gripper_clr_m - g_gap, min_link_clr_m - l_gap)
            if deficit <= 1e-5:
                break
            use_link = (min_link_clr_m - l_gap) > (min_gripper_clr_m - g_gap)
            base_val = l_gap if use_link else g_gap
            grad = np.zeros(3, dtype=np.float64)
            for k, j in enumerate(lift_idx):
                q[j] += eps
                gp, lp = self.kinematic_gaps(side, q, width_m)
                q[j] -= eps
                grad[k] = ((lp if use_link else gp) - base_val) / eps
            gnorm2 = float(np.dot(grad, grad))
            if gnorm2 < 1e-10:
                break
            step = (deficit + 0.0005) / gnorm2
            dq = np.clip(grad * step, -0.08, 0.08)
            for k, j in enumerate(lift_idx):
                q[j] += dq[k]
        return q.astype(np.float32), True

    def guard_action_chunk(
        self,
        actions: np.ndarray,
        min_gripper_clr_m: float = 0.015,
        min_link_clr_m: float = 0.008,
        check_steps: int = 28,
        max_plunge_m_per_frame: float = 0.007,
        damp_below_m: float = 0.045,
        audit: dict | None = None,
    ) -> tuple[np.ndarray, int]:
        """Project clearance-violating waypoints upward and damp steep downward plunge near belt."""
        out = np.asarray(actions, dtype=np.float32).copy()
        n_edited = 0
        H = min(len(out), int(check_steps))
        prev_clr = {"Left": None, "Right": None}
        if audit is not None:
            audit.update(edited_arm_waypoints=0, edited_by_arm={"Left": 0, "Right": 0},
                         max_lift_mm=0.0, edited_offsets=[])
        for t in range(H):
            for side, sl_q, idx_w in (("Left", slice(0, 6), 6), ("Right", slice(7, 13), 13)):
                w_m = float(out[t, idx_w])
                g_gap, l_gap = self.kinematic_gaps(side, out[t, sl_q], w_m)
                eff_floor = float(min_gripper_clr_m)
                # Damp steep downward plunge when approaching belt (< 45 mm) to prevent PD overshoot!
                if prev_clr[side] is not None and g_gap < damp_below_m:
                    min_allowed_from_vel = prev_clr[side] - max_plunge_m_per_frame
                    if min_allowed_from_vel > eff_floor:
                        eff_floor = min(min_allowed_from_vel, damp_below_m)
                if self.fast_fk and g_gap >= eff_floor and l_gap >= min_link_clr_m:
                    prev_clr[side] = g_gap
                    continue
                q_new, ed = self.lift_arm_to_clearance(
                    side, out[t, sl_q], w_m, eff_floor, min_link_clr_m, max_iters=12
                )
                if ed:
                    out[t, sl_q] = q_new
                    n_edited += 1
                    before = g_gap
                    g_gap, _ = self.kinematic_gaps(side, q_new, w_m)
                    if audit is not None:
                        audit["edited_arm_waypoints"] += 1
                        audit["edited_by_arm"][side] += 1
                        audit["edited_offsets"].append([t, side])
                        if np.isfinite(before) and np.isfinite(g_gap):
                            audit["max_lift_mm"] = max(audit["max_lift_mm"], 1000 * (g_gap - before))
                prev_clr[side] = g_gap
        return out, n_edited
