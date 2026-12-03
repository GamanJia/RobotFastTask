"""CPU-only verification of 2-sided FEM soft-pouch planner, 3D CAD finger/belt clearances & continuous IK."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
RT = WORKSPACE_ROOT / "20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/code/UR3_Conveyor_Scene/runtime"
sys.path.insert(0, str(RT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ag_fingertip_geometry import AGFingerGeometry  # noqa: E402
from ag_trajectory_retarget import AGKinematics  # noqa: E402
from soft_parcel_expert import BimanualSoftParcelExpert, compute_soft_flip_plan, default_params  # noqa: E402

BASES = {"Left": (-0.36, 0.02, 0.932), "Right": (0.36, 0.02, 0.932)}
BELT_TOP = 1.02
TABLE_Z = 0.92


def gripper_world_points(fg: AGFingerGeometry, T_w: np.ndarray, w: float) -> np.ndarray:
    pts = fg.finger_points(float(w))
    all_loc = np.concatenate([pts["left"], pts["right"]], axis=0)
    return all_loc @ T_w[:3, :3].T + T_w[:3, 3]


def min_finger_pair_dist_mm(fg: AGFingerGeometry, T_L: np.ndarray, w_L: float, T_R: np.ndarray, w_R: float) -> float:
    pts_L = gripper_world_points(fg, T_L, w_L)[::4]
    pts_R = gripper_world_points(fg, T_R, w_R)[::4]
    d = np.linalg.norm(pts_L[:, None, :] - pts_R[None, :, :], axis=-1)
    return float(d.min()) * 1000.0


def min_belt_clearance_mm(fg: AGFingerGeometry, T: np.ndarray, w: float, belt_top: float = BELT_TOP) -> float:
    pts = gripper_world_points(fg, T, w)
    return (float(pts[:, 2].min()) - belt_top) * 1000.0


def main() -> None:
    catalog = json.loads((PROJECT_ROOT / "configs/pouch_catalog.json").read_text())
    home_cfg = json.loads((PROJECT_ROOT / "configs/home_pose.json").read_text())
    kin = AGKinematics()
    fg = AGFingerGeometry(kin)

    bases_w = {}
    for side, xyz in BASES.items():
        T = np.eye(4)
        T[:3, 3] = xyz
        bases_w[side] = T
    home_w = float(home_cfg["gripper_width_m"])
    home_q = {s: np.array(home_cfg["joints_rad"][s], dtype=float) for s in ("Left", "Right")}
    home_T = {s: bases_w[s] @ kin.forward(home_q[s], home_w) for s in ("Left", "Right")}
    P = default_params()

    def solve_endpoint_ik(side: str, T_w: np.ndarray, seed: np.ndarray, w: float):
        Binv = np.linalg.inv(bases_w[side])
        T_b = Binv @ T_w
        cands = [seed]
        if side == "Right":
            cands.extend([
                np.array([1.35, -1.33, 1.30, 0.02, -0.25, 1.57]),
                np.array([1.35, -1.33, 1.30, 0.02, -0.25, -1.57]),
                np.array([1.35, -1.33, 1.30, 0.02, -0.25, 0.0]),
            ])
        best_q, best_sc = None, 1e9
        for s0 in cands:
            res, _ = kin.inverse_with_restarts(T_b, s0, float(w), restart_count=6, max_evaluations=160)
            if not res.success:
                continue
            q = res.joints
            M = np.eye(4)
            zs = []
            for j, a in zip(kin._joints, q):
                M = M @ j.relative(a)
                zs.append((bases_w[side] @ M)[2, 3])
            if min(zs) < TABLE_Z + 0.06:
                continue
            sc = float(np.linalg.norm(q - seed)) + max(0.0, abs(float(q[1] + q[2] + q[3])) - 2.2) * 10.0
            if sc < best_sc:
                best_sc, best_q = sc, q.copy()
        return best_q

    print("1) Checking 12 soft pouches x 2 faces (up/down) x 12 yaws = 288 plans (3D CAD clearances)...")
    min_ho_mm = 1e9
    min_ho_case = None
    min_pick_belt_mm = 1e9
    min_place_belt_mm = 1e9
    n_up = n_down = 0
    for pid, meta in catalog["pouches"].items():
        sz = np.array(meta["size_xyz_m"], dtype=float)
        for face in ("up", "down"):
            R_base = np.eye(3) if face == "up" else Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
            for yaw in range(0, 360, 30):
                R0 = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ R_base
                p0 = np.array([-0.33, 0.32, BELT_TOP + 0.5 * sz[2]])
                pl = compute_soft_flip_plan(p0, R0, sz, 0.05, BELT_TOP, P, t_trigger_s=0.05, pixel_visible_ok=(face == "up"))
                if face == "up":
                    assert pl.stage1_decision == "ALREADY_UP"
                    n_up += 1
                else:
                    assert pl.stage1_decision == "FACE_DOWN_FLIP"
                    n_down += 1
                    d_ho = min_finger_pair_dist_mm(fg, pl.T_left_handoff, pl.w_grip_L, pl.T_right_handoff, pl.w_grip_R)
                    d_pk = min_belt_clearance_mm(fg, pl.T_left_pick, pl.w_open_L)
                    d_pl = min_belt_clearance_mm(fg, pl.T_right_place_base, pl.w_grip_R)
                    if d_ho < min_ho_mm:
                        min_ho_mm, min_ho_case = d_ho, (pid, yaw)
                    min_pick_belt_mm = min(min_pick_belt_mm, d_pk)
                    min_place_belt_mm = min(min_place_belt_mm, d_pl)
                    assert d_ho >= 45.0, f"Handoff finger clash: {pid} yaw={yaw} d={d_ho:.1f}mm"
                    assert d_pk >= 2.5, f"Pick belt clash: {pid} yaw={yaw} d={d_pk:.1f}mm"
                    assert d_pl >= 12.0, f"Place belt clash: {pid} yaw={yaw} d={d_pl:.1f}mm"
                    # Verify hanging drape (Ry+90) + Left yaw turn (Rz+90) + Right away-flip (Rx-90) turns label strictly +Z_world!
                    R_yaw = Rotation.from_euler("z", -pl.yaw_pick_rad, degrees=False).as_matrix()
                    R_ry90 = Rotation.from_euler("y", 90.0, degrees=True).as_matrix()
                    R_rzp90 = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()
                    R_rxm90 = Rotation.from_euler("x", -90.0, degrees=True).as_matrix()
                    R_after_flip = R_rxm90 @ R_rzp90 @ R_ry90 @ R_yaw @ R0
                    assert R_after_flip[2, 2] > 0.9999, f"Final label not +Z! {R_after_flip[:, 2]}"

    print(f"  PASS {n_up + n_down}/288 plans! (ALREADY_UP={n_up}, FACE_DOWN_FLIP={n_down})")
    print(f"  Min 3D CAD finger-to-finger clearance at handoff: {min_ho_mm:.1f} mm {min_ho_case}")
    print(f"  Min 3D CAD fingertip-to-belt clearance at pick:   {min_pick_belt_mm:.1f} mm")
    print(f"  Min 3D CAD fingertip-to-belt clearance at place:  {min_place_belt_mm:.1f} mm")

    print("\n2) Checking full continuous 15 Hz kinematic IK rollouts (10 diverse pouches + FEM sag)...")
    test_cases = [
        ("poly_white_m", "up", 30.0, 0.0),
        ("poly_white_m", "down", 0.0, -0.020),
        ("poly_black_m", "down", 45.0, -0.025),
        ("poly_blue_m", "down", 85.0, -0.018),
        ("poly_yellow_s", "down", 135.0, -0.015),
        ("poly_pink_s", "down", 210.0, -0.015),
        ("poly_grey_l", "down", 275.0, -0.030),
        ("bubble_kraft_m", "down", 340.0, -0.010),
        ("poly_white_plump", "down", 170.0, -0.028),
        ("unseen_orange_poly", "down", 115.0, -0.022),
    ]
    for pid, face, yaw, sag_z in test_cases:
        sz = np.array(catalog["pouches"][pid]["size_xyz_m"], dtype=float)
        R_base = np.eye(3) if face == "up" else Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
        R0 = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ R_base
        exp = BimanualSoftParcelExpert(0.05, BELT_TOP, sz, home_T, home_w, home_q, ik_solve_fn=solve_endpoint_ik)
        seeds = {s: home_q[s].copy() for s in ("Left", "Right")}
        dt = 1.0 / 15.0
        ik_fails = 0
        max_vel = 0.0
        t = 0.0
        while t < 9.5 and exp.phase != "done":
            p_cur = np.array([-0.33 + 0.05 * t, 0.32, BELT_TOP + 0.5 * sz[2]])
            ho_r = (exp.plan.T_right_handoff[:3, 3] + np.array([0.0, 0.0, sag_z])) if exp.plan is not None else None
            goals = exp.step(t, p_cur, R0, arm_q_now=seeds, pixel_visible_ok=(face == "up"), right_end_pos_w=ho_r)
            for side in ("Left", "Right"):
                mode, tgt, w = goals[side]
                if mode == "joint":
                    q_new = np.asarray(tgt, dtype=float)
                else:
                    Binv = np.linalg.inv(bases_w[side])
                    res = kin.inverse(Binv @ tgt, seeds[side], float(w), max_evaluations=140)
                    if not res.success or res.max_joint_step > 0.45:
                        res2, _ = kin.inverse_with_restarts(Binv @ tgt, seeds[side], float(w), restart_count=6, max_evaluations=140, max_joint_step=0.60)
                        if res2.success:
                            res = res2
                    if not res.success:
                        ik_fails += 1
                        continue
                    q_new = res.joints
                v = float(np.max(np.abs(q_new - seeds[side])) / dt)
                max_vel = max(max_vel, v)
                seeds[side] = q_new.copy()
            t += dt
        assert exp.phase == "done" and ik_fails == 0, f"FAIL {pid} yaw={yaw}: phase={exp.phase}, ik_fails={ik_fails}"
        print(f"  PASS {pid:22s} {face:4s} yaw={yaw:5.1f} sag={sag_z*1000:+5.1f}mm dur={t:.2f}s max_dq={max_vel:.2f} rad/s ik=0")

    print("\nALL 2-SIDED SOFT-POUCH KINEMATIC, CLEARANCE & SAG-AWARE ROLLOUT CHECKS PASSED!")


if __name__ == "__main__":
    main()
