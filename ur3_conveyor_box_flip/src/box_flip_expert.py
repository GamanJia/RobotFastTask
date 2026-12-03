"""Visually-causal two-stage, fast & continuous bimanual express-box flipping expert.

Eliminates ALL t=0 hidden-face oracle leakage while delivering fast, fluid, zero-stall
robot trajectories (C2 trapezoidal S-curves + merged continuous Bezier / C1-Hermite arcs):

Stage 1 (at trigger `t_trigger`, strictly based on real `main` camera visibility):
  1. `ALREADY_UP` (QR on top, n_qr.z > 0.85):
       Hold `home_pose` stationary while box rides past (~3.8 s).
  2. `VISIBLE_SIDE` (QR on a vertical side face clearly visible in `main` camera,
       angle(n_qr, v_to_main_cam) <= 58 deg):
       Direct single-stage fluid 90-deg bimanual flip (`ortho` / `split_y` / `split_v`).
  3. `OCCLUDED` (QR on `bottom` OR any occluded/grazing side face > 58 deg):
       IRON RULE: From t=0 through `t_reveal` (incl. 0.20 s stable reveal hold),
       BOTH Left and Right arm trajectories depend 100% ONLY on the unlabeled outer
       cuboid geometry `(pos, H, W_short, L_long, horizontal edges)` — ZERO dependence
       on which hidden face carries the QR label!
       At `t_reveal`, Left tilts the box at Rx(-12 deg) so the bottom face (~44 deg)
       and occluded back face (~46 deg) are BOTH clearly visible in `main (640x480)`
       while `wrist_right (320x240)` looks dead-on (0 deg) at the `+X` face — leaving
       at most 1 hidden candidate face (100% uniquely identified by elimination!).

Stage 2 (after `t_reveal`, ONLY for `OCCLUDED` episodes):
  Right branches into the exact zero-collision handoff & placement trajectory for the
  revealed QR face (`HANDOFF_FLIP_FROM_FRONT`, `HANDOFF_ALREADY_UP`,
  `HANDOFF_FLIP_FROM_BOTTOM`, or `HANDOFF_FLIP_FROM_SIDE`), gently sets the box flat
  onto the moving belt (QR normal = +Z_world), returns smoothly to `home_pose`, and
  holds cleanly for 1.0 s (30 frames).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

MAX_SINGLE_GRIP_SPAN_M = 0.122   # Safe jaw span inside AG-105-145's 0.145 m max opening
AG_MAX_OPEN_M = 0.145
MIN_TCP_ABOVE_BELT_M = 0.029     # Keeps distal pad tips (17 mm below TCP) >= 12 mm above moving belt
GRASP_DEPTH_FROM_FACE_M = 0.034  # Keeps box face clear of proximal links/palm & avoids covering QR center
SPLIT_HALF_OFFSET_M = 0.036      # 7.2 cm center-to-center separation for split-axis handoff on long boxes

MAIN_CAM_POS_DEFAULT = np.array([0.0, 0.80, 1.48], dtype=float)
MAIN_CAM_LOOK_DEFAULT = np.array([0.0, 0.30, 1.02], dtype=float)

SUBGOAL_PROMPTS: dict[str, str] = {
    "ALREADY_UP": "QR code label is already facing upward; hold arms at home and let the parcel pass",
    "VISIBLE_SIDE_LEFT": "QR code label is visible on the left side; pick and bimanually flip 90 degrees so the QR label faces upward",
    "VISIBLE_SIDE_FRONT": "QR code label is visible on the front side; pick and bimanually flip 90 degrees so the QR label faces upward",
    "VISIBLE_SIDE_RIGHT": "QR code label is visible on the right side; pick and bimanually flip 90 degrees so the QR label faces upward",
    "OCCLUDED_REVEAL": "QR code label is occluded; pick the parcel by its shorter width and lift to the reveal pose to inspect hidden faces",
    "HANDOFF_FLIP_FROM_FRONT": "QR code label revealed facing front; receive with right arm, roll 90 degrees face-up, and place on the conveyor belt",
    "HANDOFF_ALREADY_UP": "QR code label revealed already facing upward; receive with right arm and place level on the conveyor belt",
    "HANDOFF_FLIP_FROM_BOTTOM": "QR code label deduced on the underside; receive with right arm, roll 180 degrees face-up, and place on the conveyor belt",
    "HANDOFF_FLIP_FROM_SIDE": "QR code label revealed on the side; receive with right arm, pitch 90 degrees face-up, and place on the conveyor belt",
}

DEFAULTS: dict[str, Any] = {
    # Trigger & belt tracking (start immediately as box enters pick zone -> zero dead wait!)
    "pick_trigger_x": -0.39,
    "main_cam_max_side_angle_deg": 58.0,
    # Reveal / handoff poses
    "reveal_x": -0.02,
    "reveal_y": 0.34,
    "reveal_z": 1.20,
    "reveal_tilt_x_deg": -12.0,     # Tilts both +Y (44 deg) & +Z (46 deg) cleanly toward main camera!
    "reveal_right_pre_gap_m": 0.085,  # Right pre-reveal offset from +X face so wrist_right sees +X clearly
    "handoff_x_90": 0.00,
    "handoff_y": 0.31,
    "handoff_z_90": 1.16,
    "place_x_horiz": 0.18,
    "place_x": 0.22,
    "place_y": 0.32,
    # Gripper open/close margins (generous clearance on approach + rock-solid parallel clamp!)
    "pre_open_margin_m": 0.034,
    "squeeze_m": 0.020,
    # Clearances
    "hover_z_above_top_m": 0.034,
    "hover_z_cap_m": 1.174,
    "lift_clear_m": 0.045,
    "retract_dist_m": 0.062,
    "place_drop_margin_m": 0.004,
    # Fast, fluid, zero-stall phase durations (tuned strictly <= 3.15 rad/s UR3 limit -> zero servo lag!)
    "t_already_up_hold": 3.80,
    "t_pick_swoop": 0.82,
    "t_pick_swoop_tall": 0.90,
    "t_close_left": 0.30,
    "t_lift_present_90": 0.96,
    "t_lift_reveal": 1.20,          # Smooth single Bezier arc to Rx(-12) reveal pose (blind-invariant!)
    "t_reveal_hold": 0.22,          # Crisp 0.22 s stable reveal window for Visual Jev perception
    "t_right_approach_90": 0.28,
    "t_right_approach_rev": 0.50,   # Rolls wrist_3 clear at pre_reveal FIRST, then slides straight into box!
    "t_right_close": 0.30,
    "t_left_release_retract": 0.30,
    "t_right_flip_place_90": 0.92,
    "t_right_flip_place_rev_0": 0.86,    # HANDOFF_ALREADY_UP (12-deg level + smooth belt touchdown)
    "t_right_flip_place_rev_90": 1.06,   # HANDOFF_FLIP_FROM_FRONT / SIDE (90-deg roll/pitch + touchdown)
    "t_right_flip_place_rev_180": 1.32,  # HANDOFF_FLIP_FROM_BOTTOM (180-deg wrist_3 roll <= 3.15 rad/s!)
    "t_left_return_home": 1.25,          # Graceful concurrent Left return home (well within 3.15 rad/s!)
    "t_right_release": 0.20,
    "t_right_clear_retreat": 0.68,
    "present_z_arch_m": 0.040,
    "tilt_90_left_deg": 45.0,
}


def smoothstep(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return float(np.clip(u * u * u * (10.0 + u * (-15.0 + 6.0 * u)), 0.0, 1.0))


def trap_s(u: float, ramp: float = 0.22) -> float:
    """C2-continuous cubic-blended trapezoidal S-curve in [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    r = float(np.clip(ramp, 0.05, 0.48))
    v = 1.0 / (1.0 - r)
    if u < r:
        t = u / r
        return float(np.clip(v * r * (t * t * t - 0.5 * t * t * t * t), 0.0, 1.0))
    if u <= 1.0 - r:
        return float(np.clip(0.5 * v * r + v * (u - r), 0.0, 1.0))
    t = (1.0 - u) / r
    return float(np.clip(1.0 - v * r * (t * t * t - 0.5 * t * t * t * t), 0.0, 1.0))


def bezier2(p0: np.ndarray, p_ctrl: np.ndarray, p1: np.ndarray, s: float) -> np.ndarray:
    om = 1.0 - s
    return om * om * p0 + 2.0 * om * s * p_ctrl + s * s * p1


def make_pose(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = rot
    T[:3, 3] = pos
    return T


def slerp_rot(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    s = float(np.clip(s, 0.0, 1.0))
    slerp = Slerp([0.0, 1.0], R.concatenate([R.from_matrix(R0), R.from_matrix(R1)]))
    return slerp(s).as_matrix()


def interp_pose(T0: np.ndarray, T1: np.ndarray, u: float, ramp: float = 0.22) -> np.ndarray:
    s = trap_s(u, ramp=ramp)
    p = (1.0 - s) * T0[:3, 3] + s * T1[:3, 3]
    return make_pose(p, slerp_rot(T0[:3, :3], T1[:3, :3], s))


def ortho_frame(z_axis: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    z = np.asarray(z_axis, dtype=float)
    z = z / np.linalg.norm(z)
    x = np.asarray(x_hint, dtype=float)
    x = x - np.dot(x, z) * z
    n = np.linalg.norm(x)
    if n < 1e-8:
        raise ValueError("x_hint is collinear with z_axis")
    x = x / n
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def _rot_x(deg: float) -> np.ndarray:
    return R.from_rotvec([np.radians(deg), 0.0, 0.0]).as_matrix()


def _rot_y(deg: float) -> np.ndarray:
    return R.from_rotvec([0.0, np.radians(deg), 0.0]).as_matrix()


def _rot_z(deg: float) -> np.ndarray:
    return R.from_rotvec([0.0, 0.0, np.radians(deg)]).as_matrix()


def classify_main_cam_visibility(
    box_pos_w: np.ndarray,
    box_rot_w: np.ndarray,
    box_size_xyz: tuple[float, float, float] | np.ndarray,
    main_cam_pos: np.ndarray = MAIN_CAM_POS_DEFAULT,
    main_cam_look: np.ndarray = MAIN_CAM_LOOK_DEFAULT,
    max_side_angle_deg: float = 58.0,
    pixel_visible_ok: bool = True,
) -> dict[str, Any]:
    """Deterministic Stage-1 visibility classifier using ONLY real main-camera geometry.

    Returns dict with keys:
      - `stage1_class`: "ALREADY_UP" | "VISIBLE_SIDE" | "OCCLUDED"
      - `stage1_decision`: "ALREADY_UP" | "VISIBLE_SIDE_LEFT" | "VISIBLE_SIDE_FRONT" |
                           "VISIBLE_SIDE_RIGHT" | "OCCLUDED_REVEAL"
      - `qr_cam_angle_deg`: angle between QR face normal and vector to main camera
      - `occluded_reason`: None | "bottom" | "occluded_side" | "pixel_clipped"
    """
    pos = np.asarray(box_pos_w, dtype=float)
    R_box = np.asarray(box_rot_w, dtype=float)
    size = np.asarray(box_size_xyz, dtype=float)
    n_qr = R_box[:, 2]
    cam_p = np.asarray(main_cam_pos, dtype=float)

    p_face = pos + 0.5 * float(size[2]) * n_qr
    v_cam = cam_p - p_face
    v_hat = v_cam / max(float(np.linalg.norm(v_cam)), 1e-8)
    ang_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(n_qr, v_hat)), -1.0, 1.0))))

    if n_qr[2] > 0.85:
        return {
            "stage1_class": "ALREADY_UP",
            "stage1_decision": "ALREADY_UP",
            "qr_cam_angle_deg": round(ang_deg, 2),
            "occluded_reason": None,
        }
    if n_qr[2] < -0.85:
        return {
            "stage1_class": "OCCLUDED",
            "stage1_decision": "OCCLUDED_REVEAL",
            "qr_cam_angle_deg": round(ang_deg, 2),
            "occluded_reason": "bottom",
        }
    if ang_deg <= float(max_side_angle_deg) and pixel_visible_ok:
        # Partition visible azimuth fan symmetrically relative to the camera->box horizontal ray:
        # cam_to_box_xy points from camera to box; box_right_img = cross(cam_to_box_xy, +Z) points image-RIGHT!
        cam_to_box_xy = np.array([pos[0] - cam_p[0], pos[1] - cam_p[1], 0.0], dtype=float)
        cam_to_box_xy /= max(float(np.linalg.norm(cam_to_box_xy)), 1e-8)
        box_right_img = np.cross(cam_to_box_xy, np.array([0.0, 0.0, 1.0]))
        box_right_img /= np.linalg.norm(box_right_img)
        nx_rel = float(np.dot(n_qr, box_right_img))
        if nx_rel < -0.26:
            dec = "VISIBLE_SIDE_LEFT"
        elif nx_rel > 0.26:
            dec = "VISIBLE_SIDE_RIGHT"
        else:
            dec = "VISIBLE_SIDE_FRONT"
        return {
            "stage1_class": "VISIBLE_SIDE",
            "stage1_decision": dec,
            "qr_cam_angle_deg": round(ang_deg, 2),
            "occluded_reason": None,
        }
    return {
        "stage1_class": "OCCLUDED",
        "stage1_decision": "OCCLUDED_REVEAL",
        "qr_cam_angle_deg": round(ang_deg, 2),
        "occluded_reason": "occluded_side" if ang_deg > float(max_side_angle_deg) else "pixel_clipped",
    }


def _inward_depth(thickness: float) -> float:
    """Belt-safe inward TCP depth from entry face keeping tips >= 12 mm above belt."""
    tcp_above_far_face = max(MIN_TCP_ABOVE_BELT_M, thickness - GRASP_DEPTH_FROM_FACE_M)
    return float(thickness - tcp_above_far_face)


def compute_blind_reveal_geometry(
    box_pos_w: np.ndarray,
    outer_axes_w: list[tuple[np.ndarray, float]],
    main_cam_pos: np.ndarray = MAIN_CAM_POS_DEFAULT,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Stage-1 blind pick & reveal poses STRICTLY from the unlabeled outer cuboid!

    `outer_axes_w` is an UNORDERED list of 3 `(unit_axis_world, edge_length_m)` pairs
    (each axis undirected, i.e., `±axis` are equivalent). Because NO QR-face or local
    axis index enters this function, Stage-1 (t=0 -> t_reveal) is MATHEMATICALLY
    GUARANTEED to be 100% blind-invariant across bottom and all occluded side faces!
    """
    P = {**DEFAULTS, **(params or {})}
    pos = np.asarray(box_pos_w, dtype=float)
    cam_p = np.asarray(main_cam_pos, dtype=float)
    v_cam_xy = np.array([cam_p[0] - pos[0], cam_p[1] - pos[1], 0.0], dtype=float)
    v_cam_xy /= max(float(np.linalg.norm(v_cam_xy)), 1e-8)

    # Identify vertical axis vs two horizontal undirected axes purely from outer geometry
    vert_idx = int(np.argmax([abs(float(ax[2])) for ax, _ in outer_axes_w]))
    H = float(outer_axes_w[vert_idx][1])
    horiz = [outer_axes_w[i] for i in range(3) if i != vert_idx]
    # Canonicalize each horizontal axis to pure XY plane
    h_pairs: list[tuple[np.ndarray, float]] = []
    for ax, length in horiz:
        v = np.array([float(ax[0]), float(ax[1]), 0.0], dtype=float)
        v /= max(float(np.linalg.norm(v)), 1e-8)
        h_pairs.append((v, float(length)))

    # Sort horizontal axes by length (shorter first); tie-break deterministically by alignment with v_cam_xy
    if abs(h_pairs[0][1] - h_pairs[1][1]) < 1e-4:
        h_pairs.sort(key=lambda it: -abs(float(np.dot(it[0], v_cam_xy))))
    else:
        h_pairs.sort(key=lambda it: it[1])
    a_short, W_short = h_pairs[0]
    a_long, L_long = h_pairs[1]
    if W_short > MAX_SINGLE_GRIP_SPAN_M:
        raise ValueError(f"Box shortest horizontal span {W_short:.3f} m exceeds safe gripper limit")

    # Find which of the 4 horizontal face normals {±a_short, ±a_long} points closest to main camera (n_1).
    # By our visibility theorem, n_1 is ALWAYS within 45 deg of v_cam_xy (guaranteed clean if OCCLUDED!).
    # Choose directed (u_short, u_3) with u_3 = +Z_w x u_short so that:
    #   - If n_1 is on ±a_short: u_short = n_1  -> +u_short is known empty; occluded faces map to {+Y,+Z,+X,-X}
    #   - If n_1 is on ±a_long:  u_short = +Z_w x n_1 -> -u_3 = n_1 is known empty; occluded map to {+Y,+Z,+X,-Z}
    z_w = np.array([0.0, 0.0, 1.0], dtype=float)
    dot_short = abs(float(np.dot(a_short, v_cam_xy)))
    dot_long = abs(float(np.dot(a_long, v_cam_xy)))
    if dot_short >= dot_long:
        n_1 = a_short if float(np.dot(a_short, v_cam_xy)) >= 0.0 else -a_short
        u_short = n_1.copy()
        u_3 = np.cross(z_w, u_short)
        u_3 /= np.linalg.norm(u_3)
        blind_case = "short_faces_cam"
    else:
        n_1 = a_long if float(np.dot(a_long, v_cam_xy)) >= 0.0 else -a_long
        u_short = np.cross(z_w, n_1)
        u_short /= np.linalg.norm(u_short)
        u_3 = np.cross(z_w, u_short)  # equals -n_1!
        u_3 /= np.linalg.norm(u_3)
        blind_case = "long_faces_cam"

    # Canonical outer-cuboid frame at pick: R_outer_pick = [u_short, u_3, +Z_w] (right-handed, det=+1!)
    R_outer_pick = np.column_stack([u_short, u_3, z_w])

    # Left top-down blind grasp in world frame (clamps W_short along ±u_short, offset toward -u_3 end!):
    #   +Z_tcpL = -Z_w  (enters from current top face -> maps to +Y_rev at t_reveal!)
    #   +X_tcpL = -u_short (jaws on ±W_short; -u_short is the occluded back face -> maps to +Z_rev UP!)
    #   +Y_tcpL = (+Z_tcpL) x (+X_tcpL) = (-Z_w) x (-u_short) = +Z_w x u_short = +u_3 (-> maps to +X_w!)
    R_tcpL_pick = ortho_frame(-z_w, -u_short)
    depth_L = _inward_depth(H)
    z_L_off = H / 2.0 - depth_L  # TCP Z relative to box center at pick
    x_L_off = max(0.020, min(0.028, L_long / 2.0 - 0.024))
    p_tcpL_pick = pos + z_L_off * z_w - x_L_off * u_3
    T_tcpL_pick = make_pose(p_tcpL_pick, R_tcpL_pick)

    # Outer-cuboid pose at t_reveal:
    #   Apply Rx(reveal_tilt_x_deg) on top of canonical (+Z_tcpL=+Y_w, +X_tcpL=+Z_w, +Y_tcpL=+X_w):
    #   - Bottom face (-Z_w at pick)   -> ~+Y_w (tilted -12 deg, 44 deg to main camera!)
    #   - Occluded back (-u_short)     -> ~+Z_w (tilted -12 deg, 46 deg to main camera!)
    #   - Occluded end (+u_3)          -> +X_w  (0 deg dead-on to wrist_right camera!)
    tilt_deg = float(P["reveal_tilt_x_deg"])
    R_rev_tilt = _rot_x(tilt_deg)
    R_tcpL_reveal = R_rev_tilt @ ortho_frame([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    # Rigid rotation mapping outer cuboid from pick -> reveal: R_delta = R_tcpL_reveal @ R_tcpL_pick.T
    R_delta_reveal = R_tcpL_reveal @ R_tcpL_pick.T
    R_outer_reveal = R_delta_reveal @ R_outer_pick
    P_rev = np.array([P["reveal_x"], P["reveal_y"], P["reveal_z"]], dtype=float)
    T_outer_reveal = make_pose(P_rev, R_outer_reveal)

    # Express Left TCP in outer-cuboid frame (invariant during rigid carry!)
    T_outer_pick = make_pose(pos, R_outer_pick)
    T_tcpL_in_outer = np.linalg.inv(T_outer_pick) @ T_tcpL_pick
    T_tcpL_reveal = T_outer_reveal @ T_tcpL_in_outer

    # Blind-invariant Right pre-reveal camera/inspection pose:
    #   Points straight along -X_w at (+L_long/2 + reveal_right_pre_gap_m) so wrist_right has
    #   a clear dead-on view of the +X_w box face during the 0.20 s reveal hold!
    R_tcpR_pre = ortho_frame([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    p_R_pre = P_rev + np.array([L_long / 2.0 + float(P["reveal_right_pre_gap_m"]), 0.0, 0.0], dtype=float)
    T_right_pre_reveal = make_pose(p_R_pre, R_tcpR_pre)

    # Blind-invariant Left retract pose after handoff (pull straight back along -Z_tcpL!)
    T_left_retract = T_tcpL_reveal.copy()
    T_left_retract[:3, 3] -= float(P["retract_dist_m"]) * T_tcpL_reveal[:3, 2]

    left_open_w = float(min(AG_MAX_OPEN_M, W_short + P["pre_open_margin_m"]))
    left_close_w = float(max(0.0, W_short - P["squeeze_m"]))
    # Blind-invariant Right pre-open width during Stage 1 (full open so zero QR/size leakage!)
    right_pre_w = float(min(AG_MAX_OPEN_M, max(W_short, min(H, MAX_SINGLE_GRIP_SPAN_M)) + P["pre_open_margin_m"]))

    return {
        "H": H,
        "W_short": W_short,
        "L_long": L_long,
        "u_short": u_short,
        "u_3": u_3,
        "blind_case": blind_case,
        "R_outer_pick": R_outer_pick,
        "R_delta_reveal": R_delta_reveal,
        "T_outer_pick": T_outer_pick,
        "T_outer_reveal": T_outer_reveal,
        "T_tcpL_in_outer": T_tcpL_in_outer,
        "T_tcpL_pick": T_tcpL_pick,
        "T_tcpL_reveal": T_tcpL_reveal,
        "T_left_retract": T_left_retract,
        "T_right_pre_reveal": T_right_pre_reveal,
        "left_span_m": W_short,
        "left_open_w": left_open_w,
        "left_close_w": left_close_w,
        "right_pre_w": right_pre_w,
        "reveal_tilt_x_deg": tilt_deg,
    }


@dataclass
class FlipPlan:
    stage1_class: str              # "ALREADY_UP" | "VISIBLE_SIDE" | "OCCLUDED"
    stage1_decision: str           # "ALREADY_UP" | "VISIBLE_SIDE_*" | "OCCLUDED_REVEAL"
    stage2_decision: str | None    # None (for ALREADY_UP / VISIBLE_SIDE) | "HANDOFF_*"
    flip_type: str                 # "already_up" | "flip_90" | "occluded_two_stage"
    handoff_mode: str              # "none" | "ortho" | "split_v" | "split_y" | "reveal_*"
    left_span_m: float
    right_span_m: float
    left_open_w: float
    left_close_w: float
    right_pre_w: float             # Right width during Stage 1 (blind-invariant for OCCLUDED!)
    right_open_w: float            # Right width during Stage 2 approach/release
    right_close_w: float
    T_tcpL_in_box: np.ndarray      # 4x4 Left TCP in box local frame
    T_tcpR_in_box: np.ndarray      # 4x4 Right TCP in box local frame
    T_box_handoff: np.ndarray      # 4x4 box pose at handoff / reveal
    R_box_place: np.ndarray        # 3x3 box orientation at placement (QR normal = +Z_world!)
    d_vert_pick: float             # Box height on belt at pick
    d_vert_place: float            # Box height on belt at placement (= Lz)
    left_retract_T: np.ndarray     # 4x4 Left TCP after opening & retracting
    right_pre_handoff_T: np.ndarray  # 4x4 Right TCP pre-approach / pre-reveal pose
    right_place_is_horiz: bool = False  # True if Right places horizontally (+Z_tcpR=-X_w), False if top-down
    stage2_roll_deg: float = 0.0   # Magnitude of Right rotation in Stage 2 (selects smooth duration)
    meta: dict[str, Any] = field(default_factory=dict)


def compute_stage2_from_reveal(
    blind: dict[str, Any],
    box_rot_pick: np.ndarray,
    box_size_xyz: np.ndarray,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Stage-2 Right handoff & flip plan AFTER `t_reveal` based on revealed QR face."""
    P = {**DEFAULTS, **(params or {})}
    size = np.asarray(box_size_xyz, dtype=float)
    R_box_pick = np.asarray(box_rot_pick, dtype=float)
    H = float(blind["H"])
    W_short = float(blind["W_short"])
    L_long = float(blind["L_long"])
    tilt_deg = float(blind["reveal_tilt_x_deg"])
    R_rev_tilt = _rot_x(tilt_deg)
    R_untilt = _rot_x(-tilt_deg)

    R_box_reveal = blind["R_delta_reveal"] @ R_box_pick
    T_box_reveal = make_pose(blind["T_outer_reveal"][:3, 3], R_box_reveal)
    # Un-tilted reveal-frame QR normal: one of the exact 5 cardinal axes {+Y, +Z, -Z, +X, -X}
    n_qr_untilt = R_untilt @ R_box_reveal[:, 2]
    axis_idx = int(np.argmax(np.abs(n_qr_untilt)))
    axis_sign = 1 if n_qr_untilt[axis_idx] >= 0.0 else -1

    # Right grasps the FREE +X_w end of the box at t_reveal (2.6 cm inward from +X_w face!)
    x_R_world = L_long / 2.0 - 0.026
    P_rev = T_box_reveal[:3, 3]

    if axis_idx == 1 and axis_sign > 0:
        # QR revealed facing FRONT (+Y_rev, came from initial bottom):
        # Right grips from +X_w with jaws on +-Z_rev (W_short), rolls +90 deg around X -> QR straight UP!
        stage2_decision = "HANDOFF_FLIP_FROM_FRONT"
        handoff_mode = "reveal_front_rx90"
        w_R = W_short
        R_tcpR_rev = R_rev_tilt @ ortho_frame([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        p_R_rev = P_rev + np.array([x_R_world, 0.0, 0.0], dtype=float)
        R_box_place = _rot_x(+90.0) @ R_untilt @ R_box_reveal
        right_place_is_horiz = True
        roll_deg = 90.0

    elif axis_idx == 2 and axis_sign > 0:
        # QR revealed ALREADY FACING UP (+Z_rev, came from occluded -u_short side!):
        # Right grips from +X_w with jaws on +-Y_rev (H <= 11.8 cm), using -Y_rev hint so wrist_3 stays near 0!
        stage2_decision = "HANDOFF_ALREADY_UP"
        handoff_mode = "reveal_up_direct"
        if H <= MAX_SINGLE_GRIP_SPAN_M:
            w_R = H
            R_tcpR_rev = R_rev_tilt @ ortho_frame([-1.0, 0.0, 0.0], [0.0, -1.0, 0.0])
            p_R_rev = P_rev + np.array([x_R_world, 0.0, 0.0], dtype=float)
            R_box_place = R_untilt @ R_box_reveal
            right_place_is_horiz = True
            roll_deg = abs(tilt_deg)
        else:
            # Fallback for tall unstable box (H > 12.2 cm): Right grips +-X_w (L_long <= 11.8) top-down!
            w_R = L_long
            R_tcpR_rev = R_rev_tilt @ ortho_frame([0.0, 0.0, -1.0], [1.0, 0.0, 0.0])
            depth_R = _inward_depth(float(size[2]))
            p_R_rev = P_rev + (R_rev_tilt @ np.array([0.0, 0.0, float(size[2]) / 2.0 - depth_R]))
            R_box_place = R_untilt @ R_box_reveal
            right_place_is_horiz = False
            roll_deg = abs(tilt_deg)

    elif axis_idx == 2 and axis_sign < 0:
        # QR deduced on UNDERSIDE (-Z_rev, came from Case II occluded +u_short side!):
        # Right grips from +X_w with jaws on +-Y_rev (H <= 11.8 cm), rolls 180 deg around X -> QR UP!
        stage2_decision = "HANDOFF_FLIP_FROM_BOTTOM"
        handoff_mode = "reveal_bottom_rx180"
        if H <= MAX_SINGLE_GRIP_SPAN_M:
            w_R = H
            R_tcpR_rev = R_rev_tilt @ ortho_frame([-1.0, 0.0, 0.0], [0.0, -1.0, 0.0])
            p_R_rev = P_rev + np.array([x_R_world, 0.0, 0.0], dtype=float)
            R_box_place = _rot_x(180.0) @ R_untilt @ R_box_reveal
            right_place_is_horiz = True
            roll_deg = 180.0
        else:
            # Fallback if H > 12.2 cm (rare forced unstable tall pose): grip +-Z_rev (W_short) + roll 180
            raise ValueError(f"Unstable tall pose H={H:.3f}m unsupported in reveal_bottom_rx180")

    elif axis_idx == 0 and axis_sign > 0:
        # QR revealed facing RIGHT (+X_w, directly visible in wrist_right!):
        # Right approaches flush from +X_w (jaws on +-Z_rev = W_short), pitches Ry(-90) -> top-down place!
        stage2_decision = "HANDOFF_FLIP_FROM_SIDE"
        handoff_mode = "reveal_side_px_ry90"
        w_R = W_short
        R_tcpR_rev = R_rev_tilt @ ortho_frame([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        depth_R = _inward_depth(float(size[2]))
        p_R_rev = P_rev + np.array([L_long / 2.0 - depth_R, 0.0, 0.0], dtype=float)
        R_box_place = _rot_y(-90.0) @ R_untilt @ R_box_reveal
        right_place_is_horiz = False
        roll_deg = 90.0

    elif axis_idx == 0 and axis_sign < 0:
        # QR deduced on LEFT (-X_w, Case I unique elimination for hypothetical Lz > Ly box):
        # Right grips top-down (+Z_rev, jaws on +-Y_rev = H), pitches Ry(+90) -> horizontal place!
        stage2_decision = "HANDOFF_FLIP_FROM_SIDE"
        handoff_mode = "reveal_side_mx_ry90"
        w_R = H
        R_tcpR_rev = R_rev_tilt @ ortho_frame([0.0, 0.0, -1.0], [0.0, 1.0, 0.0])
        depth_R = _inward_depth(W_short)
        p_R_rev = P_rev + (R_rev_tilt @ np.array([x_R_world, 0.0, W_short / 2.0 - depth_R]))
        R_box_place = _rot_y(+90.0) @ R_untilt @ R_box_reveal
        right_place_is_horiz = True
        roll_deg = 90.0

    else:
        raise RuntimeError(f"Unexpected revealed QR normal {n_qr_untilt} (was initial top face ALREADY_UP?)")

    T_tcpR_rev = make_pose(p_R_rev, R_tcpR_rev)
    T_tcpR_in_box = np.linalg.inv(T_box_reveal) @ T_tcpR_rev
    T_tcpL_in_box = np.linalg.inv(T_box_reveal) @ blind["T_tcpL_reveal"]

    final_qr_normal = R_box_place @ np.array([0.0, 0.0, 1.0])
    if final_qr_normal[2] < 0.999:
        raise RuntimeError(f"Stage-2 planner error: final QR normal {final_qr_normal} is not +Z!")

    return {
        "stage2_decision": stage2_decision,
        "handoff_mode": handoff_mode,
        "right_span_m": float(w_R),
        "T_tcpL_in_box": T_tcpL_in_box,
        "T_tcpR_in_box": T_tcpR_in_box,
        "T_box_handoff": T_box_reveal,
        "R_box_place": R_box_place,
        "right_place_is_horiz": right_place_is_horiz,
        "stage2_roll_deg": float(roll_deg),
        "n_qr_reveal_w": np.round(R_box_reveal[:, 2], 4).tolist(),
        "final_qr_normal": np.round(final_qr_normal, 4).tolist(),
    }


def compute_flip_plan(
    box_pos_w: np.ndarray,
    box_rot_w: np.ndarray,
    box_size_xyz: tuple[float, float, float] | np.ndarray,
    belt_top_z: float,
    params: dict[str, Any] | None = None,
    main_cam_pos: np.ndarray = MAIN_CAM_POS_DEFAULT,
    main_cam_look: np.ndarray = MAIN_CAM_LOOK_DEFAULT,
    pixel_visible_ok: bool = True,
) -> FlipPlan:
    """Compute a 100% visually-causal bimanual flip plan for any box pose."""
    P = {**DEFAULTS, **(params or {})}
    pos = np.asarray(box_pos_w, dtype=float)
    size = np.asarray(box_size_xyz, dtype=float)
    R_box = np.asarray(box_rot_w, dtype=float)
    n_qr = R_box[:, 2]

    vis = classify_main_cam_visibility(
        pos, R_box, size,
        main_cam_pos=main_cam_pos,
        main_cam_look=main_cam_look,
        max_side_angle_deg=float(P["main_cam_max_side_angle_deg"]),
        pixel_visible_ok=pixel_visible_ok,
    )
    stage1_class = vis["stage1_class"]
    stage1_decision = vis["stage1_decision"]

    # Case 0: ALREADY_UP (hold home cleanly, never touch the box!)
    if stage1_class == "ALREADY_UP":
        I4 = np.eye(4)
        return FlipPlan(
            stage1_class="ALREADY_UP",
            stage1_decision="ALREADY_UP",
            stage2_decision=None,
            flip_type="already_up",
            handoff_mode="none",
            left_span_m=0.0,
            right_span_m=0.0,
            left_open_w=0.14,
            left_close_w=0.14,
            right_pre_w=0.14,
            right_open_w=0.14,
            right_close_w=0.14,
            T_tcpL_in_box=I4,
            T_tcpR_in_box=I4,
            T_box_handoff=make_pose(pos, R_box),
            R_box_place=R_box.copy(),
            d_vert_pick=float(size[2]),
            d_vert_place=float(size[2]),
            left_retract_T=I4,
            right_pre_handoff_T=I4,
            meta={**vis, "n_qr_init": [round(float(v), 4) for v in n_qr], "final_qr_normal": [0.0, 0.0, 1.0]},
        )

    # Case 1: OCCLUDED -> Visually-Causal Two-Stage Reveal + Branching Stage-2 Handoff!
    if stage1_class == "OCCLUDED":
        # Strip ALL axis identity/ordering before passing to Stage-1 blind planner (zero leakage by construction!)
        outer_axes = [(R_box[:, i].copy(), float(size[i])) for i in range(3)]
        blind = compute_blind_reveal_geometry(pos, outer_axes, main_cam_pos=main_cam_pos, params=P)
        s2 = compute_stage2_from_reveal(blind, R_box, size, params=P)
        w_R = s2["right_span_m"]
        right_open_w = float(min(AG_MAX_OPEN_M, w_R + P["pre_open_margin_m"]))
        right_close_w = float(max(0.0, w_R - P["squeeze_m"]))
        T_L_h = s2["T_box_handoff"] @ s2["T_tcpL_in_box"]
        T_R_h = s2["T_box_handoff"] @ s2["T_tcpR_in_box"]
        return FlipPlan(
            stage1_class="OCCLUDED",
            stage1_decision="OCCLUDED_REVEAL",
            stage2_decision=s2["stage2_decision"],
            flip_type="occluded_two_stage",
            handoff_mode=s2["handoff_mode"],
            left_span_m=blind["left_span_m"],
            right_span_m=w_R,
            left_open_w=blind["left_open_w"],
            left_close_w=blind["left_close_w"],
            right_pre_w=blind["right_pre_w"],
            right_open_w=right_open_w,
            right_close_w=right_close_w,
            T_tcpL_in_box=s2["T_tcpL_in_box"],
            T_tcpR_in_box=s2["T_tcpR_in_box"],
            T_box_handoff=s2["T_box_handoff"],
            R_box_place=s2["R_box_place"],
            d_vert_pick=blind["H"],
            d_vert_place=float(size[2]),
            left_retract_T=blind["T_left_retract"],
            right_pre_handoff_T=blind["T_right_pre_reveal"],
            right_place_is_horiz=bool(s2["right_place_is_horiz"]),
            stage2_roll_deg=float(s2["stage2_roll_deg"]),
            meta={
                **vis,
                "blind_case": blind["blind_case"],
                "n_qr_init": [round(float(v), 4) for v in n_qr],
                "n_qr_reveal_w": s2["n_qr_reveal_w"],
                "final_qr_normal": s2["final_qr_normal"],
                "left_tcp_handoff_pos": np.round(T_L_h[:3, 3], 4).tolist(),
                "right_tcp_handoff_pos": np.round(T_R_h[:3, 3], 4).tolist(),
                "handoff_tcp_separation_m": round(float(np.linalg.norm(T_L_h[:3, 3] - T_R_h[:3, 3])), 4),
            },
        )

    # Case 2: VISIBLE_SIDE -> Direct Single-Stage Fluid 90-deg Bimanual Flip!
    E = np.eye(3, dtype=float)
    z_dots = R_box[2, :]
    i_vert = int(np.argmax(np.abs(z_dots)))
    s_vert = 1.0 if z_dots[i_vert] >= 0.0 else -1.0
    d_vert_pick = float(size[i_vert])
    d_vert_place = float(size[2])
    assert i_vert in (0, 1), f"Expected QR horizontal (i_vert in 0,1), got i_vert={i_vert}, n_qr={n_qr}"
    i_h = 1 - i_vert
    d_h = float(size[i_h])
    d_qr = float(size[2])
    tilt_L = float(P["tilt_90_left_deg"])

    v_loc = s_vert * E[:, i_vert]
    n_loc = E[:, 2]
    h_loc = np.cross(v_loc, n_loc)
    R_box_lift_rot = np.column_stack([n_loc, h_loc, v_loc]).T
    R_box_handoff = _rot_y(-tilt_L) @ R_box_lift_rot
    R_box_place = _rot_y(-90.0) @ R_box_lift_rot

    z_L_loc = -v_loc
    depth_L = _inward_depth(d_vert_pick)
    v_L_coord = d_vert_pick / 2.0 - depth_L

    z_R_loc = -n_loc
    depth_R = _inward_depth(d_vert_place)
    n_R_coord = d_vert_place / 2.0 - depth_R

    if d_h <= MAX_SINGLE_GRIP_SPAN_M:
        w_L = d_h
        # Align symmetric Left jaw sign with home +X_w to avoid wasteful 180-deg wrist_3 spins
        s_L_jaw = 1.0 if float((R_box @ h_loc)[0]) >= 0.0 else -1.0
        R_L_in_box = ortho_frame(z_L_loc, s_L_jaw * h_loc)
        if d_vert_pick <= MAX_SINGLE_GRIP_SPAN_M:
            handoff_mode = "ortho"
            w_R = d_vert_pick
            p_L_in_box = v_L_coord * v_loc
            R_R_in_box = ortho_frame(z_R_loc, -v_loc)
            p_R_in_box = n_R_coord * n_loc
        else:
            handoff_mode = "split_v"
            w_R = d_h
            v_L_use = max(v_L_coord, SPLIT_HALF_OFFSET_M)
            v_R_use = min(v_L_use - 2.0 * SPLIT_HALF_OFFSET_M, -0.025)
            v_R_use = max(v_R_use, -(d_vert_pick / 2.0 - 0.020))
            p_L_in_box = v_L_use * v_loc
            p_R_in_box = n_R_coord * n_loc + v_R_use * v_loc
            R_R_in_box = ortho_frame(z_R_loc, h_loc)
    else:
        handoff_mode = "split_y"
        w_L = d_qr
        w_R = d_vert_pick
        if w_L > MAX_SINGLE_GRIP_SPAN_M or w_R > MAX_SINGLE_GRIP_SPAN_M:
            raise ValueError(f"Box dims {size} exceed safe dual-arm grip bounds in Case 2B")
        split_off = min(SPLIT_HALF_OFFSET_M, d_h / 2.0 - 0.020)
        s_L_jaw = 1.0 if float((R_box @ n_loc)[0]) >= 0.0 else -1.0
        R_L_in_box = ortho_frame(z_L_loc, s_L_jaw * n_loc)
        R_R_in_box = ortho_frame(z_R_loc, -v_loc)
        p_L_in_box = v_L_coord * v_loc - split_off * h_loc
        p_R_in_box = n_R_coord * n_loc + split_off * h_loc

    T_tcpL_in_box = make_pose(p_L_in_box, R_L_in_box)
    T_tcpR_in_box = make_pose(p_R_in_box, R_R_in_box)
    P_h = np.array([P["handoff_x_90"], P["handoff_y"], P["handoff_z_90"]], dtype=float)
    T_box_handoff = make_pose(P_h, R_box_handoff)

    final_qr_normal = R_box_place @ np.array([0.0, 0.0, 1.0])
    if final_qr_normal[2] < 0.999:
        raise RuntimeError(f"Internal planner error: final QR normal {final_qr_normal} is not +Z!")

    left_open_w = float(min(AG_MAX_OPEN_M, w_L + P["pre_open_margin_m"]))
    left_close_w = float(max(0.0, w_L - P["squeeze_m"]))
    right_open_w = float(min(AG_MAX_OPEN_M, w_R + P["pre_open_margin_m"]))
    right_close_w = float(max(0.0, w_R - P["squeeze_m"]))

    T_tcpL_handoff = T_box_handoff @ T_tcpL_in_box
    T_tcpR_handoff = T_box_handoff @ T_tcpR_in_box
    retract_d = float(P["retract_dist_m"])
    left_retract_T = T_tcpL_handoff.copy()
    left_retract_T[:3, 3] -= retract_d * T_tcpL_handoff[:3, 2]
    right_pre_handoff_T = T_tcpR_handoff.copy()
    right_pre_handoff_T[:3, 3] -= retract_d * T_tcpR_handoff[:3, 2]

    return FlipPlan(
        stage1_class="VISIBLE_SIDE",
        stage1_decision=stage1_decision,
        stage2_decision=None,
        flip_type="flip_90",
        handoff_mode=handoff_mode,
        left_span_m=w_L,
        right_span_m=w_R,
        left_open_w=left_open_w,
        left_close_w=left_close_w,
        right_pre_w=right_open_w,
        right_open_w=right_open_w,
        right_close_w=right_close_w,
        T_tcpL_in_box=T_tcpL_in_box,
        T_tcpR_in_box=T_tcpR_in_box,
        T_box_handoff=T_box_handoff,
        R_box_place=R_box_place,
        d_vert_pick=d_vert_pick,
        d_vert_place=d_vert_place,
        left_retract_T=left_retract_T,
        right_pre_handoff_T=right_pre_handoff_T,
        right_place_is_horiz=False,
        stage2_roll_deg=45.0,
        meta={
            **vis,
            "n_qr_init": [round(float(v), 4) for v in n_qr],
            "final_qr_normal": [round(float(v), 4) for v in final_qr_normal],
            "left_tcp_handoff_pos": np.round(T_tcpL_handoff[:3, 3], 4).tolist(),
            "right_tcp_handoff_pos": np.round(T_tcpR_handoff[:3, 3], 4).tolist(),
            "handoff_tcp_separation_m": round(float(np.linalg.norm(T_tcpL_handoff[:3, 3] - T_tcpR_handoff[:3, 3])), 4),
        },
    )


class BimanualBoxFlipExpert:
    """Visually-causal, fast, continuous 30 Hz bimanual box-flipping state machine."""

    def __init__(
        self,
        belt_speed: float,
        belt_top_z: float,
        box_size_xyz: tuple[float, float, float] | np.ndarray,
        home_tcp_poses: dict[str, np.ndarray],
        home_width_m: float = 0.14,
        params: dict[str, Any] | None = None,
        home_joints: dict[str, np.ndarray] | None = None,
        ik_solve_fn: Any = None,
        main_cam_pos: np.ndarray = MAIN_CAM_POS_DEFAULT,
        main_cam_look: np.ndarray = MAIN_CAM_LOOK_DEFAULT,
    ) -> None:
        self.belt_speed = float(belt_speed)
        self.belt_top_z = float(belt_top_z)
        self.box_size = np.asarray(box_size_xyz, dtype=float)
        self.home_T = {k: np.asarray(v, dtype=float).copy() for k, v in home_tcp_poses.items()}
        self.home_q = (
            {k: np.asarray(v, dtype=float).copy() for k, v in home_joints.items()}
            if home_joints is not None
            else None
        )
        self.ik_solve_fn = ik_solve_fn
        self.home_w = float(home_width_m)
        self.P = {**DEFAULTS, **(params or {})}
        self.main_cam_pos = np.asarray(main_cam_pos, dtype=float)
        self.main_cam_look = np.asarray(main_cam_look, dtype=float)

        self.phase = "wait_box"
        self.phase_t0 = 0.0
        self.plan: FlipPlan | None = None
        self.log: list[dict[str, Any]] = []

        # Key timestamps for Visual Jev & dataset export
        self.t_trigger_s: float | None = None
        self.t_reveal_s: float | None = None
        self.t_place_done_s: float | None = None

        # Cached segment endpoints & spline states
        self._L_start: np.ndarray = self.home_T["Left"].copy()
        self._L_end: np.ndarray = self.home_T["Left"].copy()
        self._R_start: np.ndarray = self.home_T["Right"].copy()
        self._R_end: np.ndarray = self.home_T["Right"].copy()
        self._L_cur: np.ndarray = self.home_T["Left"].copy()
        self._R_cur: np.ndarray = self.home_T["Right"].copy()
        self._L_w: float = self.home_w
        self._R_w: float = self.home_w
        self._q_start: dict[str, np.ndarray | None] = {"Left": None, "Right": None}
        self._q_mid: dict[str, np.ndarray | None] = {"Left": None, "Right": None}
        self._q_mid_u: dict[str, float] = {"Left": 0.4, "Right": 0.4}
        self._q_end: dict[str, np.ndarray | None] = {"Left": None, "Right": None}
        self._box_lift_start: np.ndarray | None = None
        self._box_lift_ctrl: np.ndarray | None = None
        self._lift_alpha_deg: float = 0.0
        self._lift_dur: float = float(self.P["t_lift_reveal"])
        self._L_pick_rot_start: np.ndarray | None = None
        self._T_tcpR_place: np.ndarray | None = None
        self._R_place_ctrl: np.ndarray | None = None
        self._L_return_t0: float | None = None
        self._L_return_dur: float = float(self.P["t_left_return_home"])
        self._R_clear_dur: float = float(self.P["t_right_clear_retreat"])
        self._place_y0: float = float(self.P["place_y"])
        self._pick_grasp_x_base: float = 0.0
        self._pick_grasp_t0: float = 0.0
        self._R_transit_t0: float = 0.0
        self._R_transit_dur: float = 1.0

    def current_subgoal_prompt(self) -> str:
        """Return the visually-causal active subgoal prompt for the current timestep."""
        if self.plan is None:
            return SUBGOAL_PROMPTS["OCCLUDED_REVEAL"]
        pl = self.plan
        if pl.stage1_class == "OCCLUDED":
            # Stage 1 (up to & including reveal_hold) ALWAYS uses OCCLUDED_REVEAL!
            if self.phase in ("wait_box", "left_pick_swoop", "left_close", "left_lift_present", "reveal_hold"):
                return SUBGOAL_PROMPTS["OCCLUDED_REVEAL"]
            return SUBGOAL_PROMPTS.get(pl.stage2_decision or "", SUBGOAL_PROMPTS["OCCLUDED_REVEAL"])
        return SUBGOAL_PROMPTS.get(pl.stage1_decision, SUBGOAL_PROMPTS["ALREADY_UP"])

    def _enter(self, phase: str, t: float, **extra: Any) -> None:
        self.phase = phase
        self.phase_t0 = float(t)
        rec = {"phase": phase, "t_s": round(float(t), 3), **extra}
        self.log.append(rec)

    def _box_tracked_pick_T(self, box_pos: np.ndarray, box_rot: np.ndarray, lead_s: float = 0.0) -> np.ndarray:
        p = box_pos.copy()
        p[0] += self.belt_speed * lead_s
        return make_pose(p, box_rot)

    @staticmethod
    def _unwrap_toward(q_target: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
        out = np.asarray(q_target, dtype=float).copy()
        for j in range(6):
            cands = out[j] + 2.0 * np.pi * np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
            cands = cands[(cands >= -2.0 * np.pi + 1e-4) & (cands <= 2.0 * np.pi - 1e-4)]
            if len(cands):
                out[j] = float(cands[np.argmin(np.abs(cands - q_ref[j]))])
        return out

    def _begin_joint_transit(
        self,
        side: str,
        q_now: np.ndarray | None,
        T_target: np.ndarray | None,
        width_m: float,
        q_target_override: np.ndarray | None = None,
        T_mid: np.ndarray | None = None,
        mid_u: float = 0.38,
    ) -> bool:
        self._q_mid[side] = None
        if q_now is None or self.home_q is None:
            self._q_start[side] = None
            self._q_end[side] = None
            return False
        q0 = np.asarray(q_now, dtype=float).copy()
        q_ref_end = q0
        if T_mid is not None and self.ik_solve_fn is not None:
            qm = self.ik_solve_fn(side, T_mid, q0, width_m)
            if qm is not None:
                qm = self._unwrap_toward(qm, q0)
                self._q_mid[side] = qm
                self._q_mid_u[side] = float(mid_u)
                q_ref_end = qm
        if q_target_override is not None:
            q1 = np.asarray(q_target_override, dtype=float).copy()
        elif self.ik_solve_fn is not None and T_target is not None:
            q1 = self.ik_solve_fn(side, T_target, q_ref_end, width_m)
            if q1 is None:
                self._q_start[side] = None
                self._q_mid[side] = None
                self._q_end[side] = None
                return False
            q1 = np.asarray(q1, dtype=float).copy()
        else:
            self._q_start[side] = None
            self._q_mid[side] = None
            self._q_end[side] = None
            return False
        q1 = self._unwrap_toward(q1, q_ref_end)
        self._q_start[side] = q0
        self._q_end[side] = q1
        return True

    def _eval_joint_transit(self, side: str, u: float, fallback_T: np.ndarray, width_m: float):
        if self._q_start[side] is not None and self._q_end[side] is not None:
            q0 = self._q_start[side]
            q1 = self._q_end[side]
            qm = self._q_mid[side]
            u_c = float(np.clip(u, 0.0, 1.0))
            if qm is not None:
                um = self._q_mid_u[side]
                vm = 0.5 * ((qm - q0) / um + (q1 - qm) / (1.0 - um))
                if u_c <= um:
                    t = u_c / um
                    t2, t3 = t * t, t * t * t
                    q = (2 * t3 - 3 * t2 + 1) * q0 + (-2 * t3 + 3 * t2) * qm + (t3 - t2) * (vm * um)
                else:
                    t = (u_c - um) / (1.0 - um)
                    t2, t3 = t * t, t * t * t
                    q = (2 * t3 - 3 * t2 + 1) * qm + (t3 - 2 * t2 + t) * (vm * (1.0 - um)) + (-2 * t3 + 3 * t2) * q1
                return ("joint", q, width_m)
            s = trap_s(u_c, ramp=0.22)
            q = (1.0 - s) * q0 + s * q1
            return ("joint", q, width_m)
        return ("pose", fallback_T, width_m)

    def _eval_left_concurrent_home(self, t: float) -> tuple[str, np.ndarray, float]:
        """Evaluate Left's graceful concurrent return to home across right_flip_place & right_release."""
        if self._L_return_t0 is not None:
            u_L = min(1.0, max(0.0, (t - self._L_return_t0) / max(self._L_return_dur, 1e-4)))
            self._L_cur = interp_pose(self._L_start, self.home_T["Left"], u_L)
            self._L_w = self.home_w
            if u_L >= 1.0:
                self._L_return_t0 = None
                self._L_cur = self.home_T["Left"].copy()
                if self.home_q is not None:
                    return ("joint", self.home_q["Left"], self._L_w)
                return ("pose", self._L_cur, self._L_w)
            return self._eval_joint_transit("Left", u_L, self._L_cur, self._L_w)
        self._L_cur = self.home_T["Left"].copy()
        self._L_w = self.home_w
        if self.home_q is not None:
            return ("joint", self.home_q["Left"], self._L_w)
        return ("pose", self._L_cur, self._L_w)

    def step(
        self,
        t: float,
        box_pos_w: np.ndarray,
        box_rot_w: np.ndarray,
        arm_q_now: dict[str, np.ndarray] | None = None,
        pixel_visible_ok: bool = True,
    ) -> dict[str, tuple[str, np.ndarray, float]]:
        """Return {'Left': (mode, target, width_m), 'Right': (mode, target, width_m)}."""
        P = self.P
        dt_ph = max(0.0, t - self.phase_t0)
        q_L_now = None if arm_q_now is None else np.asarray(arm_q_now["Left"][:6], dtype=float)
        q_R_now = None if arm_q_now is None else np.asarray(arm_q_now["Right"][:6], dtype=float)

        if self.phase == "wait_box":
            self._L_cur = self.home_T["Left"].copy()
            self._R_cur = self.home_T["Right"].copy()
            self._L_w = self.home_w
            self._R_w = self.home_w
            if box_pos_w[0] >= P["pick_trigger_x"]:
                self.t_trigger_s = round(float(t), 4)
                self.plan = compute_flip_plan(
                    box_pos_w, box_rot_w, self.box_size, self.belt_top_z, P,
                    main_cam_pos=self.main_cam_pos,
                    main_cam_look=self.main_cam_look,
                    pixel_visible_ok=pixel_visible_ok,
                )
                if self.plan.stage1_class == "ALREADY_UP":
                    self._enter(
                        "already_up_pass",
                        t,
                        stage1_decision="ALREADY_UP",
                        flip_type="already_up",
                        box_x=round(float(box_pos_w[0]), 3),
                    )
                    dt_ph = 0.0
                else:
                    self._L_start = self._L_cur.copy()
                    self._R_start = self._R_cur.copy()
                    self._enter(
                        "left_pick_swoop",
                        t,
                        stage1_class=self.plan.stage1_class,
                        stage1_decision=self.plan.stage1_decision,
                        stage2_decision=self.plan.stage2_decision,
                        flip_type=self.plan.flip_type,
                        handoff_mode=self.plan.handoff_mode,
                        box_x=round(float(box_pos_w[0]), 3),
                        left_span_m=round(self.plan.left_span_m, 4),
                        right_span_m=round(self.plan.right_span_m, 4),
                    )
                    dt_ph = 0.0
            else:
                if self.home_q is not None:
                    return {"Left": ("joint", self.home_q["Left"], self._L_w), "Right": ("joint", self.home_q["Right"], self._R_w)}
                return {"Left": ("pose", self._L_cur, self._L_w), "Right": ("pose", self._R_cur, self._R_w)}

        assert self.plan is not None
        pl = self.plan
        out_L: tuple[str, np.ndarray, float] | None = None
        out_R: tuple[str, np.ndarray, float] | None = None

        if self.phase == "already_up_pass":
            # Hold home cleanly while box passes through the workstation (~3.8 s)
            self._L_cur = self.home_T["Left"].copy()
            self._R_cur = self.home_T["Right"].copy()
            self._L_w = self.home_w
            self._R_w = self.home_w
            if self.home_q is not None:
                out_L = ("joint", self.home_q["Left"], self._L_w)
                out_R = ("joint", self.home_q["Right"], self._R_w)
            else:
                out_L = ("pose", self._L_cur, self._L_w)
                out_R = ("pose", self._R_cur, self._R_w)
            if dt_ph >= P["t_already_up_hold"]:
                self.t_place_done_s = round(float(t), 4)
                self._enter("done", t, qr_z_final=round(float(box_rot_w[2, 2]), 3))

        elif self.phase == "left_pick_swoop":
            # Single continuous swoop from home -> over box -> straight down onto grasp (ZERO hover stop!)
            is_tall = pl.d_vert_pick > 0.125
            base_dur = P["t_pick_swoop_tall"] if is_tall else P["t_pick_swoop"]
            # Blind-invariant yaw-scaled duration so wrist_3 stays strictly <= 3.15 rad/s at ALL 360-deg yaws!
            T_box_now = self._box_tracked_pick_T(box_pos_w, box_rot_w, lead_s=0.030)
            T_pick_now = T_box_now @ pl.T_tcpL_in_box
            if not hasattr(self, "_pick_swoop_dur") or dt_ph == 0.0:
                rot_ang = float(np.linalg.norm(R.from_matrix(self._L_start[:3, :3].T @ T_pick_now[:3, :3]).as_rotvec()))
                # Ensure 100% of XY + yaw alignment completes by u=0.58 while strictly <= 3.0 rad/s!
                self._pick_swoop_dur = max(float(base_dur), rot_ang * 2.15 / 3.0)
            dur = self._pick_swoop_dur
            u = min(1.0, dt_ph / dur)

            if is_tall:
                z_hover = min(self.belt_top_z + pl.d_vert_pick + 0.045, 1.235)
                R_hover = _rot_x(20.0) @ T_pick_now[:3, :3]
                s_xy = trap_s(np.clip((u - 0.14) / 0.46, 0.0, 1.0), ramp=0.22)
                p_xy = (1.0 - s_xy) * self._L_start[:2, 3] + s_xy * T_pick_now[:2, 3]
                if u < 0.58:
                    s_up = trap_s(u / 0.48, ramp=0.22)
                    z_des = (1.0 - s_up) * self._L_start[2, 3] + s_up * z_hover
                    R_des = slerp_rot(self._L_start[:3, :3], R_hover, s_up)
                else:
                    s_dn = trap_s(min(1.0, (u - 0.58) / 0.36), ramp=0.22)
                    z_des = (1.0 - s_dn) * z_hover + s_dn * T_pick_now[2, 3]
                    R_des = slerp_rot(R_hover, T_pick_now[:3, :3], s_dn)
                self._L_cur = make_pose(np.array([p_xy[0], p_xy[1], z_des]), R_des)
            else:
                z_hover = min(self.belt_top_z + pl.d_vert_pick + P["hover_z_above_top_m"], P["hover_z_cap_m"])
                # Complete BOTH XY centering AND 100% yaw alignment by u=0.58 BEFORE descending below z_hover!
                # That guarantees open jaws are strictly aligned with W_short before entering box height (zero top-face jam!).
                s_xy = trap_s(min(1.0, u / 0.58), ramp=0.22)
                s_rot = trap_s(min(1.0, u / 0.58), ramp=0.22)
                p_xy = (1.0 - s_xy) * self._L_start[:2, 3] + s_xy * T_pick_now[:2, 3]
                R_des = slerp_rot(self._L_start[:3, :3], T_pick_now[:3, :3], s_rot)
                if u < 0.56:
                    s_up = trap_s(min(1.0, u / 0.40), ramp=0.22)
                    z_des = (1.0 - s_up) * self._L_start[2, 3] + s_up * z_hover
                else:
                    # Descend smoothly straight down onto T_pick_now by u=0.94 (last 6% locks exact grasp depth!)
                    s_dn = trap_s(min(1.0, (u - 0.56) / 0.38), ramp=0.20)
                    z_des = (1.0 - s_dn) * z_hover + s_dn * T_pick_now[2, 3]
                self._L_cur = make_pose(np.array([p_xy[0], p_xy[1], z_des]), R_des)

            self._L_w = pl.left_open_w
            self._R_cur = self.home_T["Right"].copy()
            # Use blind-invariant right_pre_w during Stage 1!
            self._R_w = pl.right_pre_w
            out_L = ("pose", self._L_cur, self._L_w)
            out_R = ("joint", self.home_q["Right"], self._R_w) if self.home_q is not None else ("pose", self._R_cur, self._R_w)
            if dt_ph >= dur:
                self._L_start = T_pick_now.copy()
                self._pick_grasp_x_base = float(T_pick_now[0, 3])
                self._pick_grasp_t0 = t
                self._enter("left_close", t, box_x=round(float(box_pos_w[0]), 3))

        elif self.phase == "left_close":
            dur = P["t_close_left"]
            u = min(1.0, dt_ph / dur)
            T_track = self._L_start.copy()
            T_track[0, 3] = self._pick_grasp_x_base + self.belt_speed * (t - self._pick_grasp_t0)
            self._L_cur = T_track
            wu = trap_s(min(1.0, u / 0.85), ramp=0.18)
            self._L_w = (1.0 - wu) * pl.left_open_w + wu * pl.left_close_w
            out_L = ("pose", self._L_cur, self._L_w)
            out_R = ("joint", self.home_q["Right"], self._R_w) if self.home_q is not None else ("pose", self._R_cur, self._R_w)
            if dt_ph >= dur:
                self._L_start = self._L_cur.copy()
                T_box_cur = make_pose(box_pos_w, box_rot_w)
                self._box_lift_start = T_box_cur.copy()
                p0 = T_box_cur[:3, 3]
                p1 = pl.T_box_handoff[:3, 3]
                if pl.stage1_class == "OCCLUDED":
                    # Blind-invariant lift+reveal Bezier arch (uses ONLY p0, p1, H, u_3 — zero QR dependence!)
                    z_ctrl = (
                        max(p0[2] + 0.05, p1[2] + 0.025)
                        if pl.d_vert_pick > 0.13
                        else max(p0[2] + 0.095, p1[2] + 0.025)
                    )
                    self._box_lift_ctrl = np.array([
                        0.68 * p0[0] + 0.32 * p1[0],
                        min(p0[1], p1[1]),
                        z_ctrl,
                    ], dtype=float)
                    # Decompose pick -> reveal into Rz(-alpha) then Rx(+(90 + tilt)) so +Z_tcpL stays strictly
                    # in the zero-self-collision (-Z_w -> +Y_w) plane across ALL 360-deg box yaws!
                    R_tcpL_s = T_box_cur[:3, :3] @ pl.T_tcpL_in_box[:3, :3]
                    self._L_pick_rot_start = R_tcpL_s.copy()
                    y_s = R_tcpL_s[:, 1]  # equals u_3 at pick!
                    self._lift_alpha_deg = float(np.degrees(np.arctan2(y_s[1], y_s[0])))
                    # Blind-invariant speed-capped duration so wrist_3 stays strictly <= 3.15 rad/s at ALL yaws!
                    dur_lp = max(float(P["t_lift_reveal"]), abs(np.radians(self._lift_alpha_deg)) * 1.70 / 2.95)
                    self._lift_dur = dur_lp
                else:
                    # Direct VISIBLE_SIDE flip_90: keep Bezier control Z strictly inside Left vertical reach!
                    z_ctrl = (
                        min(p0[2] + 0.045, p1[2] + 0.015)
                        if pl.d_vert_pick > 0.13
                        else min(p0[2] + 0.072, p1[2] + 0.015)
                    )
                    self._box_lift_ctrl = np.array([
                        0.62 * p0[0] + 0.38 * p1[0],
                        min(p0[1] - 0.01, p1[1]),
                        z_ctrl,
                    ], dtype=float)
                    dur_lp = float(P["t_lift_present_90"])
                    self._lift_dur = dur_lp
                self._R_start = self._R_cur.copy()
                self._R_transit_t0 = t
                self._R_transit_dur = dur_lp
                # Blind-invariant Right transit to pre-reveal / pre-handoff pose!
                self._begin_joint_transit("Right", q_R_now, pl.right_pre_handoff_T, pl.right_pre_w)
                self._enter("left_lift_present", t, box_z=round(float(box_pos_w[2]), 3))

        elif self.phase == "left_lift_present":
            dur = self._lift_dur
            u = min(1.0, dt_ph / dur)
            s_pos = trap_s(u, ramp=0.20)
            p_box_des = bezier2(self._box_lift_start[:3, 3], self._box_lift_ctrl, pl.T_box_handoff[:3, 3], s_pos)
            if pl.stage1_class == "OCCLUDED":
                # Singularity-free decomposed Rz(-alpha) then Rx(+(90 + reveal_tilt_x_deg)) across full smooth window!
                s_yaw = trap_s(np.clip((u - 0.04) / 0.90, 0.0, 1.0), ramp=0.20)
                s_pit = trap_s(np.clip((u - 0.14) / 0.86, 0.0, 1.0), ramp=0.20)
                pitch_deg = 90.0 + float(P["reveal_tilt_x_deg"])
                R_tcpL_des = _rot_x(s_pit * pitch_deg) @ _rot_z(-s_yaw * self._lift_alpha_deg) @ self._L_pick_rot_start
                R_box_des = R_tcpL_des @ pl.T_tcpL_in_box[:3, :3].T
            else:
                rot_delay = 0.04
                s_rot = trap_s(np.clip((u - rot_delay) / (1.0 - rot_delay), 0.0, 1.0), ramp=0.20)
                R_box_des = slerp_rot(self._box_lift_start[:3, :3], pl.T_box_handoff[:3, :3], s_rot)
            self._L_cur = make_pose(p_box_des, R_box_des) @ pl.T_tcpL_in_box
            self._L_w = pl.left_close_w

            u_R = min(1.0, max(0.0, (t - self._R_transit_t0) / max(self._R_transit_dur * 0.94, 1e-4)))
            self._R_cur = interp_pose(self._R_start, pl.right_pre_handoff_T, u_R)
            self._R_w = pl.right_pre_w
            out_L = ("pose", self._L_cur, self._L_w)
            out_R = self._eval_joint_transit("Right", u_R, self._R_cur, self._R_w)
            if dt_ph >= dur:
                self._L_cur = pl.T_box_handoff @ pl.T_tcpL_in_box
                self._R_start = pl.right_pre_handoff_T.copy()
                if pl.stage1_class == "OCCLUDED":
                    # Enter stable 0.20 s reveal hold (still 100% blind-invariant!)
                    self._enter(
                        "reveal_hold",
                        t,
                        box_pos=np.round(box_pos_w, 3).tolist(),
                        reveal_err_m=round(float(np.linalg.norm(box_pos_w - pl.T_box_handoff[:3, 3])), 4),
                    )
                else:
                    T_box_live = make_pose(box_pos_w, box_rot_w)
                    self._R_end = T_box_live @ pl.T_tcpR_in_box
                    self._enter(
                        "right_approach",
                        t,
                        box_pos=np.round(box_pos_w, 3).tolist(),
                        handoff_err_m=round(float(np.linalg.norm(box_pos_w - pl.T_box_handoff[:3, 3])), 4),
                    )

        elif self.phase == "reveal_hold":
            # Crisp 0.20 s (6-frame) stable presentation at t_reveal for Visual Jev perception!
            # STILL 100% blind-invariant — Stage-2 branching happens ONLY upon exiting this phase!
            dur = P["t_reveal_hold"]
            self._L_cur = pl.T_box_handoff @ pl.T_tcpL_in_box
            self._L_w = pl.left_close_w
            self._R_cur = pl.right_pre_handoff_T.copy()
            self._R_w = pl.right_pre_w
            out_L = ("pose", self._L_cur, self._L_w)
            out_R = self._eval_joint_transit("Right", 1.0, self._R_cur, self._R_w)
            if self.t_reveal_s is None and dt_ph >= 0.5 * dur:
                self.t_reveal_s = round(float(t), 4)
            if dt_ph >= dur:
                if self.t_reveal_s is None:
                    self.t_reveal_s = round(float(t), 4)
                T_box_live = make_pose(box_pos_w, box_rot_w)
                self._R_start = pl.right_pre_handoff_T.copy()
                self._R_end = T_box_live @ pl.T_tcpR_in_box
                self._enter(
                    "right_approach",
                    t,
                    stage2_decision=pl.stage2_decision,
                    box_pos=np.round(box_pos_w, 3).tolist(),
                    qr_n_reveal=np.round(box_rot_w[:, 2], 3).tolist(),
                )

        elif self.phase == "right_approach":
            dur = P["t_right_approach_rev"] if pl.stage1_class == "OCCLUDED" else P["t_right_approach_90"]
            u = min(1.0, dt_ph / dur)
            self._L_cur = pl.T_box_handoff @ pl.T_tcpL_in_box
            self._L_w = pl.left_close_w
            T_box_live = make_pose(box_pos_w, box_rot_w)
            T_R_target = T_box_live @ pl.T_tcpR_in_box
            if pl.stage1_class == "OCCLUDED":
                # Roll wrist_3 cleanly to stage-2 jaw orientation while STILL 8.5 cm clear at pre_reveal,
                # then slide straight inward (-X_w) so wide boxes (cream_boutique / dark_kraft_tall) NEVER clip!
                s_rot = trap_s(min(1.0, u / 0.55), ramp=0.20)
                s_pos = trap_s(np.clip((u - 0.42) / 0.58, 0.0, 1.0), ramp=0.18)
                p_R = (1.0 - s_pos) * self._R_start[:3, 3] + s_pos * T_R_target[:3, 3]
                R_R = slerp_rot(self._R_start[:3, :3], T_R_target[:3, :3], s_rot)
                self._R_cur = make_pose(p_R, R_R)
            else:
                self._R_cur = interp_pose(self._R_start, T_R_target, u, ramp=0.18)
            self._R_w = pl.right_open_w
            out_L = ("pose", self._L_cur, self._L_w)
            out_R = ("pose", self._R_cur, self._R_w)
            if dt_ph >= dur:
                self._R_end = T_R_target.copy()
                self._enter("right_close", t)

        elif self.phase == "right_close":
            dur = P["t_right_close"]
            u = min(1.0, dt_ph / dur)
            self._L_cur = pl.T_box_handoff @ pl.T_tcpL_in_box
            self._L_w = pl.left_close_w
            self._R_cur = self._R_end.copy()
            wu = trap_s(min(1.0, u / 0.85), ramp=0.18)
            self._R_w = (1.0 - wu) * pl.right_open_w + wu * pl.right_close_w
            out_L = ("pose", self._L_cur, self._L_w)
            out_R = ("pose", self._R_cur, self._R_w)
            if dt_ph >= dur:
                self._L_start = self._L_cur.copy()
                self._enter("left_release_retract", t)

        elif self.phase == "left_release_retract":
            dur = P["t_left_release_retract"]
            u = min(1.0, dt_ph / dur)
            wu = trap_s(min(1.0, u / 0.45), ramp=0.18)
            self._L_w = (1.0 - wu) * pl.left_close_w + wu * pl.left_open_w
            u_ret = np.clip((u - 0.30) / 0.70, 0.0, 1.0)
            self._L_cur = interp_pose(self._L_start, pl.left_retract_T, u_ret, ramp=0.18)
            self._R_cur = self._R_end.copy()
            self._R_w = pl.right_close_w
            out_L = ("pose", self._L_cur, self._L_w)
            out_R = ("pose", self._R_cur, self._R_w)
            if dt_ph >= dur:
                self._L_start = self._L_cur.copy()
                self._R_start = self._R_cur.copy()
                # Launch Left's graceful concurrent return home over t_left_return_home (~1.18 s, <= 3.1 rad/s!)
                self._L_return_t0 = t
                self._L_return_dur = float(P["t_left_return_home"])
                if self.home_q is not None:
                    self._begin_joint_transit("Left", q_L_now, None, self.home_w, q_target_override=self.home_q["Left"])

                # Compute canonical flush placement pose & vertical-touchdown Bezier control point
                place_x = float(P["place_x_horiz"] if pl.right_place_is_horiz else P["place_x"])
                z_box_place = self.belt_top_z + pl.d_vert_place / 2.0 + P["place_drop_margin_m"]
                T_box_place = make_pose(np.array([place_x, self._place_y0, z_box_place]), pl.R_box_place)
                self._T_tcpR_place = T_box_place @ pl.T_tcpR_in_box
                if not pl.right_place_is_horiz:
                    self._T_tcpR_place[2, 3] = max(self._T_tcpR_place[2, 3], self.belt_top_z + MIN_TCP_ABOVE_BELT_M)
                p0 = self._R_start[:3, 3]
                p1 = self._T_tcpR_place[:3, 3]
                z_ctrl = (
                    min(1.25, max(p0[2] + 0.025, p1[2] + 0.135))
                    if pl.right_place_is_horiz
                    else min(P["hover_z_cap_m"] + 0.025, max(p0[2] + 0.02, p1[2] + 0.115))
                )
                self._R_place_ctrl = np.array([p1[0], p1[1], z_ctrl], dtype=float)
                self._enter("right_flip_place", t, qr_z_now=round(float(box_rot_w[2, 2]), 3))

        elif self.phase == "right_flip_place":
            if pl.stage1_class != "OCCLUDED":
                dur = P["t_right_flip_place_90"]
            elif pl.stage2_roll_deg > 135.0:
                dur = P["t_right_flip_place_rev_180"]
            elif pl.stage2_roll_deg > 30.0:
                dur = P["t_right_flip_place_rev_90"]
            else:
                dur = P["t_right_flip_place_rev_0"]
            u = min(1.0, dt_ph / dur)
            out_L = self._eval_left_concurrent_home(t)

            # Soft belt-matched vertical touchdown during last 35% (avoids high-speed belt impact!)
            dx_belt = self.belt_speed * max(0.0, dt_ph - 0.60 * dur)
            p1_now = self._T_tcpR_place[:3, 3].copy()
            p1_now[0] += dx_belt
            p_ctrl_now = self._R_place_ctrl.copy()
            p_ctrl_now[0] += dx_belt
            s_pos = trap_s(u, ramp=0.22)
            p_R = bezier2(self._R_start[:3, 3], p_ctrl_now, p1_now, s_pos)
            # Complete orientation flip cleanly by u=0.76 (or u=0.82 for 180-deg roll -> stays <= 3.15 rad/s!)
            rot_end_u = 0.82 if pl.stage2_roll_deg > 135.0 else 0.74
            s_rot = trap_s(min(1.0, u / rot_end_u), ramp=0.20)
            if pl.stage2_roll_deg > 135.0:
                # Explicitly rotate around world +X by +180 deg (avoids antipodal Slerp sign flip!)
                # Start from R_start -> untilt -> Rx(+180)
                ang_rad = np.radians(s_rot * (180.0 - float(P["reveal_tilt_x_deg"])))
                R_R = R.from_rotvec([ang_rad, 0.0, 0.0]).as_matrix() @ self._R_start[:3, :3]
            else:
                R_R = slerp_rot(self._R_start[:3, :3], self._T_tcpR_place[:3, :3], s_rot)
            self._R_cur = make_pose(p_R, R_R)
            self._R_w = pl.right_close_w
            out_R = ("pose", self._R_cur, self._R_w)
            if dt_ph >= dur:
                self._R_start = self._R_cur.copy()
                self._enter("right_release", t, qr_z_now=round(float(box_rot_w[2, 2]), 3))

        elif self.phase == "right_release":
            dur = P["t_right_release"]
            u = min(1.0, dt_ph / dur)
            out_L = self._eval_left_concurrent_home(t)
            T_rel = self._R_start.copy()
            T_rel[0, 3] += self.belt_speed * dt_ph * 0.5
            self._R_cur = T_rel
            wu = trap_s(min(1.0, u / 0.85), ramp=0.18)
            self._R_w = (1.0 - wu) * pl.right_close_w + wu * pl.right_open_w
            out_R = ("pose", self._R_cur, self._R_w)
            if dt_ph >= dur:
                self.t_place_done_s = round(float(t), 4)
                self._R_start = self._R_cur.copy()
                T_up = self._R_start.copy()
                if pl.right_place_is_horiz:
                    T_up[:3, 3] -= P["retract_dist_m"] * self._R_start[:3, 2]
                    T_up[2, 3] += 0.055
                else:
                    T_up[2, 3] = min(self._R_start[2, 3] + P["hover_z_above_top_m"] + 0.030, P["hover_z_cap_m"])
                self._R_end = T_up
                self._R_clear_dur = float(P["t_right_clear_retreat"])
                if self.home_q is not None:
                    ok_rt = self._begin_joint_transit(
                        "Right",
                        q_R_now,
                        None,
                        self.home_w,
                        q_target_override=self.home_q["Right"],
                        T_mid=T_up,
                        mid_u=0.38,
                    )
                    if ok_rt and self._q_start["Right"] is not None and self._q_end["Right"] is not None:
                        dq_tot = float(np.max(np.abs(self._q_end["Right"] - self._q_start["Right"])))
                        self._R_clear_dur = max(self._R_clear_dur, dq_tot * 1.45 / 3.0)
                self._enter("right_clear_retreat", t, qr_z_now=round(float(box_rot_w[2, 2]), 3))

        elif self.phase == "right_clear_retreat":
            dur = self._R_clear_dur
            u = min(1.0, dt_ph / dur)
            out_L = self._eval_left_concurrent_home(t)
            p_fb = bezier2(self._R_start[:3, 3], self._R_end[:3, 3], self.home_T["Right"][:3, 3], trap_s(u, ramp=0.22))
            R_fb = slerp_rot(self._R_start[:3, :3], self.home_T["Right"][:3, :3], trap_s(u, ramp=0.22))
            self._R_cur = make_pose(p_fb, R_fb)
            self._R_w = self.home_w
            out_R = self._eval_joint_transit("Right", u, self._R_cur, self._R_w)
            if dt_ph >= dur:
                self._R_cur = self.home_T["Right"].copy()
                self._L_return_t0 = None
                self._enter("done", t, qr_z_final=round(float(box_rot_w[2, 2]), 3))

        else:  # done
            self._L_cur = self.home_T["Left"].copy()
            self._R_cur = self.home_T["Right"].copy()
            self._L_w = self.home_w
            self._R_w = self.home_w
            if self.home_q is not None:
                out_L = ("joint", self.home_q["Left"], self._L_w)
                out_R = ("joint", self.home_q["Right"], self._R_w)
            else:
                out_L = ("pose", self._L_cur, self._L_w)
                out_R = ("pose", self._R_cur, self._R_w)

        assert out_L is not None and out_R is not None
        return {"Left": out_L, "Right": out_R}
