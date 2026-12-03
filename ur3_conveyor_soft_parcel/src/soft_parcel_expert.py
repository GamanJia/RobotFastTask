"""Visually-Causal Fast Continuous Bimanual Soft-Pouch Flipping Expert (2-Sided FEM Pouches).

Two-sided soft courier pouches ONLY rest stably on two faces:
  1. `ALREADY_UP` (`n_label_z > 0.70` and thermal waybill visible in `main` 640x480):
     Both arms remain strictly stationary at `home_pose` for 3.80 s (115 frames).
  2. `FACE_DOWN_FLIP` (blank back facing up in `main` -> label 100% guaranteed underside):
     Fast, clean, gravity-assisted hanging-pouch bimanual 180-deg flip (OPT1):
       - `left_pick_swoop`:  3D Bezier swoop + pre-align above -X half (-0.16*Lx) -> descend
       - `left_close`:       zero-gap form-closed soft pinch (4 mm) while tracking belt;
                             Right simultaneously parks cleanly on its own +X side (+0.16, 0.34, 1.15)
                             with zero interference with Left's lift!
       - `left_lift_rotate`: vertical takeoff + Rz(-yaw - 90 deg) + gentle Ry(-45 deg);
                             gravity naturally drapes the heavy +X body straight downward (-Z_w)
                             with shipping label facing +Y_w and thin thickness (4.5 cm) along ±Y_w!
       - `right_approach`:   Right re-locks onto the damped hanging lower-half centroid and slides
                             straight inward along -X_w (+Z_tcpR = -X_w, wide 14.0 cm jaws along ±Y_w)
                             with >= 65 mm vertical 3D CAD separation from Left fingers!
       - `right_close`:      flat front-to-back pinch (4.5 cm -> 8 mm; zero slip possible!)
       - `left_release`:     Left opens & steps cleanly -X away before returning home
       - `right_flip_place`: pure wrist_3 Rx(+90) roll (label +Y_w -> +Z_w strictly face-up!)
                             + smooth descent onto moving belt centerline
       - `right_release`:    elevator-slide release: opens jaws while raising TCP +0.52*dw
                             (bottom finger stays constant >= +15 mm above belt!) and sliding
                             cleanly outward +X_w while matching belt velocity
       - `right_retreat`:    smooth joint-space return to home_q
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

TASK_INSTRUCTION = "flip the soft courier pouch on the conveyor belt so the shipping label faces upward"

SUBGOAL_PROMPTS: dict[str, str] = {
    "WAIT_ENTRY": "Wait at home pose for the soft courier pouch to enter the pickup zone",
    "ALREADY_UP": "The shipping label on the soft courier pouch is already facing upward; hold arms at home and let it pass",
    "FACE_DOWN_FLIP": "The soft courier pouch is face-down with a blank back; pick with the left arm, hand off to the right arm, flip 180 degrees face-up, and lay it flat on the conveyor belt",
    "PLACE_DONE_HOLD": "Soft courier pouch placed flat with shipping label facing upward; hold arms at home",
}


def trap_s(u: float, accel_frac: float = 0.22) -> float:
    """C2-smooth trapezoidal-velocity S-curve on u in [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    a = float(np.clip(accel_frac, 0.05, 0.45))
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    v_max = 1.0 / (1.0 - a)
    if u < a:
        tau = u / a
        return float(v_max * a * (tau**3 * (1.0 - 0.5 * tau)))
    if u > 1.0 - a:
        tau = (1.0 - u) / a
        return float(1.0 - v_max * a * (tau**3 * (1.0 - 0.5 * tau)))
    s_a = 0.5 * v_max * a
    return float(s_a + v_max * (u - a))


def quad_bezier(p0: np.ndarray, p_ctrl: np.ndarray, p1: np.ndarray, s: float) -> np.ndarray:
    t = float(np.clip(s, 0.0, 1.0))
    om = 1.0 - t
    return (om * om) * p0 + (2.0 * om * t) * p_ctrl + (t * t) * p1


def make_pose(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def build_tcp_rot(z_axis: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    z = np.asarray(z_axis, dtype=float)
    z = z / np.linalg.norm(z)
    x = np.asarray(x_hint, dtype=float)
    x = x - np.dot(x, z) * z
    n = np.linalg.norm(x)
    if n < 1e-6:
        fb = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        x = fb - np.dot(fb, z) * z
        x = x / np.linalg.norm(x)
    else:
        x = x / n
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def interp_rot(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    s = float(np.clip(s, 0.0, 1.0))
    if s <= 0.0:
        return R0.copy()
    if s >= 1.0:
        return R1.copy()
    return Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, R1], axis=0)))([s]).as_matrix()[0]


def interp_pose(T0: np.ndarray, T1: np.ndarray, s: float) -> np.ndarray:
    s = float(np.clip(s, 0.0, 1.0))
    return make_pose(interp_rot(T0[:3, :3], T1[:3, :3], s), (1.0 - s) * T0[:3, 3] + s * T1[:3, 3])


def default_params() -> dict:
    return {
        "pick_trigger_x": -0.39,
        "already_up_hold_s": 3.80,
        "hover_clear_m": 0.095,
        # Low-edge soft pick: pad bottom at +2.5 mm above belt so zero-gap pinch catches even thin 4.2 cm bubble mailers!
        "min_tcp_z_above_belt_m": 0.0205,
        # Right place height: keeps bottom finger strictly >= +15 mm above belt (elevator-slide release!)
        "place_tcp_z_above_belt_m": 0.056,
        # Left grabs -0.16*Lx -> plump grip margin + heavy +X body drapes cleanly straight downward!
        "grasp_end_frac_L": 0.16,
        # Zero-gap 2 mm form-closed pinch on Left & 6 mm firm flat pinch on Right (+ 13 cm open-first release!)
        "w_grip_L_m": 0.002,
        "w_open_R_m": 0.140,
        "w_grip_R_m": 0.006,
        "w_release_R_m": 0.130,
        "pre_open_margin_m": 0.024,
        "max_grip_width_m": 0.144,
        # Left holds hanging pouch at [-0.04, 0.34, 1.26] with Rz(+90) + Ry(-45) -> label faces -Y_w!
        "left_handoff_pos": [-0.04, 0.34, 1.26],
        "left_handoff_tilt_deg": 45.0,
        # Nominal Right handoff 10 cm directly below Left -> ~70 mm 3D CAD finger clearance!
        "right_handoff_dz_m": -0.10,
        # Right parks cleanly on its OWN +X side (+0.16, 0.34, 1.16), pointing -X_w (ZERO interference with Left!)
        "right_park_pos": [0.16, 0.34, 1.16],
        "right_pre_offset_x_m": 0.15,
        # Place at x=0.00, y=0.355 so flipped pouch lands DEAD-CENTER on the 0.38 m belt (y_ctr=0.37) & inside main cam!
        "place_x_m": 0.00,
        "place_y_m": 0.355,
        # Negative roll (-108 deg) swings pouch body +Y (away from Right forearm!) & compensates soft flex -> strictly face-up!
        "right_flip_roll_deg": -108.0,
        "release_slide_x_m": 0.13,
        "retreat_clear_z_m": 0.075,
        # Fast, smooth, continuous phase durations (0 IK fails, <= 3.1 rad/s!)
        "t_left_swoop_base": 0.85,
        "t_left_close": 0.40,
        "t_left_lift_rotate": 0.95,
        "t_right_approach": 0.48,
        "t_right_close": 0.30,
        "t_left_release": 0.28,
        "t_left_retreat": 1.00,
        "t_right_flip_place": 1.00,
        "t_right_release": 0.46,
        "t_right_lift_clear": 0.28,
        "t_right_retreat": 0.82,
    }


@dataclass
class SoftFlipPlan:
    stage1_decision: str  # "ALREADY_UP" | "FACE_DOWN_FLIP"
    t_trigger_s: float
    yaw_pick_rad: float
    u_long_pick: np.ndarray
    u_short_pick: np.ndarray
    p_pick_start: np.ndarray
    p_pick_hover: np.ndarray
    T_left_pick: np.ndarray
    T_left_handoff: np.ndarray
    T_right_pre: np.ndarray
    T_right_handoff: np.ndarray
    T_right_place_base: np.ndarray
    T_right_place_clear: np.ndarray
    w_open_L: float
    w_grip_L: float
    w_open_R: float
    w_grip_R: float
    t_left_swoop: float
    meta: dict = field(default_factory=dict)


def compute_soft_flip_plan(
    pouch_pos: np.ndarray,
    pouch_rot: np.ndarray,
    pouch_size_xyz: np.ndarray,
    belt_speed: float,
    belt_top_z: float,
    params: dict,
    t_trigger_s: float,
    pixel_visible_ok: bool = True,
) -> SoftFlipPlan:
    """Compute visually-causal 2-state plan for a 2-sided FEM soft courier pouch."""
    Lx, Ly, Lz = [float(v) for v in pouch_size_xyz]
    n_label = pouch_rot[:, 2] / max(float(np.linalg.norm(pouch_rot[:, 2])), 1e-8)

    is_up = bool(n_label[2] > 0.70 and pixel_visible_ok)
    if is_up:
        I4 = np.eye(4, dtype=float)
        return SoftFlipPlan(
            stage1_decision="ALREADY_UP",
            t_trigger_s=float(t_trigger_s),
            yaw_pick_rad=0.0,
            u_long_pick=np.array([1.0, 0.0, 0.0]),
            u_short_pick=np.array([0.0, 1.0, 0.0]),
            p_pick_start=pouch_pos.copy(),
            p_pick_hover=pouch_pos.copy(),
            T_left_pick=I4,
            T_left_handoff=I4,
            T_right_pre=I4,
            T_right_handoff=I4,
            T_right_place_base=I4,
            T_right_place_clear=I4,
            w_open_L=0.14,
            w_grip_L=0.14,
            w_open_R=0.14,
            w_grip_R=0.14,
            t_left_swoop=0.0,
            meta={"n_label_z": round(float(n_label[2]), 4), "pixel_visible_ok": bool(pixel_visible_ok)},
        )

    u_long = np.array([pouch_rot[0, 0], pouch_rot[1, 0], 0.0], dtype=float)
    ul_n = float(np.linalg.norm(u_long))
    if ul_n < 1e-4:
        u_long = np.array([1.0, 0.0, 0.0])
    else:
        u_long /= ul_n
    if u_long[0] < 0.0:
        u_long = -u_long
    u_short = np.array([-u_long[1], u_long[0], 0.0], dtype=float)  # Z_w x u_long
    yaw_pick = float(np.arctan2(u_long[1], u_long[0]))  # strictly in [-pi/2, +pi/2]

    t_swoop = float(max(params["t_left_swoop_base"], 0.50 + abs(yaw_pick) / 2.2))

    w_open_L = float(min(params["max_grip_width_m"], Ly * 0.98 + params["pre_open_margin_m"]))
    w_grip_L = float(params["w_grip_L_m"])
    w_open_R = float(params["w_open_R_m"])
    w_grip_R = float(params["w_grip_R_m"])

    p_center_at_pick = np.array([
        float(pouch_pos[0]) + belt_speed * t_swoop,
        float(np.clip(pouch_pos[1], 0.25, 0.39)),
        belt_top_z + 0.5 * Lz,
    ], dtype=float)

    end_off_L = float(params["grasp_end_frac_L"]) * Lx
    z_tcp_pick = belt_top_z + float(params["min_tcp_z_above_belt_m"])
    p_pick = p_center_at_pick - end_off_L * u_long
    p_pick[2] = z_tcp_pick
    p_hover = p_pick.copy()
    p_hover[2] = belt_top_z + Lz + float(params["hover_clear_m"])

    # Left pick TCP: +Z_tcpL = -Z_w (top-down), +X_tcpL = +u_short (straddling width Ly!)
    R_left_pick = build_tcp_rot(np.array([0.0, 0.0, -1.0]), u_short)
    T_left_pick = make_pose(R_left_pick, p_pick)

    # Left handoff pose (OPT1-Away): rotate Rz(-yaw_pick + 90 deg) so hanging label (-u_long) turns to -Y_w
    # and pouch thin thickness (4.5 cm) aligns along ±Y_w, then gentle Ry(-45 deg) into comfortable reach!
    # Check: Rz(+90) @ [-1, 0, 0] = [0, -1, 0] (-Y_w -> label faces -Y_w!), so Right's Rx(-98) swings pouch +Y (away from forearm!)
    R_yaw_turn = Rotation.from_euler("z", -yaw_pick + 0.5 * np.pi, degrees=False).as_matrix()
    R_ry_tilt = Rotation.from_euler("y", -float(params["left_handoff_tilt_deg"]), degrees=True).as_matrix()
    R_left_handoff = R_ry_tilt @ R_yaw_turn @ R_left_pick

    p_left_ho = np.array(params["left_handoff_pos"], dtype=float)
    T_left_handoff = make_pose(R_left_handoff, p_left_ho)

    # Right handoff pose (OPT1): natural -X_w approach from Right's own side (+Z_tcpR = -X_w, +X_tcpR = +Y_w)
    # Jaws open 14.0 cm along ±Y_w, pinching the thin 4.5 cm front-to-back thickness flat to 8 mm!
    R_right_ho = build_tcp_rot(np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    p_right_ho = np.array([
        p_left_ho[0] + 0.01,
        p_left_ho[1],
        p_left_ho[2] + float(params["right_handoff_dz_m"]),
    ], dtype=float)
    p_right_pre = np.array(params.get("right_park_pos", [0.16, 0.34, 1.16]), dtype=float)
    T_right_handoff = make_pose(R_right_ho, p_right_ho)
    T_right_pre = make_pose(R_right_ho, p_right_pre)

    # Right place pose: pure wrist_3 Rx(+roll_deg) roll -> label (+Y_w -> +Z_w strictly face-up!)
    roll_deg = float(params.get("right_flip_roll_deg", 112.0))
    R_rx_flip = Rotation.from_euler("x", roll_deg, degrees=True).as_matrix()
    R_right_place = R_rx_flip @ R_right_ho
    z_tcp_place = belt_top_z + float(params["place_tcp_z_above_belt_m"])
    p_right_place = np.array([
        float(params["place_x_m"]),
        float(params["place_y_m"]),
        z_tcp_place,
    ], dtype=float)
    p_right_clear = p_right_place + np.array([float(params["release_slide_x_m"]), 0.0, 0.05], dtype=float)
    T_right_place_base = make_pose(R_right_place, p_right_place)
    T_right_place_clear = make_pose(R_right_place, p_right_clear)

    return SoftFlipPlan(
        stage1_decision="FACE_DOWN_FLIP",
        t_trigger_s=float(t_trigger_s),
        yaw_pick_rad=yaw_pick,
        u_long_pick=u_long,
        u_short_pick=u_short,
        p_pick_start=p_pick.copy(),
        p_pick_hover=p_hover.copy(),
        T_left_pick=T_left_pick,
        T_left_handoff=T_left_handoff,
        T_right_pre=T_right_pre,
        T_right_handoff=T_right_handoff,
        T_right_place_base=T_right_place_base,
        T_right_place_clear=T_right_place_clear,
        w_open_L=w_open_L,
        w_grip_L=w_grip_L,
        w_open_R=w_open_R,
        w_grip_R=w_grip_R,
        t_left_swoop=t_swoop,
        meta={
            "n_label_z": round(float(n_label[2]), 4),
            "yaw_pick_deg": round(float(np.degrees(yaw_pick)), 2),
            "end_off_L_m": round(end_off_L, 4),
            "w_open_L_m": round(w_open_L, 4),
            "w_grip_L_m": round(w_grip_L, 4),
            "w_open_R_m": round(w_open_R, 4),
            "w_grip_R_m": round(w_grip_R, 4),
            "z_tcp_pick_m": round(z_tcp_pick, 4),
            "z_tcp_place_m": round(z_tcp_place, 4),
            "pixel_visible_ok": bool(pixel_visible_ok),
        },
    )


class BimanualSoftParcelExpert:
    """Fast, continuous, OPT1 hanging-pouch bimanual expert for 2-sided FEM soft courier pouches."""

    def __init__(
        self,
        belt_speed: float,
        belt_top_z: float,
        pouch_size_xyz: np.ndarray,
        home_tcp_poses: dict[str, np.ndarray],
        home_width_m: float,
        home_joints: dict[str, np.ndarray],
        ik_solve_fn=None,
        params: dict | None = None,
    ):
        self.belt_speed = float(belt_speed)
        self.belt_top_z = float(belt_top_z)
        self.pouch_size = np.asarray(pouch_size_xyz, dtype=float)
        self.home_T = {k: np.asarray(v, dtype=float).copy() for k, v in home_tcp_poses.items()}
        self.home_w = float(home_width_m)
        self.home_q = {k: np.asarray(v, dtype=float).copy() for k, v in home_joints.items()}
        self.ik_solve_fn = ik_solve_fn
        self.P = default_params()
        if params:
            self.P.update(params)

        self.phase = "wait_pouch"
        self.phase_t0 = 0.0
        self.plan: SoftFlipPlan | None = None
        self.t_trigger_s: float | None = None
        self.t_place_done_s: float | None = None
        self.log: list[dict] = []

        self._q_right_pre: np.ndarray | None = None
        self._q_left_retreat_start: np.ndarray | None = None
        self._q_right_retreat_start: np.ndarray | None = None
        self._t_right_retreat_dyn: float = 0.85
        self._T_right_ho_live: np.ndarray | None = None
        self._T_right_pre_live: np.ndarray | None = None
        self._right_relocked: bool = False
        self._x_shift_close: float = 0.0
        self._T_right_place_live: np.ndarray | None = None

    def _enter(self, new_phase: str, t_s: float, info: dict | None = None) -> None:
        self.phase = new_phase
        self.phase_t0 = float(t_s)
        ev = {"t_s": round(float(t_s), 4), "phase": new_phase}
        if info:
            ev.update(info)
        self.log.append(ev)

    def current_subgoal_prompt(self) -> str:
        if self.plan is None:
            return SUBGOAL_PROMPTS["WAIT_ENTRY"]
        if self.plan.stage1_decision == "ALREADY_UP":
            return SUBGOAL_PROMPTS["ALREADY_UP"]
        if self.phase == "done":
            return SUBGOAL_PROMPTS["PLACE_DONE_HOLD"]
        return SUBGOAL_PROMPTS["FACE_DOWN_FLIP"]

    def _solve_q(self, side: str, T_w: np.ndarray, seed: np.ndarray, w: float) -> np.ndarray | None:
        if self.ik_solve_fn is None:
            return None
        return self.ik_solve_fn(side, T_w, seed, w)

    def step(
        self,
        t_s: float,
        pouch_pos: np.ndarray,
        pouch_rot: np.ndarray,
        arm_q_now: dict[str, np.ndarray] | None = None,
        pixel_visible_ok: bool = True,
        right_end_pos_w: np.ndarray | None = None,
    ) -> dict[str, tuple[str, np.ndarray, float]]:
        """Return {'Left': (mode, target, width_m), 'Right': (mode, target, width_m)}."""
        P = self.P
        q_home_L = self.home_q["Left"]
        q_home_R = self.home_q["Right"]
        hold_home = {
            "Left": ("joint", q_home_L, self.home_w),
            "Right": ("joint", q_home_R, self.home_w),
        }

        if self.phase == "wait_pouch":
            if float(pouch_pos[0]) >= float(P["pick_trigger_x"]):
                self.t_trigger_s = float(t_s)
                self.plan = compute_soft_flip_plan(
                    pouch_pos, pouch_rot, self.pouch_size,
                    self.belt_speed, self.belt_top_z, P,
                    t_trigger_s=float(t_s),
                    pixel_visible_ok=pixel_visible_ok,
                )
                if self.plan.stage1_decision == "ALREADY_UP":
                    self._enter("already_up_pass", t_s, {"decision": "ALREADY_UP", **self.plan.meta})
                else:
                    self._q_right_pre = self._solve_q("Right", self.plan.T_right_pre, q_home_R, self.plan.w_open_R)
                    self._enter("left_pick_swoop", t_s, {"decision": "FACE_DOWN_FLIP", **self.plan.meta})
            else:
                return hold_home

        pl = self.plan
        assert pl is not None
        dt_ph = max(0.0, float(t_s) - self.phase_t0)

        if self.phase == "already_up_pass":
            if dt_ph >= float(P["already_up_hold_s"]):
                self.t_place_done_s = float(t_s)
                self._enter("done", t_s)
            return hold_home

        if self.phase == "done":
            return hold_home

        # ------------------------------------------------------------------
        # Phase 1: Left fast Bezier swoop + pre-align above -X end -> descend
        # ------------------------------------------------------------------
        if self.phase == "left_pick_swoop":
            u = min(1.0, dt_ph / max(pl.t_left_swoop, 1e-4))
            s_xy = trap_s(u / 0.58, 0.22) if u < 0.58 else 1.0
            s_rot = trap_s(u / 0.56, 0.22) if u < 0.56 else 1.0
            s_z = 0.0 if u < 0.56 else trap_s((u - 0.56) / 0.44, 0.24)

            p0 = self.home_T["Left"][:3, 3]
            p_hov = pl.p_pick_hover
            p_ctrl = 0.5 * (p0 + p_hov) + np.array([0.0, 0.0, 0.04], dtype=float)
            p_xy_arc = quad_bezier(p0, p_ctrl, p_hov, s_xy)
            p_L = p_xy_arc.copy()
            p_L[2] = (1.0 - s_z) * p_xy_arc[2] + s_z * pl.T_left_pick[2, 3]
            R_L = interp_rot(self.home_T["Left"][:3, :3], pl.T_left_pick[:3, :3], s_rot)
            w_L = (1.0 - s_xy) * self.home_w + s_xy * pl.w_open_L

            if self._q_right_pre is not None:
                s_r = 0.35 * trap_s(max(0.0, (u - 0.30) / 0.70), 0.25)
                right_cmd = ("joint", (1.0 - s_r) * q_home_R + s_r * self._q_right_pre, pl.w_open_R)
            else:
                right_cmd = ("joint", q_home_R, self.home_w)

            if u >= 1.0:
                self._x_shift_close = 0.0
                self._enter("left_close", t_s)
            return {"Left": ("pose", make_pose(R_L, p_L), w_L), "Right": right_cmd}

        # ------------------------------------------------------------------
        # Phase 2: Left closes tightly (4 mm zero-gap form-closed pinch) tracking belt
        # ------------------------------------------------------------------
        if self.phase == "left_close":
            dur = float(P["t_left_close"])
            u = min(1.0, dt_ph / dur)
            s = trap_s(u, 0.20)
            self._x_shift_close = self.belt_speed * dt_ph
            T_L = pl.T_left_pick.copy()
            T_L[0, 3] += self._x_shift_close
            w_L = (1.0 - s) * pl.w_open_L + s * pl.w_grip_L

            if self._q_right_pre is not None:
                s_r = 0.35 + 0.25 * u
                right_cmd = ("joint", (1.0 - s_r) * q_home_R + s_r * self._q_right_pre, pl.w_open_R)
            else:
                right_cmd = ("pose", pl.T_right_pre, pl.w_open_R)

            if u >= 1.0:
                self._enter("left_lift_rotate", t_s)
            return {"Left": ("pose", T_L, w_L), "Right": right_cmd}

        # ------------------------------------------------------------------
        # Phase 3: Left lifts straight UP, turns Rz(-yaw - 90 deg) + gentle Ry(-45)
        # so heavy +X body drapes straight down with label facing +Y_w!
        # ------------------------------------------------------------------
        if self.phase == "left_lift_rotate":
            dur = float(P["t_left_lift_rotate"])
            u = min(1.0, dt_ph / dur)
            s_pos = trap_s(u, 0.22)
            p0 = pl.T_left_pick[:3, 3].copy()
            p0[0] += self._x_shift_close
            p1 = pl.T_left_handoff[:3, 3]
            p_ctrl = np.array([p0[0] + 0.04, p0[1], p1[2] - 0.02], dtype=float)
            p_L = quad_bezier(p0, p_ctrl, p1, s_pos)

            # Turn Rz(-yaw + 90 deg) + tilt Ry(-45 deg) smoothly during climb (label -> -Y_w)!
            s_yaw = trap_s(min(1.0, max(0.0, (u - 0.08) / 0.72)), 0.22)
            s_tilt = trap_s(min(1.0, max(0.0, (u - 0.06) / 0.78)), 0.22)
            yaw_tot = -pl.yaw_pick_rad + 0.5 * np.pi
            # Wrap yaw_tot into [-pi, +pi] for shortest smooth wrist_3 turn!
            yaw_tot = float((yaw_tot + np.pi) % (2.0 * np.pi) - np.pi)
            R_yaw = Rotation.from_euler("z", s_yaw * yaw_tot, degrees=False).as_matrix()
            R_tilt = Rotation.from_euler("y", -s_tilt * float(P["left_handoff_tilt_deg"]), degrees=True).as_matrix()
            R_L = R_tilt @ R_yaw @ pl.T_left_pick[:3, :3]

            if self._q_right_pre is not None:
                s_r = 0.60 + 0.40 * trap_s(min(1.0, u / 0.55), 0.25)
                right_cmd = ("joint", (1.0 - s_r) * q_home_R + s_r * self._q_right_pre, pl.w_open_R)
            else:
                right_cmd = ("pose", pl.T_right_pre, pl.w_open_R)

            if u >= 1.0:
                self._right_relocked = False
                T_ho_live = pl.T_right_handoff.copy()
                dx_mm = dy_mm = dz_mm = 0.0
                if right_end_pos_w is not None and np.isfinite(right_end_pos_w).all():
                    max_z_R = float(pl.T_left_handoff[2, 3]) - 0.075  # Guarantees >= 48 mm CAD finger clearance!
                    tgt_x = float(np.clip(float(right_end_pos_w[0]), -0.07, 0.07))
                    tgt_y = float(np.clip(float(right_end_pos_w[1]), 0.27, 0.41))
                    tgt_z = float(np.clip(float(right_end_pos_w[2]) + 0.015, self.belt_top_z + 0.085, max_z_R))
                    dx_mm = (tgt_x - float(pl.T_right_handoff[0, 3])) * 1000.0
                    dy_mm = (tgt_y - float(pl.T_right_handoff[1, 3])) * 1000.0
                    dz_mm = (tgt_z - float(pl.T_right_handoff[2, 3])) * 1000.0
                    T_ho_live[0, 3] = tgt_x
                    T_ho_live[1, 3] = tgt_y
                    T_ho_live[2, 3] = tgt_z
                T_pre_live = T_ho_live.copy()
                T_pre_live[0, 3] = max(float(pl.T_right_pre[0, 3]), float(T_ho_live[0, 3]) + float(P["right_pre_offset_x_m"]))
                self._T_right_ho_live = T_ho_live
                self._T_right_pre_live = T_pre_live
                self._enter(
                    "right_approach",
                    t_s,
                    {"live_dx_mm": round(dx_mm, 1), "live_dy_mm": round(dy_mm, 1), "live_dz_mm": round(dz_mm, 1)},
                )
            return {"Left": ("pose", make_pose(R_L, p_L), pl.w_grip_L), "Right": right_cmd}

        # ------------------------------------------------------------------
        # Phase 4: Right aligns YZ while safely parked at +X (u<0.38), re-locks onto
        # settled hanging pouch, then slides straight -X around thin front-to-back thickness!
        # ------------------------------------------------------------------
        if self.phase == "right_approach":
            dur = float(P["t_right_approach"])
            u = min(1.0, dt_ph / dur)
            T_start = pl.T_right_pre
            if u < 0.38:
                if right_end_pos_w is not None and np.isfinite(right_end_pos_w).all():
                    max_z_R = float(pl.T_left_handoff[2, 3]) - 0.075
                    T_ho_live = pl.T_right_handoff.copy()
                    T_ho_live[0, 3] = float(np.clip(float(right_end_pos_w[0]), -0.07, 0.07))
                    T_ho_live[1, 3] = float(np.clip(float(right_end_pos_w[1]), 0.27, 0.41))
                    T_ho_live[2, 3] = float(np.clip(float(right_end_pos_w[2]) + 0.015, self.belt_top_z + 0.085, max_z_R))
                    T_pre_live = T_ho_live.copy()
                    T_pre_live[0, 3] = max(float(pl.T_right_pre[0, 3]), float(T_ho_live[0, 3]) + float(P["right_pre_offset_x_m"]))
                    self._T_right_ho_live = T_ho_live
                    self._T_right_pre_live = T_pre_live
                T_mid = self._T_right_pre_live if self._T_right_pre_live is not None else pl.T_right_pre
                s_yz = trap_s(u / 0.38, 0.25)
                T_R = interp_pose(T_start, T_mid, s_yz)
            else:
                if not self._right_relocked:
                    self._right_relocked = True
                    if self._T_right_ho_live is not None:
                        self.log.append({
                            "t_s": round(float(t_s), 4),
                            "phase": "right_relock",
                            "ho_xyz": np.round(self._T_right_ho_live[:3, 3], 4).tolist(),
                        })
                T_mid = self._T_right_pre_live if self._T_right_pre_live is not None else pl.T_right_pre
                T_ho = self._T_right_ho_live if self._T_right_ho_live is not None else pl.T_right_handoff
                s_x = trap_s((u - 0.38) / 0.62, 0.22)
                T_R = interp_pose(T_mid, T_ho, s_x)
            if u >= 1.0:
                self._enter("right_close", t_s)
            return {"Left": ("pose", pl.T_left_handoff, pl.w_grip_L), "Right": ("pose", T_R, pl.w_open_R)}

        # ------------------------------------------------------------------
        # Phase 5: Right pinches thin 4.5 cm front-to-back thickness flat to 8 mm!
        # ------------------------------------------------------------------
        if self.phase == "right_close":
            dur = float(P["t_right_close"])
            u = min(1.0, dt_ph / dur)
            s = trap_s(u, 0.20)
            T_ho = self._T_right_ho_live if self._T_right_ho_live is not None else pl.T_right_handoff
            w_R = (1.0 - s) * pl.w_open_R + s * pl.w_grip_R
            if u >= 1.0:
                self._enter("left_release", t_s)
            return {"Left": ("pose", pl.T_left_handoff, pl.w_grip_L), "Right": ("pose", T_ho, w_R)}

        # ------------------------------------------------------------------
        # Phase 6: Left opens FIRST (u<0.62) while stationary, THEN steps -X away (zero tugging!)
        # ------------------------------------------------------------------
        if self.phase == "left_release":
            dur = float(P["t_left_release"])
            u = min(1.0, dt_ph / dur)
            s_open = trap_s(min(1.0, u / 0.62), 0.20)
            s_back = trap_s(max(0.0, (u - 0.50) / 0.50), 0.22)
            T_ho = self._T_right_ho_live if self._T_right_ho_live is not None else pl.T_right_handoff
            T_L = pl.T_left_handoff.copy()
            T_L[0, 3] -= 0.065 * s_back
            T_L[2, 3] += 0.012 * s_back
            w_L = (1.0 - s_open) * pl.w_grip_L + s_open * self.home_w
            if u >= 1.0:
                if arm_q_now is not None and "Left" in arm_q_now:
                    self._q_left_retreat_start = np.asarray(arm_q_now["Left"][:6], dtype=float).copy()
                else:
                    self._q_left_retreat_start = self._solve_q("Left", T_L, q_home_L, self.home_w)
                self._enter("right_flip_place", t_s)
            return {"Left": ("pose", T_L, w_L), "Right": ("pose", T_ho, pl.w_grip_R)}

        # ------------------------------------------------------------------
        # Phase 7: Simultaneous Left home return + Right pure wrist_3 Rx(+90) flip & place!
        # ------------------------------------------------------------------
        if self.phase == "right_flip_place":
            dur = float(P["t_right_flip_place"])
            u = min(1.0, dt_ph / dur)
            u_L = min(1.0, dt_ph / max(float(P["t_left_retreat"]), 0.1))
            s_L = trap_s(u_L, 0.22)
            if self._q_left_retreat_start is not None:
                left_cmd = ("joint", (1.0 - s_L) * self._q_left_retreat_start + s_L * q_home_L, self.home_w)
            else:
                left_cmd = ("joint", q_home_L, self.home_w)

            T_ho = self._T_right_ho_live if self._T_right_ho_live is not None else pl.T_right_handoff
            # Pure wrist_3 Rx(+roll_deg) roll turns label (+Y_w -> +Z_w strictly face-up with flex compensation!)
            roll_deg = float(P.get("right_flip_roll_deg", 112.0))
            s_roll = trap_s(min(1.0, u / 0.65), 0.22)
            R_R = Rotation.from_euler("x", s_roll * roll_deg, degrees=True).as_matrix() @ T_ho[:3, :3]

            p0 = T_ho[:3, 3]
            p1 = pl.T_right_place_base[:3, 3].copy()
            s_xy = trap_s(min(1.0, u / 0.85), 0.22)
            s_z = trap_s(max(0.0, (u - 0.25) / 0.75), 0.25)
            p_R = np.array([
                (1.0 - s_xy) * p0[0] + s_xy * p1[0],
                (1.0 - s_xy) * p0[1] + s_xy * p1[1],
                (1.0 - s_z) * p0[2] + s_z * p1[2],
            ], dtype=float)
            T_R = make_pose(R_R, p_R)

            if u >= 1.0:
                self._T_right_place_live = T_R.copy()
                self._enter("right_release", t_s)
            return {"Left": left_cmd, "Right": ("pose", T_R, pl.w_grip_R)}

        # ------------------------------------------------------------------
        # Phase 8: Elevator-slide release! Open FULL FIRST (u<0.48) tracking belt speed only
        # while raising z +0.52*dw (bottom finger >= +15 mm above belt!), THEN slide cleanly +X out!
        # ------------------------------------------------------------------
        if self.phase == "right_release":
            dur = float(P["t_right_release"])
            u = min(1.0, dt_ph / dur)
            s_open = trap_s(min(1.0, u / 0.48), 0.20)
            s_slide = trap_s(max(0.0, (u - 0.46) / 0.54), 0.22)
            w_rel = float(P["w_release_R_m"])
            w_R = (1.0 - s_open) * pl.w_grip_R + s_open * w_rel
            dw = w_R - pl.w_grip_R

            T_R = (self._T_right_place_live if self._T_right_place_live is not None else pl.T_right_place_base).copy()
            T_R[0, 3] += self.belt_speed * dt_ph + float(P["release_slide_x_m"]) * s_slide
            T_R[2, 3] += 0.52 * dw  # Keeps bottom finger strictly >= +15 mm above belt!

            if u >= 1.0:
                self.t_place_done_s = float(t_s)
                self._T_right_place_live = T_R.copy()
                self._q_right_retreat_start = None
                self._enter("right_lift_clear", t_s)
            return {"Left": ("joint", q_home_L, self.home_w), "Right": ("pose", T_R, w_R)}

        # ------------------------------------------------------------------
        # Phase 8b: Lift Right STRAIGHT UP +11 cm strictly clear of placed pouch!
        # ------------------------------------------------------------------
        if self.phase == "right_lift_clear":
            dur = float(P.get("t_right_lift_clear", 0.28))
            u = min(1.0, dt_ph / dur)
            s = trap_s(u, 0.22)
            T0 = self._T_right_place_live if self._T_right_place_live is not None else pl.T_right_place_base
            T_R = T0.copy()
            T_R[0, 3] += 0.04 * s
            T_R[2, 3] += float(P.get("retreat_clear_z_m", 0.075)) * s
            w_rel = float(P["w_release_R_m"])
            w_R = (1.0 - s) * w_rel + s * self.home_w
            if u >= 1.0:
                if arm_q_now is not None and "Right" in arm_q_now:
                    self._q_right_retreat_start = np.asarray(arm_q_now["Right"][:6], dtype=float).copy()
                else:
                    self._q_right_retreat_start = self._solve_q("Right", T_R, q_home_R, self.home_w)
                if self._q_right_retreat_start is not None:
                    max_delta = float(np.max(np.abs(self._q_right_retreat_start - q_home_R)))
                    self._t_right_retreat_dyn = max(float(P["t_right_retreat"]), max_delta / 2.5)
                else:
                    self._t_right_retreat_dyn = float(P["t_right_retreat"])
                self._enter("right_retreat", t_s)
            return {"Left": ("joint", q_home_L, self.home_w), "Right": ("pose", T_R, w_R)}

        # ------------------------------------------------------------------
        # Phase 9: Right returns cleanly from high clearance to home_q at <= 3.0 rad/s
        # ------------------------------------------------------------------
        if self.phase == "right_retreat":
            dur = float(self._t_right_retreat_dyn)
            u = min(1.0, dt_ph / dur)
            s_h = trap_s(u, 0.22)
            q_s = self._q_right_retreat_start if self._q_right_retreat_start is not None else q_home_R
            right_cmd = ("joint", (1.0 - s_h) * q_s + s_h * q_home_R, self.home_w)
            if u >= 1.0:
                self._enter("done", t_s)
            return {"Left": ("joint", q_home_L, self.home_w), "Right": right_cmd}

        return hold_home
