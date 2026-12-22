"""100% Pure-RGB + Encoder Automatic Real-Robot Reward Evaluator (ZERO simulator state!).

Enables live on-robot 1g physics & real-friction online adaptation without a 3D simulator teacher:
  - Cloth reward: post-fling pure-RGB foreground area normalized by calibrated flat area minus whiff penalty.
  - Parcel reward: Visual Jev Q3 QR-up check + post-flip RGB belt lateral margin + joint speed & FK safety.
  - Full-FOV + Window Border-Clip Guard: rejects partially exited / FOV-cropped / window-cropped frames
    (`valid_for_rl=False`) so truncated area measurements NEVER corrupt the online residual head!
"""
from __future__ import annotations

from typing import Any

import numpy as np

from real_perception import RealBeltPerception
from workstation_config import WorkstationConfig


def _check_border_clip(
    mask: np.ndarray,
    perception: RealBeltPerception,
    x_window: tuple[float, float],
    margin_px: int,
    x_margin_m: float = 0.012,
) -> bool:
    """Return True if foreground touches camera left/right FOV border OR the evaluation x_window cut."""
    if not np.any(mask):
        return False
    _, xs = np.where(mask)
    W = int(mask.shape[1])
    m = max(1, int(margin_px))
    if int(xs.min()) <= m or int(xs.max()) >= (W - 1 - m):
        return True
    wxs = perception.cam.wx[mask]
    if float(wxs.min()) <= float(x_window[0]) + x_margin_m or float(wxs.max()) >= float(x_window[1]) - x_margin_m:
        return True
    return False


def evaluate_real_cloth_reward(
    post_rgb: np.ndarray,
    measured_grasp_width_left_m: float,
    measured_grasp_width_right_m: float,
    is_long: bool,
    cfg: WorkstationConfig,
    perception: RealBeltPerception,
    min_fk_clearance_mm: float = 20.0,
) -> dict[str, Any]:
    """Compute pure-visual + encoder cloth scalar reward in [0.0, 1.0] with FOV & window border-clip guard."""
    p = cfg.physics
    lo_w = float(p.cloth_grasp_min_width_m)
    hi_w = float(p.cloth_grasp_max_width_m)
    left_ok = lo_w <= float(measured_grasp_width_left_m) <= hi_w
    right_ok = lo_w <= float(measured_grasp_width_right_m) <= hi_w
    strict_dual_grasp = bool(left_ok and right_ok)

    static_table = abs(float(cfg.belt.speed_m_s)) < 0.015
    x_win = (-0.45, 0.45) if static_table else (-0.38, 0.58)
    area_m2, n_px, mask = perception.measure_cloth_area_m2(post_rgb, x_window=x_win)
    # Also check un-windowed belt mask so a garment straddling x_win or camera edge is always caught!
    full_mask = perception.segment_foreground(post_rgb, x_window=(-0.80, 0.80), min_pixels=400)
    border_clipped = (
        _check_border_clip(mask, perception, x_win, cfg.safety.border_margin_px)
        or _check_border_clip(full_mask, perception, (-0.80, 0.80), cfg.safety.border_margin_px)
    )
    flat_ref = float(p.cloth_flat_area_long_m2 if is_long else p.cloth_flat_area_short_m2)
    visual_cov = float(np.clip(area_m2 / max(flat_ref, 1e-4), 0.0, 1.0))

    safe_ok = float(min_fk_clearance_mm) >= float(cfg.safety.safety_stop_mm)
    valid_for_rl = True
    reject_reason: str | None = None

    if not safe_ok:
        reward = 0.0
    elif not strict_dual_grasp:
        reward = 0.10
    elif n_px < 400:
        reward = visual_cov
        valid_for_rl = False
        reject_reason = "garment_exited_fov"
    elif border_clipped:
        reward = visual_cov
        valid_for_rl = False
        reject_reason = "border_clipped"
    else:
        reward = visual_cov

    return {
        "reward": float(reward),
        "visual_cov": float(visual_cov),
        "area_m2": float(area_m2),
        "n_px": int(n_px),
        "strict_dual_grasp": strict_dual_grasp,
        "left_ok": left_ok,
        "right_ok": right_ok,
        "safe_ok": safe_ok,
        "border_clipped": bool(border_clipped),
        "valid_for_rl": bool(valid_for_rl),
        "reject_reason": reject_reason,
    }


def evaluate_real_parcel_reward(
    post_rgb: np.ndarray,
    kind: str,
    jev_qr_up: bool,
    peak_joint_vel_rad_s: float,
    min_fk_clearance_mm: float,
    cfg: WorkstationConfig,
    perception: RealBeltPerception,
) -> dict[str, Any]:
    """Compute pure-visual + Jev Q3 + proprioception parcel flip scalar reward with border-clip guard."""
    static_table = abs(float(cfg.belt.speed_m_s)) < 0.015
    x_win = (-0.42, 0.42) if static_table else (-0.25, 0.65)
    mask = perception.segment_foreground(post_rgb, x_window=x_win, min_pixels=800)
    border_clipped = _check_border_clip(mask, perception, x_win, cfg.safety.border_margin_px)
    det = perception.detect_parcel(post_rgb, kind=kind, x_window=x_win, min_pixels=800)
    safe_clr = float(min_fk_clearance_mm) >= float(cfg.safety.safety_stop_mm)
    margin_y = min(det.y_margin_lo, det.y_margin_hi) if det.valid else -0.05
    on_belt = bool(det.valid and margin_y >= 0.005)

    r = 0.0
    r += 10.0 if bool(jev_qr_up) else -2.0
    r += 2.5 if on_belt else -6.0
    r += float(np.clip(margin_y * 20.0, -2.0, 1.5))
    if not safe_clr:
        r -= 8.0
    excess_vel = max(0.0, float(peak_joint_vel_rad_s) - 2.30)
    r -= 1.5 * excess_vel

    valid_for_rl = True
    reject_reason: str | None = None
    if border_clipped:
        valid_for_rl = False
        reject_reason = "border_clipped"
    elif not det.valid and bool(jev_qr_up):
        valid_for_rl = False
        reject_reason = "parcel_exited_fov"

    return {
        "reward": float(r),
        "jev_qr_up": bool(jev_qr_up),
        "on_belt": on_belt,
        "margin_y_m": float(margin_y),
        "safe_clr": safe_clr,
        "peak_joint_vel_rad_s": float(peak_joint_vel_rad_s),
        "border_clipped": bool(border_clipped),
        "valid_for_rl": bool(valid_for_rl),
        "reject_reason": reject_reason,
    }
