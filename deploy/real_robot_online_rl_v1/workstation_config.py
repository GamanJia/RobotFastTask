"""Single-source-of-truth Real-Robot Workstation Calibration & Safety Config."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np

KIT_ROOT = Path(__file__).resolve().parent
DEFAULT_CALIB_PATH = KIT_ROOT / "default_workstation_calib.json"


@dataclass
class CameraCalibration:
    width: int = 640
    height: int = 480
    fx: float = 465.6028747558594
    fy: float = 465.6028747558594
    cx: float = 320.0
    cy: float = 240.0
    dist_coeffs: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    # False for Isaac Sim OpenGL-like convention; True for standard OpenCV solvePnP (+X right, +Y down, +Z forward)
    opencv_convention: bool = False
    r_c2w: list[list[float]] = field(
        default_factory=lambda: [
            [-1.0, 0.0, 0.0],
            [0.0, -0.6770565, 0.7359310],
            [0.0, 0.7359310, 0.6770565],
        ]
    )
    t_c2w: list[float] = field(default_factory=lambda: [0.0, 0.80, 1.48])
    jev_roi_xyxy: list[int] = field(default_factory=lambda: [0, 112, 640, 432])


@dataclass
class BeltCalibration:
    top_z_m: float = 1.020
    center_y_m: float = 0.370
    width_y_m: float = 0.380
    length_x_m: float = 4.000
    center_x_m: float = 0.000
    speed_m_s: float = 0.12
    trigger_x_m: float = -0.405
    # Continuous-stream entry trigger window & debounce (prevents premature half-cropped or double triggers!)
    entry_x_min_m: float = -0.330
    entry_x_max_m: float = -0.220
    trigger_cooldown_s: float = 2.0
    min_parallax_frames: int = 4
    # Foreground segmentation: 'bg_model' (belt-color-agnostic Lab median/MAD) or 'hsv_green' (legacy sim fallback)
    seg_mode: str = "bg_model"
    bg_model_path: str = "belt_bg_model.npz"
    bg_lab_thresh: float = 18.0
    bg_chroma_thresh: float = 12.0


@dataclass
class RobotCalibration:
    base_left_xyz: list[float] = field(default_factory=lambda: [-0.360, 0.020, 0.932])
    base_right_xyz: list[float] = field(default_factory=lambda: [0.360, 0.020, 0.932])
    base_left_rpy_deg: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    base_right_rpy_deg: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    gripper_min_m: float = 0.000
    gripper_max_m: float = 0.145
    home_q_left: list[float] = field(default_factory=lambda: [0.6606, -1.6588, 0.8682, -0.7802, -1.5708, -0.9101])
    home_q_right: list[float] = field(default_factory=lambda: [1.5139, -1.6588, 0.8682, -0.7802, -1.5708, -0.0569])
    home_width_cloth_m: float = 0.070
    home_width_parcel_m: float = 0.140


@dataclass
class SafetyConfig:
    control_hz: float = 30.0
    fk_guard_mm: float = 14.0          # Conservative real-robot default (sim was 12.8 mm)
    safety_stop_mm: float = 9.0        # Hard stop floor above belt (sim was 7.5 mm)
    max_joint_vel_rad_s: float = 1.80  # Commissioning limit; raise to 2.30 after verification
    max_joint_acc_rad_s2: float = 8.0
    max_near_belt_descent_mm: float = 10.0
    dry_run: bool = True               # SAFE DEFAULT: compute & log without energizing motion until False
    border_margin_px: int = 12         # Reject post-action reward frames clipped by FOV border
    save_debug_snaps: bool = True      # Save pre/post annotated snapshots for commissioning & live demo
    debug_snap_dir: str = "debug_snaps"


@dataclass
class RealPhysicsConfig:
    # Cloth real 1g gravity & parallel-jaw friction settings (NO sim attach!)
    cloth_fling_preset_long: str = "real_1g_long"
    cloth_fling_preset_short: str = "real_1g_short"
    cloth_close_dwell_s: float = 0.12
    cloth_grasp_min_width_m: float = 0.0004   # Below this means pads closed completely empty (whiff)
    cloth_grasp_max_width_m: float = 0.0100   # Above this means pads failed to close on fabric
    cloth_flat_area_long_m2: float = 0.088    # Calibrated via calibrate_station.py --calibrate-flat-cloth
    cloth_flat_area_short_m2: float = 0.056
    # Parcel real-friction offsets (NO V3PadHinge sim proxy!)
    parcel_soft_bite_offset_m: float = 0.000
    parcel_soft_z_offset_m: float = 0.002
    parcel_soft_close_width_m: float = 0.008
    parcel_hard_bite_offset_m: float = 0.000
    parcel_hard_z_offset_m: float = 0.002
    parcel_hard_close_width_m: float = 0.016
    parcel_cadence_scale: float = 1.05
    # Online risk-aware adaptation settings
    online_adapt_enabled: bool = False
    online_mode: str = "deploy_lcb"           # 'deploy_lcb' or 'explore_ucb'
    cloth_lcb_beta_epi: float = 0.10
    cloth_lcb_beta_obs: float = 0.15
    parcel_lcb_beta_epi: float = 0.80
    # Sim-to-real prior discount so 30-50 real 1g trials reach 65-75% weight instead of being drowned out by sim!
    real_prior_discount_cloth: float = 0.15
    real_prior_discount_parcel: float = 0.25


@dataclass
class WorkstationConfig:
    camera: CameraCalibration = field(default_factory=CameraCalibration)
    belt: BeltCalibration = field(default_factory=BeltCalibration)
    robot: RobotCalibration = field(default_factory=RobotCalibration)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    physics: RealPhysicsConfig = field(default_factory=RealPhysicsConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path | None = None) -> "WorkstationConfig":
        p = Path(path) if path is not None else DEFAULT_CALIB_PATH
        if not p.exists():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            camera=CameraCalibration(**raw.get("camera", {})),
            belt=BeltCalibration(**raw.get("belt", {})),
            robot=RobotCalibration(**raw.get("robot", {})),
            safety=SafetyConfig(**raw.get("safety", {})),
            physics=RealPhysicsConfig(**raw.get("physics", {})),
        )

    def home_cmd14(self, mode: str = "parcel") -> np.ndarray:
        w = self.robot.home_width_cloth_m if mode == "cloth" else self.robot.home_width_parcel_m
        return np.array(
            [*self.robot.home_q_left, w, *self.robot.home_q_right, w],
            dtype=np.float64,
        )


if __name__ == "__main__":
    cfg = WorkstationConfig()
    out = cfg.save(DEFAULT_CALIB_PATH)
    print(f"Saved default workstation calibration to {out}")
