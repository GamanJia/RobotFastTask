#!/usr/bin/env python3
"""Real-Robot Commissioning & Calibration CLI for UR3 Dual-Arm Conveyor Online RL.

Usage examples:
  1) Capture empty-belt background model from recorded video or D435i:
       python3 calibrate_station.py --calib workstation_calib.json --capture-bg --video empty_belt.mp4 --n-frames 30
  2) Solve camera-to-world extrinsics (R_c2w, t_c2w) via OpenCV solvePnP from >=4 belt markers:
       python3 calibrate_station.py --calib workstation_calib.json --solve-extrinsics markers.json
  3) Calibrate flat reference garment area (m^2) for pure-RGB real-robot online RL reward:
       python3 calibrate_station.py --calib workstation_calib.json --calibrate-flat-cloth long --image flat_long.png
  4) Verify real Home pose & FK clearance above calibrated belt_top_z before energizing robots:
       python3 calibrate_station.py --calib workstation_calib.json --verify-fk
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from real_perception import BeltBackgroundModel, RealBeltPerception
from ur3_pure_kinematics import ConfigurableUR3FKGuard
from workstation_config import DEFAULT_CALIB_PATH, WorkstationConfig


def load_frames_from_video_or_d435i(video_path: str | None, n_frames: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    if video_path:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n_frames
        idxs = set(np.linspace(0, max(total - 1, 0), min(n_frames, max(total, 1)), dtype=int).tolist())
        i = 0
        while len(frames) < n_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if i in idxs or total <= n_frames:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            i += 1
        cap.release()
    else:
        import pyrealsense2 as rs  # real D435i driver
        pipe = rs.pipeline()
        rcfg = rs.config()
        rcfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
        pipe.start(rcfg)
        try:
            for _ in range(15):
                pipe.wait_for_frames()
            while len(frames) < n_frames:
                fs = pipe.wait_for_frames()
                cf = fs.get_color_frame()
                if cf:
                    frames.append(np.asanyarray(cf.get_data()).copy())
        finally:
            pipe.stop()
    if len(frames) < 3:
        raise RuntimeError(f"Captured only {len(frames)} frames; need >= 3")
    return frames


def solve_camera_extrinsics(cfg: WorkstationConfig, markers_json: Path) -> dict[str, Any]:
    """Solve R_c2w, t_c2w (OpenCV convention) from >=4 world-to-pixel belt markers and check reproj error."""
    raw = json.loads(markers_json.read_text(encoding="utf-8"))
    pts_w = np.asarray(raw["world_xyz_m"], dtype=np.float64).reshape(-1, 3)
    pts_uv = np.asarray(raw["pixel_uv"], dtype=np.float64).reshape(-1, 2)
    if pts_w.shape[0] < 4:
        raise ValueError("Need at least 4 non-collinear marker correspondences for solvePnP")
    K = np.array(
        [[cfg.camera.fx, 0.0, cfg.camera.cx], [0.0, cfg.camera.fy, cfg.camera.cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.asarray(cfg.camera.dist_coeffs, dtype=np.float64).reshape(-1)
    # SQPNP is globally optimal for BOTH coplanar belt markers AND 3D markers; refine with LM!
    flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(pts_w, pts_uv, K, dist, flags=flag)
    if not ok:
        raise RuntimeError("cv2.solvePnP failed to converge")
    ok, rvec, tvec = cv2.solvePnP(pts_w, pts_uv, K, dist, rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    R_w2c, _ = cv2.Rodrigues(rvec)
    t_w2c = tvec.reshape(3)
    R_c2w = R_w2c.T
    t_c2w = -R_c2w @ t_w2c

    proj, _ = cv2.projectPoints(pts_w, rvec, tvec, K, dist)
    reproj_err = np.linalg.norm(proj.reshape(-1, 2) - pts_uv, axis=1)
    mean_err = float(np.mean(reproj_err))
    max_err = float(np.max(reproj_err))

    cfg.camera.opencv_convention = True
    cfg.camera.r_c2w = R_c2w.tolist()
    cfg.camera.t_c2w = t_c2w.tolist()
    return {"mean_reproj_px": mean_err, "max_reproj_px": max_err, "t_c2w": t_c2w.tolist(), "passed_1_5px": max_err < 1.5}


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-Robot Workstation Calibration CLI")
    ap.add_argument("--calib", type=str, default=str(DEFAULT_CALIB_PATH))
    ap.add_argument("--capture-bg", action="store_true")
    ap.add_argument("--video", type=str, default=None, help="Optional empty-belt video (omit to capture live D435i)")
    ap.add_argument("--n-frames", type=int, default=30)
    ap.add_argument("--solve-extrinsics", type=str, default=None, help="JSON with world_xyz_m & pixel_uv")
    ap.add_argument("--calibrate-flat-cloth", choices=["long", "short"], default=None)
    ap.add_argument("--image", type=str, default=None, help="RGB image of flat cloth for area calibration")
    ap.add_argument("--verify-fk", action="store_true")
    args = ap.parse_args()

    calib_path = Path(args.calib)
    cfg = WorkstationConfig.load(calib_path)

    if args.capture_bg:
        frames = load_frames_from_video_or_d435i(args.video, args.n_frames)
        bg = BeltBackgroundModel.fit_from_frames(
            frames, lab_thresh=cfg.belt.bg_lab_thresh, chroma_thresh=cfg.belt.bg_chroma_thresh
        )
        bg_out = Path(cfg.belt.bg_model_path)
        if not bg_out.is_absolute():
            bg_out = calib_path.parent / bg_out
        bg.save(bg_out)
        cfg.belt.seg_mode = "bg_model"
        cfg.save(calib_path)
        print(f"[OK] Saved empty-belt background model ({len(frames)} frames) -> {bg_out}")

    if args.solve_extrinsics:
        rep = solve_camera_extrinsics(cfg, Path(args.solve_extrinsics))
        cfg.save(calib_path)
        print(f"[OK] Solved camera extrinsics: mean={rep['mean_reproj_px']:.3f}px max={rep['max_reproj_px']:.3f}px t_c2w={np.round(rep['t_c2w'], 4).tolist()}")
        if not rep["passed_1_5px"]:
            print("[WARN] Max reprojection error >= 1.5 px! Recheck marker coordinates before running robots.")

    if args.calibrate_flat_cloth:
        if not args.image:
            raise SystemExit("--image is required with --calibrate-flat-cloth")
        bgr = cv2.imread(args.image)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        perc = RealBeltPerception(cfg)
        area_m2, n_px, _ = perc.measure_cloth_area_m2(rgb, x_window=(-0.45, 0.45))
        if args.calibrate_flat_cloth == "long":
            cfg.physics.cloth_flat_area_long_m2 = area_m2
        else:
            cfg.physics.cloth_flat_area_short_m2 = area_m2
        cfg.save(calib_path)
        print(f"[OK] Calibrated flat {args.calibrate_flat_cloth} cloth area = {area_m2:.4f} m^2 ({n_px} px)")

    if args.verify_fk:
        guard = ConfigurableUR3FKGuard(cfg)
        for mode in ("cloth", "parcel"):
            clr = guard.min_clearance_mm(cfg.home_cmd14(mode))
            status = "PASS" if clr >= cfg.safety.fk_guard_mm else "FAIL"
            print(f"[FK {status}] Home({mode}) clearance above belt_top_z={cfg.belt.top_z_m:.4f}m: {clr:.2f} mm (guard >= {cfg.safety.fk_guard_mm:.1f} mm)")


if __name__ == "__main__":
    main()
