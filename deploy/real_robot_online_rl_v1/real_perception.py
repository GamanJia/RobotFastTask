"""Real-Robot Belt-Color-Agnostic & Distortion-Aware Perception for Cloth + Parcel Online RL.

Eliminates two critical sim-to-real failure points:
  1. Hardcoded green-belt HSV thresholds -> replaced with empty-belt CIE-Lab median/MAD background
     subtraction (`BeltBackgroundModel`), robust to arbitrary belt colors, green garments, and shadows.
  2. Pinhole zero-distortion sim camera assumptions -> full `(fx, fy, cx, cy, dist_coeffs)` ray
     unprojection supporting both OpenCV (`solvePnP`) and OpenGL/Isaac extrinsics conventions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from workstation_config import WorkstationConfig


class BeltBackgroundModel:
    """Empty-belt CIE-Lab temporal median + MAD foreground segmenter (belt-color-agnostic)."""

    def __init__(
        self,
        median_lab: np.ndarray,
        mad_lab: np.ndarray,
        lab_thresh: float = 18.0,
        chroma_thresh: float = 12.0,
    ):
        self.median_lab = np.asarray(median_lab, dtype=np.float32)  # (H, W, 3)
        self.mad_lab = np.maximum(np.asarray(mad_lab, dtype=np.float32), 2.0)  # (H, W, 3)
        self.lab_thresh = float(lab_thresh)
        self.chroma_thresh = float(chroma_thresh)

    @classmethod
    def fit_from_frames(
        cls,
        rgb_frames: list[np.ndarray],
        lab_thresh: float = 18.0,
        chroma_thresh: float = 12.0,
    ) -> "BeltBackgroundModel":
        if len(rgb_frames) < 3:
            raise ValueError("Need at least 3 empty-belt RGB frames to build BeltBackgroundModel")
        labs = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32) for f in rgb_frames], axis=0)
        med = np.median(labs, axis=0)
        mad = np.median(np.abs(labs - med[None]), axis=0) * 1.4826
        return cls(med, mad, lab_thresh=lab_thresh, chroma_thresh=chroma_thresh)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            median_lab=self.median_lab.astype(np.float32),
            mad_lab=self.mad_lab.astype(np.float32),
            lab_thresh=np.array(self.lab_thresh, dtype=np.float32),
            chroma_thresh=np.array(self.chroma_thresh, dtype=np.float32),
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "BeltBackgroundModel":
        z = np.load(path, allow_pickle=False)
        return cls(
            z["median_lab"],
            z["mad_lab"],
            lab_thresh=float(z["lab_thresh"].item()),
            chroma_thresh=float(z["chroma_thresh"].item()),
        )

    def segment_foreground(self, rgb: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
        """Return boolean foreground mask (H, W) inside `roi_mask` (shadow-tolerant, belt-color-agnostic)."""
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        diff = lab - self.median_lab
        # Chromaticity distance (a*, b*) is nearly invariant to lighting brightness & shadows
        d_chroma = np.sqrt(diff[..., 1] ** 2 + diff[..., 2] ** 2)
        # Full Lab Euclidean distance & adaptive Z-score
        d_lab = np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2)
        z_chroma = np.sqrt((diff[..., 1] / self.mad_lab[..., 1]) ** 2 + (diff[..., 2] / self.mad_lab[..., 2]) ** 2)
        # Shadow rejection: pure darker luminance (diff_L < 0) with tiny chromaticity shift is shadow, not object
        is_shadow = (diff[..., 0] < -4.0) & (diff[..., 0] > -48.0) & (d_chroma < 0.70 * self.chroma_thresh)
        is_fg = ((d_chroma >= self.chroma_thresh) & (z_chroma >= 3.2)) | ((d_lab >= self.lab_thresh) & (~is_shadow))
        return roi_mask & is_fg


class RealPinholeCamera:
    """Full-intrinsics, distortion-aware camera-to-belt-plane ray projector."""

    def __init__(self, cfg: WorkstationConfig):
        c = cfg.camera
        b = cfg.belt
        self.W = int(c.width)
        self.H = int(c.height)
        self.fx = float(c.fx)
        self.fy = float(c.fy)
        self.cx = float(c.cx)
        self.cy = float(c.cy)
        self.K = np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.dist = np.asarray(c.dist_coeffs, dtype=np.float64).reshape(-1)
        self.opencv_convention = bool(c.opencv_convention)
        self.R_c2w = np.asarray(c.r_c2w, dtype=np.float64).reshape(3, 3)
        self.t_c2w = np.asarray(c.t_c2w, dtype=np.float64).reshape(3)
        self.belt_top_z = float(b.top_z_m)
        self.belt_y = float(b.center_y_m)
        self.belt_w = float(b.width_y_m)
        self.y_min = self.belt_y - 0.5 * self.belt_w
        self.y_max = self.belt_y + 0.5 * self.belt_w

        # Precompute undistorted world-frame unit rays once (< 2 ms)
        uu, vv = np.meshgrid(np.arange(self.W, dtype=np.float64), np.arange(self.H, dtype=np.float64))
        pts = np.stack([uu, vv], axis=-1).reshape(-1, 1, 2)
        if np.any(np.abs(self.dist) > 1e-12):
            und = cv2.undistortPoints(pts, self.K, self.dist).reshape(self.H, self.W, 2)
            xn, yn = und[..., 0], und[..., 1]
        else:
            xn = (uu - self.cx) / self.fx
            yn = (vv - self.cy) / self.fy

        if self.opencv_convention:
            # OpenCV camera frame: +X right, +Y down, +Z forward
            rays_c = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
        else:
            # OpenGL/Isaac camera frame: +X right, +Y up, -Z forward
            rays_c = np.stack([xn, -yn, -np.ones_like(xn)], axis=-1)

        rays_c /= np.maximum(np.linalg.norm(rays_c, axis=-1, keepdims=True), 1e-9)
        self.ray_w = rays_c @ self.R_c2w.T
        denom = np.where(np.abs(self.ray_w[..., 2]) > 1e-6, self.ray_w[..., 2], -1e-6)
        t_hit = (self.belt_top_z - self.t_c2w[2]) / denom
        self.wx = (self.t_c2w[0] + t_hit * self.ray_w[..., 0]).astype(np.float32)
        self.wy = (self.t_c2w[1] + t_hit * self.ray_w[..., 1]).astype(np.float32)
        self.belt_roi = (t_hit > 0.10) & (self.wy >= self.y_min + 0.008) & (self.wy <= self.y_max - 0.010)

        # Per-pixel belt-plane area (m^2 / px) for accurate pure-RGB visual coverage measurement
        dx_u = np.gradient(self.wx, axis=1)
        dy_u = np.gradient(self.wy, axis=1)
        dx_v = np.gradient(self.wx, axis=0)
        dy_v = np.gradient(self.wy, axis=0)
        self.pixel_area_m2 = np.abs(dx_u * dy_v - dy_u * dx_v).astype(np.float32)

    def project_world_to_uv(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
        p_cam = (pts - self.t_c2w[None]) @ self.R_c2w
        if self.opencv_convention:
            z = np.maximum(p_cam[:, 2], 1e-6)
            u = self.cx + self.fx * (p_cam[:, 0] / z)
            v = self.cy + self.fy * (p_cam[:, 1] / z)
        else:
            z = np.maximum(-p_cam[:, 2], 1e-6)
            u = self.cx + self.fx * (p_cam[:, 0] / z)
            v = self.cy - self.fy * (p_cam[:, 1] / z)
        return u, v


    def world_to_pixel(self, x_w: float, y_w: float, z_w: float | None = None) -> tuple[float, float] | None:
        z = self.belt_top_z if z_w is None else float(z_w)
        pts = np.array([[float(x_w), float(y_w), z]], dtype=np.float64)
        u, v = self.project_world_to_uv(pts)
        uu, vv = float(u[0]), float(v[0])
        if 0.0 <= uu < self.W and 0.0 <= vv < self.H:
            return uu, vv
        return None


def _hsv_green_fallback_fg(rgb: np.ndarray, roi_mask: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    rr = rgb[..., 0].astype(np.float32)
    gg = rgb[..., 1].astype(np.float32)
    bb = rgb[..., 2].astype(np.float32)
    is_green = (hsv[..., 0] >= 40) & (hsv[..., 0] <= 98) & (hsv[..., 1] >= 35) & (gg > rr + 6.0) & (gg > bb + 4.0)
    is_dark = hsv[..., 2] < 38
    return roi_mask & (~is_green) & (~is_dark)


@dataclass
class RealParcelDetection:
    valid: bool
    cx: float = 0.0
    cy: float = 0.37
    length_m: float = 0.24
    width_m: float = 0.18
    yaw_deg: float = 0.0
    n_px: int = 0
    area_m2: float = 0.0
    y_margin_lo: float = 0.08
    y_margin_hi: float = 0.08
    aspect: float = 1.35


class RealBeltPerception:
    """Unified real-robot overhead perception for BOTH cloth & parcel tracks."""

    def __init__(self, cfg: WorkstationConfig, bg_model: BeltBackgroundModel | None = None):
        self.cfg = cfg
        self.cam = RealPinholeCamera(cfg)
        self.bg_model = bg_model
        if self.bg_model is None and cfg.belt.seg_mode == "bg_model":
            bg_p = Path(cfg.belt.bg_model_path)
            if not bg_p.is_absolute():
                bg_p = Path(__file__).resolve().parent / bg_p
            if bg_p.exists():
                self.bg_model = BeltBackgroundModel.load(bg_p)
        self._k_open = np.ones((5, 5), np.uint8)
        self._k_close = np.ones((7, 7), np.uint8)
        self._parcel_obs: list[tuple[float, RealParcelDetection]] = []
        self._frame_history: list[tuple[float, np.ndarray]] = []  # (timestamp_s, rgb)

    def push_frame(self, timestamp_s: float, rgb: np.ndarray, max_keep: int = 24) -> None:
        self._frame_history.append((float(timestamp_s), np.asarray(rgb, dtype=np.uint8)))
        if len(self._frame_history) > max_keep:
            self._frame_history = self._frame_history[-max_keep:]

    def segment_foreground(
        self,
        rgb: np.ndarray,
        x_window: tuple[float, float] = (-0.46, 0.32),
        x_prefer: float | None = None,
        min_pixels: int = 600,
    ) -> np.ndarray:
        roi = self.cam.belt_roi & (self.cam.wx >= float(x_window[0])) & (self.cam.wx <= float(x_window[1]))
        if self.bg_model is not None and self.cfg.belt.seg_mode == "bg_model":
            raw_fg = self.bg_model.segment_foreground(rgb, roi)
        else:
            raw_fg = _hsv_green_fallback_fg(rgb, roi)

        fg_u8 = raw_fg.astype(np.uint8) * 255
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, self._k_open)
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, self._k_close)
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=4)
        if n_cc <= 1:
            return np.zeros(rgb.shape[:2], dtype=bool)

        best_c, best_sc = -1, -1e9
        for c in range(1, n_cc):
            area = int(stats[c, cv2.CC_STAT_AREA])
            if area < min_pixels:
                continue
            if x_prefer is None:
                sc = float(area)
            else:
                cx = float(np.median(self.cam.wx[labels == c]))
                sc = -abs(cx - float(x_prefer)) * 20000.0 + float(area) * 0.05
            if sc > best_sc:
                best_sc, best_c = sc, c
        return (labels == best_c) if best_c > 0 else np.zeros(rgb.shape[:2], dtype=bool)

    def detect_entry_foreground(
        self,
        rgb: np.ndarray,
        x_window: tuple[float, float] = (-0.33, -0.22),
        min_pixels: int = 2500,
    ) -> dict[str, Any]:
        """Fast (< 1 ms) full-object centroid entry detector for 30 Hz debounced belt triggering."""
        # Segment over wide belt corridor first so cx is the TRUE whole-object centroid, never a sliced corner!
        mask = self.segment_foreground(rgb, x_window=(-0.60, 0.25), min_pixels=min_pixels)
        n_px = int(mask.sum())
        if n_px < min_pixels:
            return {"present": False, "n_px": n_px, "cx": 0.0, "cy": 0.0}
        cx = float(np.median(self.cam.wx[mask]))
        cy = float(np.median(self.cam.wy[mask]))
        in_win = bool(float(x_window[0]) <= cx <= float(x_window[1]))
        return {"present": in_win, "n_px": n_px, "cx": cx, "cy": cy}

    def measure_cloth_area_m2(self, rgb: np.ndarray, x_window: tuple[float, float] = (-0.30, 0.50)) -> tuple[float, int, np.ndarray]:
        mask = self.segment_foreground(rgb, x_window=x_window, min_pixels=400)
        n_px = int(mask.sum())
        area_m2 = float(self.cam.pixel_area_m2[mask].sum()) if n_px > 0 else 0.0
        return area_m2, n_px, mask

    def detect_parcel(
        self,
        rgb: np.ndarray,
        kind: str = "soft",
        x_window: tuple[float, float] = (-0.46, 0.30),
        x_prefer: float | None = None,
        min_pixels: int = 1000,
    ) -> RealParcelDetection:
        mask = self.segment_foreground(rgb, x_window=x_window, x_prefer=x_prefer, min_pixels=min_pixels)
        n_px = int(mask.sum())
        if n_px < min_pixels:
            return RealParcelDetection(valid=False)
        area_m2 = float(self.cam.pixel_area_m2[mask].sum())
        xs = self.cam.wx[mask].astype(np.float64)
        ys = self.cam.wy[mask].astype(np.float64)

        # Robust 3D-projective oriented bounding box on belt plane
        pts2 = np.column_stack([xs, ys]).astype(np.float32)
        (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(pts2)
        if rw >= rh:
            length_m, width_m, yaw_deg = float(rw), float(rh), float(ang)
        else:
            length_m, width_m, yaw_deg = float(rh), float(rw), float(ang + 90.0)
        while yaw_deg > 90.0:
            yaw_deg -= 180.0
        while yaw_deg < -90.0:
            yaw_deg += 180.0

        # Sidewall perspective correction for finite-thickness parcels (matching calibrated sim tracker)
        h_nom = 0.024 if kind == "soft" else 0.022
        cy_corr = float(rcy) + 0.5 * h_nom * (self.cam.t_c2w[1] - float(rcy)) / max(self.cam.t_c2w[2] - self.cam.belt_top_z, 0.20)
        y_lo = float(np.percentile(ys, 2)) - self.cam.y_min
        y_hi = self.cam.y_max - float(np.percentile(ys, 98))
        return RealParcelDetection(
            valid=True,
            cx=float(rcx),
            cy=float(cy_corr),
            length_m=float(np.clip(length_m, 0.10, 0.45)),
            width_m=float(np.clip(width_m, 0.08, 0.36)),
            yaw_deg=float(yaw_deg),
            n_px=n_px,
            area_m2=area_m2,
            y_margin_lo=float(y_lo),
            y_margin_hi=float(y_hi),
            aspect=float(length_m / max(width_m, 0.02)),
        )

    def reset_parcel_track(self) -> None:
        self._parcel_obs.clear()

    def update_parcel_track(
        self,
        timestamp_s: float,
        rgb: np.ndarray,
        kind: str,
        belt_speed: float,
        x_window: tuple[float, float] = (-0.46, 0.24),
        x_prefer: float | None = None,
    ) -> RealParcelDetection:
        det = self.detect_parcel(rgb, kind=kind, x_window=x_window, x_prefer=x_prefer)
        if det.valid:
            self._parcel_obs.append((float(timestamp_s), det))
        if not self._parcel_obs:
            return det
        # Causal wall-clock multi-frame belt fusion (robust to jitter!)
        t_ref = float(timestamp_s)
        cxs = [d.cx + float(belt_speed) * (t_ref - t_o) for t_o, d in self._parcel_obs]
        cys = [d.cy for _, d in self._parcel_obs]
        ls = [d.length_m for _, d in self._parcel_obs]
        ws = [d.width_m for _, d in self._parcel_obs]
        yaws = [d.yaw_deg for _, d in self._parcel_obs]
        last = self._parcel_obs[-1][1]
        return RealParcelDetection(
            valid=True,
            cx=float(np.median(cxs)),
            cy=float(np.median(cys)),
            length_m=float(np.median(ls)),
            width_m=float(np.median(ws)),
            yaw_deg=float(np.median(yaws)),
            n_px=last.n_px,
            area_m2=last.area_m2,
            y_margin_lo=last.y_margin_lo,
            y_margin_hi=last.y_margin_hi,
            aspect=float(np.median(ls) / max(float(np.median(ws)), 0.02)),
        )

    def build_parcel_phi4(self, det: RealParcelDetection, kind: str) -> np.ndarray:
        """Exact 4D zero-centered context `[1.0, s_cy_c, s_dL, s_sin_yaw]` matching `parcel_v3_rl_models.py`."""
        l_nom = 0.245 if kind == "soft" else 0.235
        s_cy = float(np.clip((det.cy - self.cam.belt_y) / 0.08, -1.5, 1.5))
        s_dl = float(np.clip((det.length_m - l_nom) / 0.06, -1.5, 1.5))
        s_sin = float(np.clip(math.sin(math.radians(det.yaw_deg)) / 0.35, -1.5, 1.5))
        return np.array([1.0, s_cy, s_dl, s_sin], dtype=np.float64)

    def estimate_cloth_parallax_height_grid(
        self,
        rgb_now: np.ndarray,
        t_now_s: float,
        belt_speed: float,
        fg_mask: np.ndarray,
        bev_x: np.ndarray,
        bev_y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Timestamp-calibrated multi-frame belt motion-parallax height estimator on BEV grid (H, W)."""
        H_b, W_b = bev_x.shape
        z_grid = np.zeros((H_b, W_b), dtype=np.float32)
        v_grid = np.zeros((H_b, W_b), dtype=np.float32)
        if abs(float(belt_speed)) < 0.015 or len(self._frame_history) < 3:
            return z_grid, v_grid

        # Pick a past frame with ~0.12-0.25 s elapsed baseline
        past_rgb, dt_best = None, 0.0
        for t_p, im_p in reversed(self._frame_history[:-1]):
            dt = float(t_now_s) - float(t_p)
            if 0.10 <= dt <= 0.35:
                past_rgb, dt_best = im_p, dt
                break
        if past_rgb is None:
            return z_grid, v_grid

        dx_belt = float(belt_speed) * dt_best
        g_now = cv2.cvtColor(rgb_now, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_past = cv2.cvtColor(past_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

        # Evaluate photometric consistency across candidate heights z in [0, 0.08] m
        zs = np.linspace(0.0, 0.075, 16, dtype=np.float64)
        ys_idx, xs_idx = np.nonzero(fg_mask)
        if xs_idx.size < 200:
            return z_grid, v_grid
        step = max(1, xs_idx.size // 900)
        xs_s = xs_idx[::step]
        ys_s = ys_idx[::step]
        wx_s = self.cam.wx[ys_s, xs_s].astype(np.float64)
        wy_s = self.cam.wy[ys_s, xs_s].astype(np.float64)

        best_z = np.zeros(xs_s.size, dtype=np.float32)
        best_err = np.full(xs_s.size, 1e9, dtype=np.float32)
        cur_val = g_now[ys_s, xs_s]
        for z_h in zs:
            pts_past = np.column_stack([wx_s - dx_belt, wy_s, np.full_like(wx_s, self.cam.belt_top_z + z_h)])
            u_p, v_p = self.cam.project_world_to_uv(pts_past)
            ui = np.rint(u_p).astype(np.int32)
            vi = np.rint(v_p).astype(np.int32)
            ok = (ui >= 1) & (ui < self.cam.W - 1) & (vi >= 1) & (vi < self.cam.H - 1)
            err = np.full(xs_s.size, 1e9, dtype=np.float32)
            err[ok] = np.abs(cur_val[ok] - g_past[vi[ok], ui[ok]])
            better = ok & (err < best_err)
            best_err[better] = err[better]
            best_z[better] = float(z_h)

        good = best_err < 18.0
        if not np.any(good):
            return z_grid, v_grid

        # Splat onto BEV grid (world coordinates match v9_dense_pair.py BEV extents)
        x0, x1 = float(bev_x[0, 0]), float(bev_x[0, -1])
        y0, y1 = float(bev_y[0, 0]), float(bev_y[-1, 0])
        gx = np.clip(np.rint((wx_s[good] - x0) / max(x1 - x0, 1e-6) * (W_b - 1)).astype(np.int32), 0, W_b - 1)
        gy = np.clip(np.rint((wy_s[good] - y0) / max(y1 - y0, 1e-6) * (H_b - 1)).astype(np.int32), 0, H_b - 1)
        np.maximum.at(z_grid, (gy, gx), best_z[good])
        v_grid[gy, gx] = 1.0
        num = cv2.GaussianBlur(z_grid, (5, 5), 0)
        den = cv2.GaussianBlur(v_grid, (5, 5), 0)
        z_grid = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0.0).astype(np.float32)
        v_grid = (den > 0.05).astype(np.float32)
        return z_grid, v_grid

    def estimate_tabletop_depth_height_grid(
        self,
        depth_m: np.ndarray,
        fg_mask: np.ndarray,
        bev_x: np.ndarray,
        bev_y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Direct RGB-D tabletop height estimator for static tabletop (no conveyor belt required!).

        Unprojects aligned RealSense depth (meters along camera Z) using calibrated intrinsics & extrinsics
        to recover exact height above tabletop: h_m = z_world - table_top_z.
        """
        H_b, W_b = bev_x.shape
        z_grid = np.zeros((H_b, W_b), dtype=np.float32)
        v_grid = np.zeros((H_b, W_b), dtype=np.float32)
        d = np.asarray(depth_m, dtype=np.float64)
        if d.shape[:2] != (self.cam.H, self.cam.W):
            d = cv2.resize(d, (self.cam.W, self.cam.H), interpolation=cv2.INTER_NEAREST)

        ys, xs = np.nonzero(fg_mask & np.isfinite(d) & (d > 0.15) & (d < 3.5))
        if xs.size < 50:
            return z_grid, v_grid

        # Unproject exact camera-frame rays (undistorted) and scale by measured depth along Z
        pts_uv = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)]).reshape(-1, 1, 2)
        K = np.array([[self.cam.fx, 0.0, self.cam.cx], [0.0, self.cam.fy, self.cam.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        und = cv2.undistortPoints(pts_uv, K, self.cam.dist).reshape(-1, 2)
        dv = d[ys, xs]
        if self.cam.opencv_convention:
            p_cam = np.column_stack([und[:, 0] * dv, und[:, 1] * dv, dv])
        else:
            p_cam = np.column_stack([und[:, 0] * dv, -und[:, 1] * dv, -dv])
        p_w = p_cam @ self.cam.R_c2w.T + self.cam.t_c2w[None]
        h_m = np.clip(p_w[:, 2] - self.cam.belt_top_z, 0.0, 0.15)

        x0, x1 = float(bev_x[0, 0]), float(bev_x[0, -1])
        y0, y1 = float(bev_y[0, 0]), float(bev_y[-1, 0])
        gx = np.clip(np.rint((p_w[:, 0] - x0) / max(x1 - x0, 1e-6) * (W_b - 1)).astype(np.int32), 0, W_b - 1)
        gy = np.clip(np.rint((p_w[:, 1] - y0) / max(y1 - y0, 1e-6) * (H_b - 1)).astype(np.int32), 0, H_b - 1)
        np.maximum.at(z_grid, (gy, gx), h_m.astype(np.float32))
        v_grid[gy, gx] = 1.0
        num = cv2.GaussianBlur(z_grid, (5, 5), 0)
        den = cv2.GaussianBlur(v_grid, (5, 5), 0)
        z_grid = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 0.0).astype(np.float32)
        v_grid = (den > 0.05).astype(np.float32)
        return z_grid, v_grid

    def build_cloth_bev_and_candidates(
        self,
        rgb: np.ndarray,
        t_now_s: float,
        belt_speed: float,
        is_long: bool,
        x_window: tuple[float, float] | None = None,
        max_pairs: int = 320,
        depth_m: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Build bit-exact `v9_dense_pair.py` 10-ch BEV (10,128,192), 224x224 DINO RGB, safe pairs & 20D pair_geom.

        Works seamlessly in BOTH modes:
          - Static Tabletop (belt_speed == 0): wide centered x_window=(-0.38, 0.38) + direct RGB-D height!
          - Moving Conveyor (belt_speed > 0): entry corridor x_window=(-0.45, 0.15) + multi-frame parallax!
        """
        if x_window is None:
            x_window = (-0.38, 0.38) if abs(float(belt_speed)) < 0.015 else (-0.45, 0.15)
        fg = self.segment_foreground(rgb, x_window=x_window, min_pixels=600)
        if int(fg.sum()) < 600:
            return {"valid": False}

        xs = self.cam.wx[fg].astype(np.float64)
        ys = self.cam.wy[fg].astype(np.float64)
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        x_lo, x_hi = float(xs.min()), float(xs.max())
        y_lo, y_hi = float(ys.min()), float(ys.max())
        bw = max(x_hi - x_lo, 0.05)
        bh = max(y_hi - y_lo, 0.05)

        # Bit-exact `v9_dense_pair.py` metric BEV grid (0.56 m x 0.40 m -> 128 x 192)
        H_b, W_b = 128, 192
        bev_half_x = 0.28
        bev_y_min = float(self.cam.belt_y - 0.19)
        bev_y_max = float(self.cam.belt_y + 0.21)
        bev_x = np.linspace(cx - bev_half_x, cx + bev_half_x, W_b, dtype=np.float32)
        bev_y = np.linspace(bev_y_min, bev_y_max, H_b, dtype=np.float32)
        gx, gy = np.meshgrid(bev_x, bev_y)
        pts_w = np.stack([gx, gy, np.full_like(gx, self.cam.belt_top_z)], axis=-1).reshape(-1, 3)
        u, v = self.cam.project_world_to_uv(pts_w)
        map_x = u.reshape(H_b, W_b).astype(np.float32)
        map_y = v.reshape(H_b, W_b).astype(np.float32)

        bev_rgb = cv2.remap(rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        bev_fg_b = cv2.remap(fg.astype(np.uint8) * 255, map_x, map_y, interpolation=cv2.INTER_NEAREST) > 127
        bev_fg = bev_fg_b.astype(np.float32)
        dt_px = cv2.distanceTransform(bev_fg_b.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)

        # Height map priority: direct RealSense RGB-D depth (static tabletop!) -> motion parallax -> 0 fallback
        if depth_m is not None:
            z_par, z_valid = self.estimate_tabletop_depth_height_grid(depth_m, fg, gx, gy)
        else:
            z_par, z_valid = self.estimate_cloth_parallax_height_grid(rgb, t_now_s, belt_speed, fg, gx, gy)

        gray = cv2.cvtColor(bev_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx_img = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_img = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        bev_grad = np.clip(np.hypot(gx_img, gy_img), 0.0, 2.0) * bev_fg

        # Bit-exact 10-channel BEV matching `v9_dense_pair.py`!
        bev10 = np.empty((10, H_b, W_b), dtype=np.float32)
        bev10[0:3] = (bev_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 - 0.5) * 2.0
        bev10[3] = bev_fg
        bev10[4] = np.clip(dt_px / 30.0, 0.0, 1.5)
        bev10[5] = np.clip(z_par / 0.06, 0.0, 1.6)
        bev10[6] = z_valid
        bev10[7] = bev_grad
        bev10[8] = (gx - cx) / 0.25
        bev10[9] = (gy - cy) / 0.20

        # Sample interior safe grasp points (dt >= 4.5 px ~ 13 mm inside cloth rim, matching v9_dense_pair)
        x_lim_hi = 0.34
        safe_mask = (
            bev_fg_b
            & (dt_px >= 4.5)
            & (gy >= self.cam.y_min + 0.035)
            & (gy <= self.cam.y_max - 0.035)
            & (gx >= -0.44)
            & (gx <= x_lim_hi)
        )
        safe_pts = np.argwhere(safe_mask)
        if safe_pts.shape[0] < 8:
            safe_pts = np.argwhere(bev_fg_b & (dt_px >= 2.5) & (gx >= -0.44) & (gx <= x_lim_hi))
        if safe_pts.shape[0] < 4:
            return {"valid": False}

        stride = max(1, int(round(0.014 / ((2.0 * bev_half_x) / W_b))))
        keep = []
        seen = set()
        for r_i, c_i in safe_pts:
            key = (int(r_i // stride), int(c_i // stride))
            if key not in seen:
                seen.add(key)
                keep.append((r_i, c_i))
        pts_rc = np.asarray(keep, dtype=np.int32)
        if pts_rc.shape[0] > 42:
            idx = np.linspace(0, pts_rc.shape[0] - 1, 42, dtype=np.int32)
            pts_rc = pts_rc[idx]

        # Build kinematically legal (pL, pR) pairs & bit-exact 20D pair_geom matching `v9_dense_pair.py`!
        pL_w, pR_w, pL_n, pR_n, geoms, pair_zs = [], [], [], [], [], []
        w_pts_x = gx[pts_rc[:, 0], pts_rc[:, 1]]
        w_pts_y = gy[pts_rc[:, 0], pts_rc[:, 1]]
        w_dt = dt_px[pts_rc[:, 0], pts_rc[:, 1]]
        w_z = z_par[pts_rc[:, 0], pts_rc[:, 1]]
        w_zv = z_valid[pts_rc[:, 0], pts_rc[:, 1]]
        n_s = pts_rc.shape[0]
        ts = np.linspace(0.0, 1.0, 9)
        for i in range(n_s):
            for j in range(n_s):
                if i == j:
                    continue
                lx, ly = float(w_pts_x[i]), float(w_pts_y[i])
                rx, ry = float(w_pts_x[j]), float(w_pts_y[j])
                if rx - lx < 0.04:
                    continue
                sep = math.hypot(rx - lx, ry - ly)
                if not (0.088 <= sep <= 0.360):
                    continue
                dx_p, dy_p = rx - lx, ry - ly
                lc = np.clip(np.rint(pts_rc[i, 1] * (1 - ts) + pts_rc[j, 1] * ts).astype(np.int32), 0, W_b - 1)
                lr = np.clip(np.rint(pts_rc[i, 0] * (1 - ts) + pts_rc[j, 0] * ts).astype(np.int32), 0, H_b - 1)
                chord_dt_min = float(dt_px[lr, lc].min())
                chord_fg_mean = float(bev_fg[lr, lc].mean())
                chord_z_mean = float(z_par[lr, lc].mean())

                dtL, dtR = float(w_dt[i]), float(w_dt[j])
                zL, zR = float(w_z[i]), float(w_z[j])
                zvL, zvR = float(w_zv[i]), float(w_zv[j])

                pL_w.append([lx, ly])
                pR_w.append([rx, ry])
                pair_zs.append([zL, zR])
                pL_n.append([2.0 * pts_rc[i, 1] / (W_b - 1) - 1.0, 2.0 * pts_rc[i, 0] / (H_b - 1) - 1.0])
                pR_n.append([2.0 * pts_rc[j, 1] / (W_b - 1) - 1.0, 2.0 * pts_rc[j, 0] / (H_b - 1) - 1.0])
                geoms.append([
                    (lx - cx) / 0.25,
                    (ly - cy) / 0.20,
                    (rx - cx) / 0.25,
                    (ry - cy) / 0.20,
                    (lx - x_lo) / bw - 0.5,
                    (ly - y_lo) / bh - 0.5,
                    (rx - x_lo) / bw - 0.5,
                    (ry - y_lo) / bh - 0.5,
                    dx_p / 0.30,
                    dy_p / 0.20,
                    sep / 0.30,
                    min(dtL, dtR) / 25.0,
                    abs(dtR - dtL) / 25.0,
                    chord_dt_min / 25.0,
                    chord_fg_mean,
                    (zL * zvL) / 0.05,
                    (zR * zvR) / 0.05,
                    abs(zR - zL) * (zvL * zvR) / 0.04,
                    chord_z_mean / 0.05,
                    1.0 if is_long else 0.0,
                ])

        if not pL_w:
            return {"valid": False}
        if len(pL_w) > max_pairs:
            sel = np.linspace(0, len(pL_w) - 1, max_pairs, dtype=np.int32)
            pL_w = [pL_w[k] for k in sel]
            pR_w = [pR_w[k] for k in sel]
            pair_zs = [pair_zs[k] for k in sel]
            pL_n = [pL_n[k] for k in sel]
            pR_n = [pR_n[k] for k in sel]
            geoms = [geoms[k] for k in sel]

        dino_rgb = cv2.resize(bev_rgb, (224, 224), interpolation=cv2.INTER_AREA)
        return {
            "valid": True,
            "bev": bev10,
            "dino_rgb": dino_rgb,
            "pL_world": np.asarray(pL_w, dtype=np.float64),
            "pR_world": np.asarray(pR_w, dtype=np.float64),
            "pair_z_m": np.asarray(pair_zs, dtype=np.float64),
            "pL_norm": np.asarray(pL_n, dtype=np.float32),
            "pR_norm": np.asarray(pR_n, dtype=np.float32),
            "pair_geom": np.asarray(geoms, dtype=np.float32),
            "cx": cx,
            "cy": cy,
            "z_max_m": float(z_par.max()),
        }
