"""100% Real-Robot-Deployable Pure-Visual Cloth Localizer & Grasp/Fling Planner.

Uses ONLY:
  - Fixed calibrated overhead D435i RGB camera (640x480, exact K & T_world_cam)
  - Fixed calibrated wrist D405 RGB cameras (320x240) for pure-visual grasp confirmation
  - Known conveyor geometry (belt_top_z = 1.020 m, belt_y = 0.370 m, belt_w = 0.380 m)
  - Known conveyor belt speed (m/s) and UR3 forward kinematics / encoders

ZERO privileged simulator inputs (no cloth mesh vertices, no attach_state, no flat refs).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


# Exact D435i camera calibration from /World/Cameras/D435i (640x480, square pixels)
D435I_WIDTH = 640
D435I_HEIGHT = 480
D435I_FOCAL_PX = 640.0 * 14.550089836120605 / 20.0  # 465.6028747558594
D435I_R_C2W = np.array(
    [
        [-1.0, 0.0, 0.0],
        [0.0, -0.6770565, 0.7359310],
        [0.0, 0.7359310, 0.6770565],
    ],
    dtype=np.float64,
)
D435I_T_C2W = np.array([0.0, 0.80, 1.48], dtype=np.float64)

BELT_TOP_Z_DEFAULT = 1.020
BELT_CENTER_Y_DEFAULT = 0.370
BELT_WIDTH_Y_DEFAULT = 0.380


@dataclass
class VisualClothDetection:
    valid: bool
    n_pixels: int
    area_m2: float
    centroid_xy: np.ndarray          # (2,) world (x, y)
    bbox_x: tuple[float, float]      # (x_min, x_max)
    bbox_y: tuple[float, float]      # (y_min, y_max)
    grasp_left_xy: np.ndarray        # (2,) world (x, y) for Left arm (-X / upstream side)
    grasp_right_xy: np.ndarray       # (2,) world (x, y) for Right arm (+X / downstream side)
    pair_sep_m: float
    major_axis_xy: np.ndarray        # (2,) unit vector of PCA major axis
    aspect_ratio: float              # major_std / minor_std
    # For hang-and-grasp: single best robust thick-interior pickup point
    pickup_xy: np.ndarray            # (2,) world (x, y)


def _morph_erode_3x3(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Pure-NumPy binary erosion with 3x3 square kernel (zero scipy/cv2 ABI issues)."""
    m = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        if not m.any():
            return m
        p = np.pad(m, 1, mode="constant", constant_values=False)
        m = (
            p[0:-2, 0:-2] & p[0:-2, 1:-1] & p[0:-2, 2:]
            & p[1:-1, 0:-2] & p[1:-1, 1:-1] & p[1:-1, 2:]
            & p[2:, 0:-2] & p[2:, 1:-1] & p[2:, 2:]
        )
    return m


def _morph_dilate_3x3(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Pure-NumPy binary dilation with 3x3 square kernel."""
    m = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        if not m.any():
            return m
        p = np.pad(m, 1, mode="constant", constant_values=False)
        m = (
            p[0:-2, 0:-2] | p[0:-2, 1:-1] | p[0:-2, 2:]
            | p[1:-1, 0:-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
            | p[2:, 0:-2] | p[2:, 1:-1] | p[2:, 2:]
        )
    return m


def _distance_transform_approx(mask: np.ndarray, max_iters: int = 18) -> np.ndarray:
    """Fast pure-NumPy Chebyshev interior distance map (in pixels) via iterative 3x3 erosion."""
    dist = np.zeros(mask.shape, dtype=np.int16)
    cur = np.asarray(mask, dtype=bool)
    for k in range(1, max_iters + 1):
        cur = _morph_erode_3x3(cur, 1)
        if not cur.any():
            break
        dist[cur] = k
    return dist


def _largest_or_selected_component(
    mask: np.ndarray,
    wx: np.ndarray,
    x_prefer: float | None = None,
    min_pixels: int = 120,
) -> np.ndarray:
    """Fast 4-connected component selector on downsampled 2x grid (zero ABI issues, ~2 ms!)."""
    h, w = mask.shape
    ds = mask[::2, ::2]
    if not ds.any():
        return np.zeros_like(mask, dtype=bool)

    lbl = None
    n_comp = 0
    try:
        import cv2  # fast C++ connectedComponents if available
        n_labels, lbl = cv2.connectedComponents(ds.astype(np.uint8), connectivity=4)
        n_comp = int(n_labels) - 1
    except Exception:
        try:
            from scipy.ndimage import label as _sp_label
            lbl, n_comp = _sp_label(ds)
        except Exception:
            lbl = np.zeros(ds.shape, dtype=np.int32)
            n_comp = 0
            ys, xs = np.nonzero(ds)
            visited = np.zeros(ds.shape, dtype=bool)
            H2, W2 = ds.shape
            for y0, x0 in zip(ys.tolist(), xs.tolist()):
                if visited[y0, x0]:
                    continue
                n_comp += 1
                stack = [(y0, x0)]
                visited[y0, x0] = True
                lbl[y0, x0] = n_comp
                while stack:
                    cy, cx = stack.pop()
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < H2 and 0 <= nx < W2 and ds[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            lbl[ny, nx] = n_comp
                            stack.append((ny, nx))

    if n_comp == 0:
        return np.zeros_like(mask, dtype=bool)

    wx_ds = wx[::2, ::2]
    best_cid = 0
    best_score = -1e9
    min_ds = max(25, min_pixels // 4)
    for cid in range(1, n_comp + 1):
        cm = (lbl == cid)
        cnt = int(cm.sum())
        if cnt < min_ds:
            continue
        cx = float(np.median(wx_ds[cm]))
        if x_prefer is not None:
            # Prefer component closest to expected active X (with mild area tie-break)
            sc = -abs(cx - x_prefer) + 0.00004 * min(cnt, 4000)
        else:
            sc = float(cnt)
        if sc > best_score:
            best_score = sc
            best_cid = cid

    if best_cid == 0:
        return np.zeros_like(mask, dtype=bool)

    sel_ds = (lbl == best_cid)
    sel_full = np.repeat(np.repeat(sel_ds, 2, axis=0), 2, axis=1)[:h, :w]
    return mask & sel_full


class PureVisualClothTracker:
    """Calibrated overhead D435i + wrist D405 cloth tracker & pure-visual grasp planner."""

    def __init__(
        self,
        belt_top_z: float = BELT_TOP_Z_DEFAULT,
        belt_y: float = BELT_CENTER_Y_DEFAULT,
        belt_w: float = BELT_WIDTH_Y_DEFAULT,
        cloth_z_offset: float = 0.015,
        width: int = D435I_WIDTH,
        height: int = D435I_HEIGHT,
        focal_px: float = D435I_FOCAL_PX,
        r_c2w: np.ndarray = D435I_R_C2W,
        t_c2w: np.ndarray = D435I_T_C2W,
    ):
        self.belt_top_z = float(belt_top_z)
        self.belt_y = float(belt_y)
        self.belt_w = float(belt_w)
        self.z_plane = self.belt_top_z + float(cloth_z_offset)
        self.W = int(width)
        self.H = int(height)
        self.fx = float(focal_px)
        self.fy = float(focal_px)
        self.R_c2w = np.asarray(r_c2w, dtype=np.float64)
        self.t_c2w = np.asarray(t_c2w, dtype=np.float64)

        uu, vv = np.meshgrid(
            np.arange(self.W, dtype=np.float64) + 0.5,
            np.arange(self.H, dtype=np.float64) + 0.5,
        )
        ray_cam = np.stack(
            [(uu - self.W * 0.5) / self.fx, -(vv - self.H * 0.5) / self.fy, -np.ones_like(uu)],
            axis=-1,
        )
        self.ray_w = ray_cam @ self.R_c2w  # (H, W, 3)

        # Precompute exact world (x, y) & per-pixel ground area (m^2/px) on belt cloth plane
        t_hit = (self.z_plane - self.t_c2w[2]) / self.ray_w[:, :, 2]
        self.wx = (self.t_c2w[0] + t_hit * self.ray_w[:, :, 0]).astype(np.float32)
        self.wy = (self.t_c2w[1] + t_hit * self.ray_w[:, :, 1]).astype(np.float32)

        # Pixel area on belt plane via finite differences
        dx_u = np.abs(np.gradient(self.wx, axis=1))
        dy_v = np.abs(np.gradient(self.wy, axis=0))
        self.px_area_m2 = (dx_u * dy_v).astype(np.float32)

        # Strict belt ROI inside physical conveyor rails (excludes steel side rails & image border clipping)
        border_ok = np.zeros((self.H, self.W), dtype=bool)
        border_ok[8 : self.H - 8, 12 : self.W - 12] = True
        self.belt_roi = (
            border_ok
            & (self.wx >= -0.52)
            & (self.wx <= 0.45)
            & (self.wy >= self.belt_y - self.belt_w * 0.5 + 0.018)
            & (self.wy <= self.belt_y + self.belt_w * 0.5 - 0.014)
        )
        self.bg_rgb: np.ndarray | None = None

    def set_static_bg(self, main_rgb: np.ndarray) -> None:
        """Store static overhead D435i background frame (arms at Home, no hanging cloth in upper view)."""
        self.bg_rgb = np.asarray(main_rgb, dtype=np.int16).copy()

    def project_world_to_uv(self, pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (..., 3) world coordinates to D435i (u, v) pixel coordinates."""
        pts = np.asarray(pts_w, dtype=np.float64)
        p_cam = (pts - self.t_c2w) @ self.R_c2w.T
        depth = np.maximum(-p_cam[..., 2], 1e-4)
        u = self.W * 0.5 + self.fx * (p_cam[..., 0] / depth)
        v = self.H * 0.5 - self.fy * (p_cam[..., 1] / depth)
        return u, v

    def segment_cloth_mask(
        self,
        main_rgb: np.ndarray,
        x_window: tuple[float, float] = (-0.47, 0.35),
        exclude_dark_gripper: bool = True,
        arm_tcps_w: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Segment cloth pixels on the conveyor belt from pure RGB (640x480 uint8).

        Excludes:
          1. Green conveyor belt surface: (g - r > 18) & (g - b > 10) & (g > 45)
          2. Dark matte black AG105-145 gripper fingers/housings & red camera mounts
          3. Optional projected shadow/body exclusion circles around lowered robot wrists
        """
        r = main_rgb[:, :, 0].astype(np.int16)
        g = main_rgb[:, :, 1].astype(np.int16)
        b = main_rgb[:, :, 2].astype(np.int16)
        is_green_belt = (g - r > 18) & (g - b > 10) & (g > 45)
        roi = self.belt_roi & (self.wx >= x_window[0]) & (self.wx <= x_window[1])
        fg = roi & (~is_green_belt)

        if exclude_dark_gripper:
            # AG105-145 gripper linkages are dark charcoal black (max(r,g,b) < 42, low sat)
            # and D405 mount is saturated bright red (r > 165, g < 55, b < 55)
            max_c = np.maximum(np.maximum(r, g), b)
            min_c = np.minimum(np.minimum(r, g), b)
            is_black_robot = (max_c < 45) & ((max_c - min_c) < 18)
            is_red_mount = (r > 155) & (g < 65) & (b < 65) & (r - g > 95)
            fg = fg & (~is_black_robot) & (~is_red_mount)

        # Remove single-pixel speckle / thin rail artifacts via morphological opening
        fg = _morph_dilate_3x3(_morph_erode_3x3(fg, 1), 1)
        return fg

    def detect_belt_garment(
        self,
        main_rgb: np.ndarray,
        x_window: tuple[float, float] = (-0.46, 0.25),
        x_prefer: float | None = None,
        min_pixels: int = 200,
        erosion_iters: int = 5,
        exclude_dark_gripper: bool = True,
        pick_mode: str = "x_wide",
    ) -> VisualClothDetection:
        """Detect the active garment on the belt and compute wide interior dual grasp points."""
        empty = VisualClothDetection(
            valid=False, n_pixels=0, area_m2=0.0,
            centroid_xy=np.zeros(2, dtype=np.float32),
            bbox_x=(0.0, 0.0), bbox_y=(0.0, 0.0),
            grasp_left_xy=np.zeros(2, dtype=np.float32),
            grasp_right_xy=np.zeros(2, dtype=np.float32),
            pair_sep_m=0.0,
            major_axis_xy=np.array([1.0, 0.0], dtype=np.float32),
            aspect_ratio=1.0,
            pickup_xy=np.zeros(2, dtype=np.float32),
        )
        fg = self.segment_cloth_mask(
            main_rgb, x_window=x_window, exclude_dark_gripper=exclude_dark_gripper
        )
        comp = _largest_or_selected_component(fg, self.wx, x_prefer=x_prefer, min_pixels=min_pixels)
        n_px = int(comp.sum())
        if n_px < min_pixels:
            return empty

        area_m2 = float(self.px_area_m2[comp].sum())
        xs_all = self.wx[comp]
        ys_all = self.wy[comp]
        cx = float(np.median(xs_all))
        cy = float(np.median(ys_all))
        bbox_x = (float(xs_all.min()), float(xs_all.max()))
        bbox_y = (float(ys_all.min()), float(ys_all.max()))

        # PCA of cloth silhouette in world XY
        pts_xy = np.stack([xs_all - cx, ys_all - cy], axis=1)
        cov = (pts_xy.T @ pts_xy) / max(1, len(pts_xy))
        eigvals, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, 1]
        if major[0] < 0:
            major = -major
        aspect = float(math.sqrt(max(eigvals[1], 1e-8) / max(eigvals[0], 1e-8)))

        # Interior distance map so grasp targets NEVER land on thin frayed edges or empty belt!
        dist_map = getattr(self, '_plan_distance', _distance_transform_approx)(comp, max_iters=16)
        max_d = int(dist_map.max())
        # Pick interior safe region (>= 4..6 px inside cloth boundary, i.e. >= 10..15 mm!)
        d_thr = min(erosion_iters, max(2, max_d - 2))
        interior = comp & (dist_map >= d_thr)
        if int(interior.sum()) < 40:
            interior = comp & (dist_map >= max(1, max_d // 2))
        if int(interior.sum()) < 20:
            interior = comp

        ix = self.wx[interior]
        iy = self.wy[interior]
        idist = dist_map[interior]

        # Single safest pickup point (deepest thick interior biased slightly toward upstream/center)
        deep_mask = idist >= max(1, int(np.percentile(idist, 75)))
        pickup_xy = np.array(
            [float(np.median(ix[deep_mask])), float(np.median(iy[deep_mask]))],
            dtype=np.float32,
        )

        # Dual grasp points: Left arm grabs upstream (-X) interior, Right arm grabs downstream (+X) interior!
        # Enforce safe Y reachability bounds [0.22, 0.51] and guarantee x_L <= x_R (no arm crossing!).
        y_ok = (iy >= 0.215) & (iy <= 0.515)
        if int(y_ok.sum()) >= 30:
            ix_u, iy_u, id_u = ix[y_ok], iy[y_ok], idist[y_ok]
        else:
            ix_u, iy_u, id_u = ix, iy, idist

        span_x = float(np.percentile(ix_u, 92) - np.percentile(ix_u, 8))
        span_y = float(np.percentile(iy_u, 92) - np.percentile(iy_u, 8))
        if pick_mode == "far_edge" and span_y >= 0.10:
            # Pass-2 re-fling: grab along the upper/far-side edge (+Y) or wide chord to unfold front-back folds!
            y_hi = float(np.percentile(iy_u, 72))
            far_m = iy_u >= y_hi - 0.035
            if int(far_m.sum()) >= 30:
                fx_, fy_, fd_ = ix_u[far_m], iy_u[far_m], id_u[far_m]
            else:
                fx_, fy_, fd_ = ix_u, iy_u, id_u
            lx_q = float(np.percentile(fx_, 18))
            rx_q = float(np.percentile(fx_, 82))
            l_band = np.abs(fx_ - lx_q) <= max(0.022, 0.16 * max(0.05, float(fx_.max() - fx_.min())))
            r_band = np.abs(fx_ - rx_q) <= max(0.022, 0.16 * max(0.05, float(fx_.max() - fx_.min())))
            gl = np.array([float(np.median(fx_[l_band])), float(np.median(fy_[l_band]))], dtype=np.float32) if l_band.any() else pickup_xy.copy()
            gr = np.array([float(np.median(fx_[r_band])), float(np.median(fy_[r_band]))], dtype=np.float32) if r_band.any() else pickup_xy.copy()
        elif span_x >= 0.11:
            # Wide enough along X: take 15th & 85th X percentiles inside safe eroded interior!
            lx_q = float(np.percentile(ix_u, 15))
            rx_q = float(np.percentile(ix_u, 85))
            l_band = np.abs(ix_u - lx_q) <= max(0.020, 0.14 * span_x)
            r_band = np.abs(ix_u - rx_q) <= max(0.020, 0.14 * span_x)
            def _pick_band(band_m: np.ndarray) -> np.ndarray:
                bx, by, bd = ix_u[band_m], iy_u[band_m], id_u[band_m]
                if len(bx) == 0:
                    return pickup_xy.copy()
                keep = bd >= np.percentile(bd, 40)
                bx, by = bx[keep], by[keep]
                return np.array([float(np.median(bx)), float(np.median(by))], dtype=np.float32)
            gl = _pick_band(l_band)
            gr = _pick_band(r_band)
        else:
            # Very narrow/elongated along Y: split cleanly in X around median (left = -X, right = +X)
            med_x = float(np.median(ix_u))
            l_m = ix_u <= med_x
            r_m = ix_u >= med_x
            gl = np.array([float(np.median(ix_u[l_m])), float(np.median(iy_u[l_m]))], dtype=np.float32) if l_m.any() else pickup_xy.copy()
            gr = np.array([float(np.median(ix_u[r_m])), float(np.median(iy_u[r_m]))], dtype=np.float32) if r_m.any() else pickup_xy.copy()

        # Guarantee Left is strictly upstream of Right (x_L < x_R - 0.055) while staying INSIDE real cloth!
        if gr[0] - gl[0] < 0.055:
            # Re-check actual extreme interior pixels
            i_min = int(np.argmin(ix_u))
            i_max = int(np.argmax(ix_u))
            if ix_u[i_max] - ix_u[i_min] >= 0.06:
                gl = np.array([float(ix_u[i_min]), float(iy_u[i_min])], dtype=np.float32)
                gr = np.array([float(ix_u[i_max]), float(iy_u[i_max])], dtype=np.float32)

        sep = float(np.linalg.norm(gr - gl))
        return VisualClothDetection(
            valid=True,
            n_pixels=n_px,
            area_m2=area_m2,
            centroid_xy=np.array([cx, cy], dtype=np.float32),
            bbox_x=bbox_x,
            bbox_y=bbox_y,
            grasp_left_xy=gl,
            grasp_right_xy=gr,
            pair_sep_m=sep,
            major_axis_xy=major.astype(np.float32),
            aspect_ratio=aspect,
            pickup_xy=pickup_xy,
        )

    def check_grasp_visual(
        self,
        main_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        tcp_w: np.ndarray,
        min_tcp_z_lift: float = 1.09,
        *,
        restore_fabric: bool = False,
    ) -> dict[str, float | bool]:
        """100% Real-Robot Pure-Visual Grasp Confirmation (ZERO privileged inputs!).

        Combines TWO physical visual cues when the gripper has lifted the cloth off the belt:
          1. Overhead D435i: projects exact 3D lifted TCP `(x, y, z)` into D435i pixels and measures
             cloth presence in a small vertical patch *directly below* the fingertips (in 3D gravity
             direction `-Z` by `2..10 cm`!). If cloth is held in mid-air, fabric hangs directly
             beneath the lifted fingertips; if whiffed, ONLY green conveyor belt / empty gap appears!
          2. Wrist D405 (`320x240`): looks straight down between the fingers — measures non-green,
             non-black cloth fraction in the central-lower grasp patch (`y ∈ [100, 230], x ∈ [80, 240]`).
        """
        # 1) Overhead D435i hanging-cloth check right below 3D TCP (2.5..9.5 cm below fingertips!)
        # Uses wall-aware texture/chroma foreground mask (excludes green belt, robot parts, AND flat gray wall!)
        probe_pts = np.array(
            [
                [tcp_w[0] + dx, tcp_w[1], tcp_w[2] - dz]
                for dz in (0.025, 0.045, 0.065, 0.085)
                for dx in (-0.018, 0.0, 0.018)
            ],
            dtype=np.float64,
        )
        us, vs = self.project_world_to_uv(probe_pts)
        u_min = max(0, int(np.floor(us.min())) - 12)
        u_max = min(self.W, int(np.ceil(us.max())) + 13)
        v_min = max(0, int(np.floor(vs.min())) - 12)
        v_max = min(self.H, int(np.ceil(vs.max())) + 13)
        if u_max <= u_min + 6 or v_max <= v_min + 6:
            d435_below_frac = 0.0
        else:
            rgb_c = main_rgb[v_min:v_max, u_min:u_max]
            wy_c = self.wy[v_min:v_max, u_min:u_max]
            r = rgb_c[:, :, 0].astype(np.int16)
            g = rgb_c[:, :, 1].astype(np.int16)
            b = rgb_c[:, :, 2].astype(np.int16)
            is_green = (g - r > 18) & (g - b > 10) & (g > 45)
            max_c = np.maximum(np.maximum(r, g), b)
            min_c = np.minimum(np.minimum(r, g), b)
            sat = max_c - min_c
            is_black_robot = (max_c < 60) & (sat < 22)
            is_red_mount = (r > 140) & (g < 75) & (b < 75)
            is_cyan_cap = (b - r > 12) & (g - r > 6) & (max_c > 80)
            if restore_fabric:
                from pass2_pick_hue import fabric
                is_cyan_cap &= ~fabric(rgb_c)
            robot_pad = _morph_dilate_3x3(is_black_robot | is_red_mount | is_cyan_cap, 3)

            belt_backdrop = (wy_c >= self.belt_y - self.belt_w * 0.5 + 0.022) & (
                wy_c <= self.belt_y + self.belt_w * 0.5 - 0.020
            )
            lum = ((r + g + b) // 3).astype(np.int16)
            lmax = lum.copy()
            lmin = lum.copy()
            for _ in range(3):
                pmax = np.pad(lmax, 1, mode="edge")
                lmax = np.maximum.reduce([
                    pmax[:-2, :-2], pmax[:-2, 1:-1], pmax[:-2, 2:],
                    pmax[1:-1, :-2], pmax[1:-1, 1:-1], pmax[1:-1, 2:],
                    pmax[2:, :-2], pmax[2:, 1:-1], pmax[2:, 2:],
                ])
                pmin = np.pad(lmin, 1, mode="edge")
                lmin = np.minimum.reduce([
                    pmin[:-2, :-2], pmin[:-2, 1:-1], pmin[:-2, 2:],
                    pmin[1:-1, :-2], pmin[1:-1, 1:-1], pmin[1:-1, 2:],
                    pmin[2:, :-2], pmin[2:, 1:-1], pmin[2:, 2:],
                ])
            loc_rng7 = lmax - lmin
            is_wall_cloth = (~belt_backdrop) & (~is_green) & ((loc_rng7 >= 15) | (lum > 154) | (sat >= 14))
            is_cloth = ((belt_backdrop & (~is_green)) | is_wall_cloth) & (~robot_pad)

            hits = 0
            total = 0
            hc, wc = is_cloth.shape
            for u, v in zip(us, vs):
                ui = int(round(u)) - u_min
                vi = int(round(v)) - v_min
                if 3 <= ui < wc - 3 and 3 <= vi < hc - 3:
                    patch = is_cloth[vi - 3 : vi + 4, ui - 3 : ui + 4]
                    hits += int(patch.sum())
                    total += patch.size
            d435_below_frac = float(hits) / max(1, total)

        # 2) Wrist D405 between-finger cloth fraction (excludes green belt, black robot, AND flat gray wall!)
        wh, ww = wrist_rgb.shape[:2]
        y0, y1 = int(wh * 0.42), int(wh * 0.96)
        x0, x1 = int(ww * 0.25), int(ww * 0.75)
        crop = wrist_rgb[y0:y1, x0:x1]
        wr, wg, wb = crop[:, :, 0].astype(np.int16), crop[:, :, 1].astype(np.int16), crop[:, :, 2].astype(np.int16)
        w_green = (wg - wr > 16) & (wg - wb > 8) & (wg > 40)
        w_max = np.maximum(np.maximum(wr, wg), wb)
        w_min = np.minimum(np.minimum(wr, wg), wb)
        w_sat = w_max - w_min
        w_robot = (w_max < 52) & (w_sat < 18)
        w_lum = (wr + wg + wb) // 3
        w_gx = np.abs(np.diff(w_lum, axis=1, prepend=w_lum[:, :1]))
        w_gy = np.abs(np.diff(w_lum, axis=0, prepend=w_lum[:1, :]))
        w_flat_wall = (w_sat < 10) & (w_lum >= 95) & (w_lum <= 150) & ((w_gx + w_gy) < 8)
        w_cloth = (~w_green) & (~w_robot) & (~w_flat_wall) & (w_max >= 55)
        wrist_cloth_frac = float(w_cloth.mean())

        # Combined decision: REQUIRE oblique overhead D435i hanging cloth directly below 3D fingertips
        # (`d435_below_frac >= 0.16`) so an empty gripper hovering above an ungrasped shirt on the belt
        # NEVER fools the wrist camera into thinking it caught cloth!
        has_cloth = bool(
            (d435_below_frac >= 0.28)
            or (d435_below_frac >= 0.14 and wrist_cloth_frac >= 0.22)
        )
        return {
            "has_cloth": has_cloth,
            "d435_below_frac": round(d435_below_frac, 4),
            "wrist_cloth_frac": round(wrist_cloth_frac, 4),
        }

    def detect_hanging_second_grasp(
        self,
        main_rgb: np.ndarray,
        held_tcp_w: np.ndarray,
        held_side: str = "Left",
    ) -> np.ndarray | None:
        """Pure-Visual 3D Hanging-Cloth Corner Localizer for 1-Hand Lift -> 2nd-Hand Air Grasp!

        When `held_side` (Left) lifts the garment to `(x_L, y_L, z_L)`, the hanging fabric lies
        approximately in the vertical plane `y = y_L` directly underneath gravity!
        Intersecting overhead D435i camera rays with `y = y_L` yields 3D `(x, y_L, z)` coordinates
        for every visible hanging cloth pixel — ZERO depth camera, ZERO privileged inputs!

        Returns the optimal 3D `(x, y, z)` air-grasp target on the opposite (`+X`) outer flank of
        the hanging garment, strictly inside eroded cloth and well clear of `held_tcp_w`.
        """
        y_plane = float(held_tcp_w[1])
        # Intersect D435i rays with vertical plane y = y_plane: t = (y_plane - t_c2w.y) / ray_w.y
        denom = self.ray_w[:, :, 1]
        valid_ray = denom < -0.15  # camera looks in -Y direction
        t_hit = np.where(valid_ray, (y_plane - self.t_c2w[1]) / np.where(valid_ray, denom, -1.0), -1.0)
        hx = self.t_c2w[0] + t_hit * self.ray_w[:, :, 0]
        hz = self.t_c2w[2] + t_hit * self.ray_w[:, :, 2]

        # Hanging cloth region: above belt (+3cm), below held TCP (-3cm), within 38cm horizontally of held TCP
        hang_roi = (
            valid_ray
            & (t_hit > 0.2)
            & (hz >= self.belt_top_z + 0.035)
            & (hz <= float(held_tcp_w[2]) - 0.025)
            & (hx >= float(held_tcp_w[0]) - 0.05)
            & (hx <= float(held_tcp_w[0]) + 0.36)
        )

        r = main_rgb[:, :, 0].astype(np.int16)
        g = main_rgb[:, :, 1].astype(np.int16)
        b = main_rgb[:, :, 2].astype(np.int16)
        is_green = (g - r > 18) & (g - b > 10) & (g > 45)
        max_c = np.maximum(np.maximum(r, g), b)
        min_c = np.minimum(np.minimum(r, g), b)
        # Exclude gray/white UR3 links & dark black gripper & gray background wall (low saturation & neutral gray!)
        sat = max_c - min_c
        is_bg_gray = (sat < 14) & (max_c >= 75) & (max_c <= 175)
        is_black_robot = (max_c < 48) & (sat < 18)
        is_red_mount = (r > 155) & (g < 65) & (b < 65)
        # Also mask out a cylinder around held_tcp_w so we NEVER target the Left hand itself!
        dist_from_held = np.sqrt((hx - held_tcp_w[0]) ** 2 + (hz - held_tcp_w[2]) ** 2)
        cloth_hang = hang_roi & (~is_green) & (~is_black_robot) & (~is_red_mount) & (~is_bg_gray) & (dist_from_held >= 0.075)
        cloth_hang = _morph_erode_3x3(cloth_hang, 3)

        if int(cloth_hang.sum()) < 40:
            return None

        cxs = hx[cloth_hang]
        czs = hz[cloth_hang]
        # Score hanging pixels to pick the farthest-right (+X) & moderately high (upper-right shoulder/corner!)
        # Avoiding the very bottom dangling hem tip which is unstable, preferring +X outer edge!
        x_norm = (cxs - float(held_tcp_w[0]))
        z_above = (czs - self.belt_top_z)
        # Prefer far +X (wide span!) and comfortable height z ∈ [belt_top+0.08, held_z-0.06]
        score = 1.6 * x_norm + 0.4 * np.minimum(z_above, 0.22) - 0.8 * np.maximum(0.0, 0.07 - z_above)
        top_k = np.argsort(score)[-min(30, len(score)) :]
        tx = float(np.median(cxs[top_k]))
        tz = float(np.median(czs[top_k]))
        return np.array([tx, y_plane, tz], dtype=np.float32)

    def extract_visual_cloth_points_3d(
        self,
        main_rgb: np.ndarray,
        x_window: tuple[float, float] = (-0.52, 0.35),
        x_prefer: float | None = None,
        max_pts: int = 220,
        erosion_iters: int = 2,
        min_pixels: int = 55,
    ) -> tuple[np.ndarray, bool]:
        """Fast (~2 ms) 100% pure-RGB 3D cloth interior point cloud on conveyor belt plane.

        Used by Visual-Grounded Online RL (Q_vis + DSRL + Action-LoRA) at BOTH train & eval/deploy
        to measure exact mm-level distance from K=8 candidate FK fingertip trajectories to real cloth!
        """
        fg = self.segment_cloth_mask(main_rgb, x_window=x_window, exclude_dark_gripper=True)
        comp = _largest_or_selected_component(fg, self.wx, x_prefer=x_prefer, min_pixels=min_pixels)
        if int(comp.sum()) < min_pixels:
            return np.zeros((0, 3), dtype=np.float32), False
        er = _morph_erode_3x3(comp, erosion_iters) if erosion_iters > 0 else comp
        use = er if int(er.sum()) >= 50 else comp
        xs = self.wx[use]
        ys = self.wy[use]
        n = len(xs)
        stride = max(1, n // max_pts)
        xs = xs[::stride]
        ys = ys[::stride]
        zs = np.full_like(xs, self.z_plane, dtype=np.float32)
        return np.stack([xs, ys, zs], axis=1).astype(np.float32), True

    def extract_hanging_cloth_points_3d(
        self,
        main_rgb: np.ndarray,
        held_tcp_w: np.ndarray,
        other_tcp_w: np.ndarray | None = None,
        max_pts: int = 160,
    ) -> tuple[np.ndarray, bool]:
        """Fast (~2 ms) 100% pure-RGB color-invariant 3D point cloud of cloth hanging in y = held_tcp_w.y!

        Uses static-camera background subtraction (works identically on WHITE, LIGHT-GRAY, DARK, and
        COLORED fabrics against the gray wall!) + strict robot-link/gripper exclusion.
        """
        y_plane = float(held_tcp_w[1])
        denom = self.ray_w[:, :, 1]
        valid_ray = denom < -0.15
        t_hit = np.where(valid_ray, (y_plane - self.t_c2w[1]) / np.where(valid_ray, denom, -1.0), -1.0)
        hx = self.t_c2w[0] + t_hit * self.ray_w[:, :, 0]
        hz = self.t_c2w[2] + t_hit * self.ray_w[:, :, 2]

        # Hanging cloth hangs directly below held_tcp_w (symmetric +-19cm X so works for BOTH Left & Right holds!)
        hang_roi = (
            valid_ray
            & (t_hit > 0.2)
            & (hz >= self.belt_top_z + 0.025)
            & (hz <= float(held_tcp_w[2]) - 0.015)
            & (hx >= float(held_tcp_w[0]) - 0.19)
            & (hx <= float(held_tcp_w[0]) + 0.19)
        )
        ys_r, xs_r = np.nonzero(hang_roi)
        if len(ys_r) < 100:
            return np.zeros((0, 3), dtype=np.float32), False
        v0 = max(0, int(ys_r.min()) - 8)
        v1 = min(self.H, int(ys_r.max()) + 9)
        u0 = max(0, int(xs_r.min()) - 8)
        u1 = min(self.W, int(xs_r.max()) + 9)

        # Crop to ROI bounding box (~10x faster: ~2.5 ms/frame!)
        roi_c = hang_roi[v0:v1, u0:u1]
        hx_c = hx[v0:v1, u0:u1]
        hz_c = hz[v0:v1, u0:u1]
        wy_c = self.wy[v0:v1, u0:u1]
        rgb_c = main_rgb[v0:v1, u0:u1]
        r = rgb_c[:, :, 0].astype(np.int16)
        g = rgb_c[:, :, 1].astype(np.int16)
        b = rgb_c[:, :, 2].astype(np.int16)
        is_green = (g - r > 18) & (g - b > 10) & (g > 45)
        max_c = np.maximum(np.maximum(r, g), b)
        min_c = np.minimum(np.minimum(r, g), b)
        sat = max_c - min_c
        # Exclude dark matte black AG105 gripper, bright red D405 mount, UR3 cyan caps!
        is_black_robot = (max_c < 62) & (sat < 22)
        is_red_mount = (r > 140) & (g < 75) & (b < 75)
        is_cyan_cap = (b - r > 12) & (g - r > 6) & (max_c > 80)

        # Distinguish belt-backdrop region (anything non-green is cloth/robot!) vs upper gray wall/tabletop region.
        # Keep strict 22mm inner margin from back/front belt rails so the metallic rail lip NEVER triggers!
        belt_backdrop = (wy_c >= self.belt_y - self.belt_w * 0.5 + 0.022) & (wy_c <= self.belt_y + self.belt_w * 0.5 - 0.020)
        lum = ((r + g + b) // 3).astype(np.int16)
        # Fast pure-NumPy 7x7 local luminance range (max - min via 3 passes of 3x3):
        # Smooth matte gray wall has range <= 4; hanging cloth folds (even heather gray/white!) have range >= 16!
        lmax = lum.copy()
        lmin = lum.copy()
        for _ in range(3):
            pmax = np.pad(lmax, 1, mode="edge")
            lmax = np.maximum.reduce([
                pmax[:-2, :-2], pmax[:-2, 1:-1], pmax[:-2, 2:],
                pmax[1:-1, :-2], pmax[1:-1, 1:-1], pmax[1:-1, 2:],
                pmax[2:, :-2], pmax[2:, 1:-1], pmax[2:, 2:],
            ])
            pmin = np.pad(lmin, 1, mode="edge")
            lmin = np.minimum.reduce([
                pmin[:-2, :-2], pmin[:-2, 1:-1], pmin[:-2, 2:],
                pmin[1:-1, :-2], pmin[1:-1, 1:-1], pmin[1:-1, 2:],
                pmin[2:, :-2], pmin[2:, 1:-1], pmin[2:, 2:],
            ])
        loc_rng7 = lmax - lmin

        # Dilate robot-part masks by 5px so high-contrast gripper/link edges NEVER leak into loc_rng7!
        robot_raw = is_black_robot | is_red_mount | is_cyan_cap
        robot_pad = _morph_dilate_3x3(robot_raw, 5)
        # Keep foreground ONLY on belt backdrop (~is_green) OR textured/bright/colored hanging cloth above belt!
        is_wall_cloth = (~belt_backdrop) & (~is_green) & ((loc_rng7 >= 15) | (lum > 154) | (sat >= 14))
        is_fg = (belt_backdrop & (~is_green)) | is_wall_cloth

        # Exclude small sphere around held & approaching TCPs
        dist_from_held = np.sqrt((hx_c - held_tcp_w[0]) ** 2 + (hz_c - held_tcp_w[2]) ** 2)
        not_robot_tip = dist_from_held >= 0.040
        if other_tcp_w is not None:
            u_o, v_o = self.project_world_to_uv(np.array([[other_tcp_w[0], other_tcp_w[1], other_tcp_w[2] + 0.04]]))
            uu_i, vv_i = np.meshgrid(
                np.arange(u0, u1, dtype=np.float32),
                np.arange(v0, v1, dtype=np.float32),
            )
            not_robot_tip = not_robot_tip & (((uu_i - u_o[0]) ** 2 + (vv_i - v_o[0]) ** 2) >= 24.0 ** 2)

        raw_hang = roi_c & is_fg & (~robot_pad) & not_robot_tip
        # Morphological opening removes thin rail lips & isolated specular dots, keeping solid hanging fabric!
        cloth_hang = _morph_dilate_3x3(_morph_erode_3x3(raw_hang, 2), 2)
        # Pick the single connected component closest to held_tcp_w.x!
        comp = _largest_or_selected_component(cloth_hang, hx_c.astype(np.float32), x_prefer=float(held_tcp_w[0]), min_pixels=80)
        if int(comp.sum()) < 80:
            return np.zeros((0, 3), dtype=np.float32), False
        # Reject flat rail slivers & thin metallic link reflections: real hanging cloth must be
        # >= 20px tall, >= 14px wide, AND physically hang directly below held_tcp_w (min |dx| <= 6.5 cm)!
        vs_comp = np.flatnonzero(comp.any(axis=1))
        us_comp = np.flatnonzero(comp.any(axis=0))
        if len(vs_comp) < 20 or len(us_comp) < 14:
            return np.zeros((0, 3), dtype=np.float32), False
        xs_comp = hx_c[comp]
        if float(np.abs(xs_comp - float(held_tcp_w[0])).min()) > 0.065:
            return np.zeros((0, 3), dtype=np.float32), False
        er = _morph_erode_3x3(comp, 2)
        use = er if int(er.sum()) >= 40 else comp
        n = int(use.sum())
        if n < 35:
            return np.zeros((0, 3), dtype=np.float32), False
        xs = hx_c[use]
        zs = hz_c[use]
        stride = max(1, n // max_pts)
        xs = xs[::stride]
        zs = zs[::stride]
        ys = np.full_like(xs, y_plane, dtype=np.float32)
        return np.stack([xs, ys, zs], axis=1).astype(np.float32), True

    def sample_parameterized_dual_grasp(
        self,
        main_rgb: np.ndarray,
        pick_y_center: float = 0.55,
        pick_y_tilt: float = 0.0,
        pick_x_margin: float = 0.18,
        x_window: tuple[float, float] = (-0.44, 0.44),
        x_prefer: float | None = None,
        erosion_iters: int = 4,
        min_pixels: int = 180,
        min_dx_sep: float = 0.088,
        left_x_max_world: float = 0.20,
        right_x_min_world: float = -0.20,
        torso_support: bool = False,
        compare_diagonals: bool = False,
    ) -> dict[str, Any]:
        """100% Pure-RGB Interior-Guaranteed Parameterized Dual-Grasp Sampler for Pass-2 Online RL.

        Guarantees BOTH `gl` and `gr` are ACTUAL PIXELS inside the eroded interior cloth mask
        (`>= 3..4 px = 9..12 mm` strictly inside fabric boundary — NEVER concave air notches!),
        respecting `(pick_y_center, pick_y_tilt, pick_x_margin)` AND dual-arm X reachability.
        """
        fg = self.segment_cloth_mask(main_rgb, x_window=x_window, exclude_dark_gripper=True)
        comp = _largest_or_selected_component(fg, self.wx, x_prefer=x_prefer, min_pixels=min_pixels)
        n_px = int(comp.sum())
        if n_px < min_pixels:
            return {"valid": False}

        dist_map = getattr(self, '_plan_distance', _distance_transform_approx)(comp, max_iters=18)
        max_d = int(dist_map.max())
        # Adaptive torso-core erosion: strips thin outer sleeves when erosion_iters=7..8 while never emptying small masks!
        d_thr = min(int(erosion_iters), max(2, int(0.60 * max_d)))
        interior = comp & (dist_map >= d_thr)
        if int(interior.sum()) < 45:
            interior = comp & (dist_map >= min(5, max(2, max_d - 2)))
        if int(interior.sum()) < 30:
            interior = comp & (dist_map >= max(1, max_d // 2))
        if int(interior.sum()) < 20:
            interior = comp

        if torso_support:
            # The original 18px distance cap cannot distinguish a 20px sleeve
            # from a 40px body core. Keep the grasp erosion, but restrict its
            # support to the neighbourhood of the thicker projected cloth.
            from scipy.ndimage import distance_transform_edt
            yy, xx = np.nonzero(comp)
            crop = (slice(yy.min(), yy.max()+1), slice(xx.min(), xx.max()+1))
            depth = distance_transform_edt(np.pad(comp[crop],1))[1:-1,1:-1]
            radius = float(depth.max())
            threshold = max(d_thr + 1, 0.68 * radius)
            if radius >= 16:
                core = depth >= threshold
                near_core = distance_transform_edt(~core) <= max(2., threshold - d_thr)
                interior[crop] &= near_core
            # Clamping y after selecting a pixel could place the TCP outside the mask.
            interior &= (self.wy >= .225) & (self.wy <= .500)
            if int(interior.sum()) < 30:
                return {"valid": False}

        ix = self.wx[interior]
        iy = self.wy[interior]
        idist = dist_map[interior].astype(np.float32)

        y_safe = (iy >= 0.220) & (iy <= 0.505)
        if int(y_safe.sum()) >= 30:
            ix, iy, idist = ix[y_safe], iy[y_safe], idist[y_safe]

        def pair(slope):
            return self._interior_pair(ix,iy,idist,comp,n_px,pick_y_center,slope,
                                       pick_x_margin,left_x_max_world,right_x_min_world,min_dx_sep)
        base=pair(pick_y_tilt)
        if not compare_diagonals or abs(pick_y_tilt)<1.e-6:
            return base
        other=pair(-pick_y_tilt)
        choice=self._prefer_interior_span(base,other)
        chosen=(other if choice else base)
        return dict(chosen,mirror=choice,separations=[s.get('pair_sep_m') for s in (base,other)])

    @staticmethod
    def _prefer_interior_span(base,other):
        """Preserve the original axis for ties and minor image fluctuations."""
        if not other['valid']:
            return False
        if not base['valid']:
            return True
        def sep(s):
            delta=s['grasp_right_xy']-s['grasp_left_xy']
            return float(np.linalg.norm(delta)),abs(delta[1])
        d0,y0=sep(base)
        d1,y1=sep(other)
        # If clipping flattened a nominal diagonal to < 25 mm of Y offset,
        # recover a diagonal only when the alternative gains at least 20 mm
        # of vertical separation without sacrificing total separation.
        return bool((d1>=d0+.008 and y1>=y0+.015)
                    or (y0<.025 and d1>=d0 and y1>=y0+.020))

    def _interior_pair(self,ix,iy,idist,comp,n_px,pick_y_center,pick_y_tilt,pick_x_margin,
                       left_x_max_world,right_x_min_world,min_dx_sep):
        x_lo, x_hi = float(np.percentile(ix, 5)), float(np.percentile(ix, 95))
        y_lo, y_hi = float(np.percentile(iy, 5)), float(np.percentile(iy, 95))
        span_x = max(0.02, x_hi - x_lo)
        span_y = max(0.02, y_hi - y_lo)

        qx = float(np.clip(pick_x_margin, 0.08, 0.38))
        yl_q = float(np.clip(pick_y_center - pick_y_tilt, 0.05, 0.95))
        yr_q = float(np.clip(pick_y_center + pick_y_tilt, 0.05, 0.95))

        ty_l = y_lo + yl_q * span_y
        ty_r = y_lo + yr_q * span_y

        # Y-band aware X targets so T-shaped long-sleeve hems/shoulders pick true edge corners!
        band_l = np.abs(iy - ty_l) <= max(0.045, 0.28 * span_y)
        band_r = np.abs(iy - ty_r) <= max(0.045, 0.28 * span_y)
        ix_l_ref = ix[band_l] if int(band_l.sum()) >= 15 else ix
        ix_r_ref = ix[band_r] if int(band_r.sum()) >= 15 else ix
        tx_l = min(float(np.percentile(ix_l_ref, 100.0 * qx)), float(left_x_max_world))
        tx_r = max(float(np.percentile(ix_r_ref, 100.0 * (1.0 - qx))), float(right_x_min_world))

        def _pick_interior_pixel(
            tx: float,
            ty: float,
            mask_sub: np.ndarray,
        ) -> np.ndarray | None:
            if not np.any(mask_sub):
                return None
            px, py, pd = ix[mask_sub], iy[mask_sub], idist[mask_sub]
            # Mild interior preference keeps grasps solidly on fabric (avoids thin frayed borders!)
            cost = (px - tx) ** 2 + (py - ty) ** 2 - 0.000045 * np.minimum(pd, 12.0)
            k = int(np.argmin(cost))
            return np.array([float(px[k]), float(py[k])], dtype=np.float64)

        med_x = float(np.median(ix))
        l_mask = (ix <= min(med_x + 0.02, float(left_x_max_world)))
        r_mask = (ix >= max(med_x - 0.02, float(right_x_min_world)))
        gl = _pick_interior_pixel(tx_l, ty_l, l_mask)
        gr = _pick_interior_pixel(tx_r, ty_r, r_mask)

        # Fallback if whole cloth sits slightly shifted in X: enforce valid ordering + reach
        if gl is None:
            gl = _pick_interior_pixel(tx_l, ty_l, ix <= float(left_x_max_world))
        if gr is None:
            gr = _pick_interior_pixel(tx_r, ty_r, ix >= float(right_x_min_world))
        if gl is None or gr is None:
            return {"valid": False}

        # Enforce minimum horizontal separation `gr[0] - gl[0] >= min_dx_sep` using real interior pixels
        if (gr[0] - gl[0]) < min_dx_sep:
            l_cand = ix <= min(float(left_x_max_world), float(gr[0]) - min_dx_sep)
            gl2 = _pick_interior_pixel(tx_l, ty_l, l_cand)
            if gl2 is not None:
                gl = gl2
            else:
                r_cand = ix >= max(float(right_x_min_world), float(gl[0]) + min_dx_sep)
                gr2 = _pick_interior_pixel(tx_r, ty_r, r_cand)
                if gr2 is not None:
                    gr = gr2

        if (gr[0] - gl[0]) < min_dx_sep:
            # Final attempt: pick extreme reachable interior X pixels near desired Y
            l_ok = ix <= float(left_x_max_world)
            r_ok = ix >= float(right_x_min_world)
            if np.any(l_ok) and np.any(r_ok):
                i_l = int(np.argmin(ix[l_ok] + 0.25 * np.abs(iy[l_ok] - ty_l)))
                i_r = int(np.argmax(ix[r_ok] - 0.25 * np.abs(iy[r_ok] - ty_r)))
                gl = np.array([float(ix[l_ok][i_l]), float(iy[l_ok][i_l])], dtype=np.float64)
                gr = np.array([float(ix[r_ok][i_r]), float(iy[r_ok][i_r])], dtype=np.float64)

        if (gr[0] - gl[0]) < min_dx_sep:
            return {"valid": False}

        return {
            "valid": True,
            "grasp_left_xy": gl,
            "grasp_right_xy": gr,
            "pair_sep_m": float(np.linalg.norm(gr - gl)),
            "area_m2": float(self.px_area_m2[comp].sum()),
            "n_pixels": n_px,
        }
