"""Causal belt parallax for the fixed 640x480 RGB camera (30 Hz control).

The camera's pixel rows are parallel to belt motion. At constant surface
height, displacement along a row is proportional to elapsed encoder ticks.
Measure the slope from independent subpixel patch matches and intersect the
current pixel ray with the inferred plane. Only the camera clock is used,
including during retract and transit.
"""
from __future__ import annotations

from copy import copy
from numbers import Integral
import cv2
import numpy as np

from visual_cloth_tracker import _largest_or_selected_component


LAGS = tuple(range(12, 41, 4))
_WINDOW = (11, 7)
_AREA = 77


def _empty():
    return np.empty((0, 5), dtype=np.float32)


def _rgb(image):
    if not isinstance(image, np.ndarray) or image.shape != (480, 640, 3) or image.dtype != np.uint8:
        raise ValueError("Expected 640x480 uint8 RGB")
    return image


def _sum(a):
    return cv2.boxFilter(a, -1, _WINDOW, normalize=False)


def _moments(a):
    total = _sum(a)
    return total, np.sqrt(np.maximum(0., _sum(a*a) - total*total/_AREA))


def _foreground(t, current, x):
    # The calibrated belt ROI for this planning window occupies rows
    # 190..387, columns 268..627. Even offsets keep the 2x component grid
    # identical to the tracker's full-frame grid. Keep the tracker untouched.
    roi = np.s_[180:400, 256:640]
    view = copy(t)
    view.wx, view.belt_roi = t.wx[roi], t.belt_roi[roi]
    m = view.segment_cloth_mask(current[roi], x_window=(-.45, .055))
    fg = _largest_or_selected_component(m, view.wx, x_prefer=x)
    mask = np.zeros((480, 640), dtype=np.uint8)
    mask[roi] = cv2.erode(fg.astype(np.uint8), np.ones((3, 3), np.uint8))
    return mask


def _rays(t, xy, mask):
    """Sample a vertical family of rays around one belt-plane target."""
    (x, x_hi), (y, y_hi) = t.project_world_to_uv(
        np.array([[*xy, t.belt_top_z], [*xy, t.belt_top_z+.090]]))
    row = np.arange(round(y_hi)-4, round(y)+6, 2)
    col = np.floor(x + (x_hi-x)*(row+.5-y)/(y_hi-y)).astype(int)
    u = (col[:, None] + np.arange(-15, 16, 2)).ravel()
    v = np.repeat(row, 16)
    ok = (u >= 5) & (u < 635) & (v >= 3) & (v < 477)
    u, v = u[ok], v[ok]
    keep = mask[v, u] != 0
    return u[keep], v[keep]


def _matches(template, images, u, v, lag, scale, height, first_row):
    """Vectorized 11x7 zero-mean normalized correlation, batched by row.

    All targets on one row search overlapping source strips. Build each
    possible source patch once, then score the entire row by matrix product.
    """
    count = len(u)
    offsets = np.zeros((len(images), count))
    quality = np.zeros_like(offsets)
    y, first, row, number = np.unique(v, return_index=True, return_inverse=True,
                                     return_counts=True)
    cols = np.arange(count)-first[row]
    x = u[first]
    view = np.lib.stride_tricks.sliding_window_view
    patches = view(template, (7, 11))[v-first_row-3, u-5].astype(np.float32)
    grad = np.mean(np.abs(np.diff(patches, axis=-1)), axis=(1, 2))
    patches = patches.reshape(-1, _AREA)
    patches -= patches.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(patches, axis=1)
    textured = (grad >= 1.25) & (norm > 0.)
    if not textured.any():
        return offsets, quality
    tpl = np.zeros((len(y), number.max(), _AREA), np.float32)
    tpl[row, cols] = patches/np.maximum(1., norm[:, None])
    lo = np.floor(lag*scale/(height+.025)).astype(int)-2
    hi = np.minimum(np.ceil(lag*scale/(height-.115)).astype(int)+2, 634-u)
    index = np.arange(count)
    for k, im in enumerate(images):
        ok = textured & (hi[k]-lo[k] >= 3)
        if not ok.any():
            continue
        left = x + lo[k, first]
        nx = (u+hi[k]-left[row]).max()+1
        # Right-edge padding only regularizes shape. The per-ray limits
        # below exclude every patch containing even one padded pixel.
        pad = left.max()+nx+5-640
        if pad > 0:
            im = cv2.copyMakeBorder(im, 0, 0, 0, pad, cv2.BORDER_CONSTANT)
        strip = view(im, (7, nx+10))[y-first_row-3, left-5].astype(np.float32)-128.
        _, norms = _moments(strip.reshape(-1, nx+10))
        norms = norms[3::7, 5:-5]
        src = view(strip, 11, axis=-1).transpose(0, 2, 1, 3).reshape(len(y), nx, _AREA)
        scores = tpl @ src.transpose(0, 2, 1)
        corr = (scores/np.maximum(norms[:, None, :], 1.))[row, cols]
        p = np.arange(nx)
        dmin = u + lo[k]-left[row]
        dmax = u + hi[k]-left[row]
        corr[(p < dmin[:, None]) | (p > dmax[:, None])] = -2.
        peak = corr.argmax(axis=1)
        center = corr[index, peak]
        ok &= (center >= .85) & (peak > dmin) & (peak < dmax)
        peak = np.clip(peak, 1, nx-2)
        l, r = corr[index, peak-1], corr[index, peak+1]
        curvature = 2*center-l-r
        ok &= (curvature > .004)
        # Reject repeating prints or a second comparably strong peak.
        corr[index[:, None], (peak[:, None]+np.arange(-2, 3)).clip(0, nx-1)] = -2.
        ok &= corr.max(axis=1) < center-.012
        offsets[k] = left[row]+peak-u+.5*(r-l)/np.maximum(curvature, .004)
        quality[k, ok] = np.minimum(1., center[ok])
    return offsets, quality


def _cloud(tracker, u, v, tpl, images, lag, speed, first_row):
    rays = tracker.ray_w[v, u]
    height = tracker.t_c2w[2] - tracker.belt_top_z
    scale = -rays[:, 2]*tracker.fx*speed/30.
    d, corr = _matches(tpl, images, u, v, lag, scale, height, first_row)
    count = (corr > 0).sum(axis=0)
    if count.max() < 6:
        return _empty()
    slopes = np.sort(np.where(corr > 0, d/lag, np.inf), axis=0)
    col = np.arange(len(u))
    med = (slopes[count//2, col] + slopes[(count-1)//2, col])*.5
    take = (corr > 0) & (np.abs(d-lag*med) < .68)
    near, far = take & (lag <= 24), take & (lag > 24)

    def fit(sel):
        return (d*lag*sel).sum(axis=0)/np.maximum(1, (lag*lag*sel).sum(axis=0))

    def elevation(slope):
        return height - scale/np.maximum(slope, 1e-6)

    slope = fit(take)
    z = elevation(slope)
    cnt = take.sum(axis=0)
    rms = np.sqrt((take*(d-lag*slope)**2).sum(axis=0)/np.maximum(cnt, 1))
    valid = ((cnt >= 6) & (near.sum(axis=0) >= 2) & (far.sum(axis=0) >= 2)
             & (np.abs(elevation(fit(far))-elevation(fit(near))) <= .007)
             & (z >= 0.) & (z <= .110) & (rms <= .4))
    rays, z = rays[valid], z[valid]
    world = tracker.t_c2w[:2] + rays[:, :2]*((z-height)/rays[:, 2])[:, None]
    cc = (take*corr).sum(axis=0)[valid]/cnt[valid]
    return np.column_stack((world, z, rms[valid], cc)).astype(np.float32)


def estimate(tracker, history, current, step, speed, targets):
    """Return each side's [x_m, y_m, height_above_belt_m, rms_px, mean_NCC].

    history maps actual 30 Hz camera ticks to raw RGB, cleared at a wave
    reset. Targets are metric XY before adding any motion lead. A side with
    no support receives a (0, 5) float32 array, never an imputed height.
    """
    if ((tracker.W, tracker.H) != (640, 480) or not isinstance(step, Integral)
            or isinstance(step, bool) or not np.isfinite(speed) or not 0 < speed <= .2):
        raise ValueError("Expected calibrated camera, integer tick and positive belt speed")
    _rgb(current)
    out = {side: _empty() for side in ("Left", "Right")}
    lags = [d for d in LAGS if int(step)-d in history]
    if len(lags) < 6:
        return out
    points = {}
    for side in out:
        if targets.get(side) is None:
            continue
        xy = np.asarray(targets[side], dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Expected finite XY target in metres")
        if -.52 <= xy[0] <= .45 and abs(xy[1]-tracker.belt_y) <= tracker.belt_w/2:
            points[side] = xy
    if not points:
        return out
    x = np.mean([p[0] for p in points.values()])
    mask = _foreground(tracker, current, x)
    rays = {side: _rays(tracker, xy, mask) for side, xy in points.items()}
    rows = np.concatenate([v for _, v in rays.values()])
    if not len(rows):
        return out
    y0, y1 = rows.min()-3, rows.max()+4
    tpl = cv2.cvtColor(current[y0:y1], cv2.COLOR_RGB2GRAY)
    images = [cv2.cvtColor(_rgb(history[int(step)-d])[y0:y1], cv2.COLOR_RGB2GRAY)
              for d in lags]
    lag = np.array(lags, dtype=float)[:, None]
    for side, (u, v) in rays.items():
        if len(u):
            out[side] = _cloud(tracker, u, v, tpl, images, lag, speed, y0)
    return out
