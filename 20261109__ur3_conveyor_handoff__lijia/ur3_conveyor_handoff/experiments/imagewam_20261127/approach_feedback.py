"""Fit phase-specific corrections from measured left arm state and recent wrist/main RGB."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

TICKS = (10, 20, 30)


def features(main, wrist):
    # The approach wrist rotates, so include its full image and both jaw edges.
    out = []
    for region in (main[182:404, 420:], wrist):
        small = cv2.resize(region, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        rgb = small / np.maximum(1, small.sum(axis=2, keepdims=True))
        # Suppress differences between fabric prints while preserving the belt silhouette.
        belt = np.clip((rgb[:, :, 1] - rgb[:, :, 0] - .08) * 6, 0, 1)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        edge = np.minimum(np.hypot(*np.gradient(gray)) / 50, 1)
        out.extend([belt.ravel(), edge.ravel()])
    return np.concatenate(out)


def kernel(x, ref, width):
    a = np.einsum("ij,ij->i", x, x)[:, None]
    b = np.einsum("ij,ij->i", ref, ref)
    dist = np.maximum(0, a + b - 2 * x @ ref.T) / x.shape[1]
    return dist if width is None else np.exp(-dist / width)


class ApproachModel:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.arrays = dict(z)

    def correct(self, actions, tick, state, main, wrist):
        target = self.trajectory(tick, state, main, wrist)
        n = min(len(actions), len(target))
        # Bound deviations from the visual policy and taper to zero before the toss.
        blend = .55 * np.clip((44 - tick - np.arange(n)) / 8, 0, 1)
        corrected = actions.copy()
        corrected[:n, :6] += blend[:, None] * np.clip(target[:n] - actions[:n, :6], -.15, .15)
        return corrected

    def trajectory(self, tick, state, main, wrist):
        a = self.arrays
        q = np.r_[1., (state[:6] - a[f"mu{tick}"]) / a[f"std{tick}"]]
        feat = features(main, wrist)[None].astype(np.float64)
        k = kernel(feat, a[f"x{tick}"], a[f"width{tick}"])
        future = q @ a[f"linear{tick}"] + (k @ a[f"alpha{tick}"])[0]
        return future.reshape(-1, 6)


def extract(raw):
    all_views = []
    for name in ("main", "wrist_left"):
        cap = cv2.VideoCapture(str(raw / f"{name}.mp4"))
        views = []
        try:
            for tick in range(max(TICKS) + 1):
                if not cap.grab():
                    raise ValueError(f"Missing {name} frame {tick} at {raw}")
                if tick in TICKS:
                    ok, bgr = cap.retrieve()
                    if not ok:
                        raise ValueError(raw)
                    views.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        all_views.append(views)
    with np.load(raw / "joints.npz") as z:
        cmd = np.searchsorted(z["cmd_tick"], z["frame_tick"][:45], side="right") - 1
        if cmd.min() < 0 or len(cmd) != 45 or z["arms"][0] != "Left":
            raise ValueError(raw)
        q = z["q"][list(TICKS), 0, :6]
        target = z["q_cmd"][cmd, 0, :6]
    return [features(m, w) for m, w in zip(*all_views)], q, target


def fit(x, q, y, train):
    ref = x[train]
    mu = q[train].mean(axis=0)
    std = q[train].std(axis=0).clip(.02)
    design = np.column_stack([np.ones(len(q)), (q - mu) / std])
    a = design[train]
    identity = np.eye(a.shape[1])
    identity[0, 0] = 0
    linear = np.linalg.solve(a.T @ a + .5 * identity, a.T @ y[train])
    width = max(np.median(kernel(ref, ref, None)), 1e-6)
    K = kernel(ref, ref, width)
    K.flat[::len(K)+1] += .35
    alpha = np.linalg.solve(K, y[train] - a @ linear)
    baseline = design @ linear
    prediction = baseline + kernel(x, ref, width) @ alpha
    return dict(x=ref, mu=mu, std=std, linear=linear, alpha=alpha, width=width), baseline, prediction


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--wave-manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    canonical = args.root / "data/canonical_cloth_v1"
    registry = json.loads((canonical / "excluded_26_anti_leakage.json").read_text())
    banned_seeds = set(registry["excluded_all_seeds"])
    banned_hashes = set(registry["excluded_26_cloth_position_sha256"])
    episodes = json.loads((canonical/"pass1_elite_400/meta/source_episodes.json").read_text())
    episodes += json.loads(args.wave_manifest.read_text())["episodes"]
    seen_seeds, seen_hashes = set(), set()
    items, folds = [], []
    for e in episodes:
        raw = args.root / e["run"]
        seed = int(e["seed"])
        with np.load(raw / "belt_start_state.npz") as z:
            digest = hashlib.sha256(z["nodal_state"][0, :, :3].tobytes()).hexdigest()
        if seed in banned_seeds or digest in banned_hashes:
            raise ValueError(f"Evaluation overlap at {seed}")
        if seed in seen_seeds or digest in seen_hashes:
            continue
        seen_seeds.add(seed)
        seen_hashes.add(digest)
        folds.append(int(digest[:8], 16) % 5)
        items.append(extract(raw))
    X, Q, Y = [np.asarray(v, dtype=np.float64) for v in zip(*items)]
    folds = np.array(folds)
    arrays, scores = {}, {}
    for i, tick in enumerate(TICKS):
        y = Y[:, tick:].reshape(len(Y), -1)
        pred, base, avg = [np.empty_like(y) for _ in range(3)]
        for fold in range(5):
            val = folds == fold
            _, b, p = fit(X[:, i], Q[:, i], y, ~val)
            avg[val] = y[~val].mean(axis=0)
            base[val], pred[val] = b[val], p[val]
        def rmse(est):
            close = (est - y).reshape(len(y), -1, 6)[:, 34 - tick]
            return float(np.sqrt(np.mean(close**2)))
        scores[tick] = dict(mean_pose=rmse(avg), measured_state=rmse(base), measured_state_rgb=rmse(pred))
        params, _, _ = fit(X[:, i], Q[:, i], y, np.ones(len(y), dtype=bool))
        arrays.update({f"{k}{tick}": v for k, v in params.items()})
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "approach.npz", **arrays)
    report = dict(n=len(Y), excluded_official_geometries=len(banned_hashes),
                  diagnostic="Pooled left-joint RMSE in radians at first close (frame 34), five folds by initial geometry",
                  scores=scores)
    (args.out / "offline.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
