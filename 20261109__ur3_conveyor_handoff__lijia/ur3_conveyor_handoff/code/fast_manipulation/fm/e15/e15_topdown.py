"""E15：把 cloth_track.npz（e15_env.py 每 1/3 秒存的布料位置）画成俯视图，按高度上色，看衣服在各个时刻的形状。
用法：python e15_topdown.py <运行目录> --t 8.7 10 11.7 12.3 12.7 14  →  <运行目录>/topdown.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("run", type=Path)
ap.add_argument("--t", type=float, nargs="+", required=True, help="带子开动以后的时刻（秒）")
ap.add_argument("--out", default="topdown.png")
a = ap.parse_args()
d = np.load(a.run / "cloth_track.npz")
T, P = d["t_belt_s"], d["positions"].astype(np.float32)
rep = json.loads((a.run / "report.json").read_text())
belt_top, flat_area = rep["belt_top_world_z_m"], rep["flat_area_m2"]
fig, axes = plt.subplots(1, len(a.t), figsize=(3.2 * len(a.t), 3.6), squeeze=False)
for ax, t in zip(axes[0], a.t):
    k = int(np.argmin(np.abs(T - t)))
    p = P[k]
    full = np.unique(np.floor(p[:, :2] / 0.01).astype(int), axis=0)
    cov = len(full) * 1e-4 * 4 / flat_area          # 每 4 个顶点取 1 个，格子数会偏少，只看相对变化
    sc = ax.scatter(p[:, 0], p[:, 1], c=p[:, 2] - belt_top, s=0.3, cmap="viridis", vmin=0, vmax=0.06)
    ax.axhline(0.18, color="k", lw=0.5); ax.axhline(0.56, color="k", lw=0.5)
    c = p[:, :2].mean(0)
    ax.set_xlim(c[0] - 0.3, c[0] + 0.3); ax.set_ylim(0.1, 0.62); ax.set_aspect("equal")
    ax.set_title(f"t={T[k]:.2f}s", fontsize=9)
    ax.tick_params(labelsize=6)
fig.colorbar(sc, ax=axes[0].tolist(), shrink=0.7, label="height above belt (m)")
fig.savefig(a.run / a.out, dpi=110, bbox_inches="tight")
print(a.run / a.out)
