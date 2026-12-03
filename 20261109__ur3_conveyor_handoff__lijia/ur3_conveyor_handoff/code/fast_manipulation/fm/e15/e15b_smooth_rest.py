"""E15B：把"立体模型平放到带上落平"的状态（e15b_make_garment 那个目录的 flat.npz）用 Taubin 平滑磨掉褶子，当布料的静止形状和平铺模板
（e15_env.py --rest flat）。用户 11-01：衣服别皱巴巴的。
11-01 试过、不行的两种（静止形状一换，开局 0.3 s 衣服就缩成一团，覆盖率 0.51 / 0.67）：
- 立体形状直接往水平面投影（e15b_flat_rest.py）：侧缝那圈 2.5% 的三角形压成面积不到 10% 的窄条；
- 落平的状态把高度压到 15%：褶子斜坡上的三角形也压成了窄条。
面积接近 0 的静止三角形仿真里算不准，开局就有假的应力。Taubin 平滑（λ / μ 交替，整体不缩）把褶子磨平、三角形还是匀称的。
输出到 <新目录>：其余文件照抄，flat.npz = 平滑以后的形状。先打印三角形面积（和立体形状比）的分布。
用法（65 号机）：python e15b_smooth_rest.py <e15b_make_garment.py 的输出目录（里面要有落平的 flat.npz）> <新目录> [--iters 30]"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--iters", type=int, default=30)
ap.add_argument("--lam", type=float, default=0.5)
ap.add_argument("--mu", type=float, default=-0.53)
args = ap.parse_args()

from pxr import Usd, UsdGeom
st = Usd.Stage.Open(str(args.src / "garment.usdc"))          # 留着 stage，不然 prim 跟着被回收
m = UsdGeom.Mesh(st.GetPrimAtPath("/Garment/mesh"))
tri = np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
rest3d = np.load(args.src / "rest_world.npz")["positions"].astype(np.float64)
s0 = np.load(args.src / "flat.npz")["positions"].astype(np.float64)
n = len(s0)
# 一环邻居（无向边）
e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
e = np.unique(np.sort(e, axis=1), axis=0)
deg = np.bincount(e.ravel(), minlength=n).astype(np.float64)


def lap(p):
    acc = np.zeros_like(p)
    np.add.at(acc, e[:, 0], p[e[:, 1]])
    np.add.at(acc, e[:, 1], p[e[:, 0]])
    return acc / np.maximum(deg, 1)[:, None] - p


def areas(p):
    return 0.5 * np.linalg.norm(np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]), axis=1)


a3 = areas(rest3d)
p = s0.copy()
for _ in range(args.iters):
    p = p + args.lam * lap(p)
    p = p + args.mu * lap(p)
belt = s0[:, 2].min()
p[:, 2] = np.maximum(p[:, 2], belt)          # 平滑以后不要钻到带面以下
for nm, q in (("落平的", s0), ("平滑以后", p)):
    r = areas(q) / np.maximum(a3, 1e-12)
    cells = len(np.unique(np.floor(q[:, :2] / 0.01).astype(np.int64), axis=0))
    print(f"{nm}：高 {q[:, 2].max() - q[:, 2].min():.4f} m，俯视 {cells} 格；三角形面积 / 立体形状的：中位数 {np.median(r):.2f}，"
          f"< 0.3 的 {int((r < 0.3).sum())} 个，< 0.1 的 {int((r < 0.1).sum())} 个，> 1.5 的 {int((r > 1.5).sum())} 个")
args.out.mkdir(parents=True, exist_ok=True)
for f in ("garment.usdc", "keypoints.json", "source_to_converted_vertex_indices.npy", "rest_world.npz"):
    shutil.copy2(args.src / f, args.out / f)
np.savez_compressed(args.out / "flat.npz", positions=p.astype(np.float32))
kp = json.loads((args.out / "keypoints.json").read_text())
kp["rest"] = f"settled state Taubin-smoothed ({args.iters} iters), used as rest shape with --rest flat (e15b_smooth_rest.py)"
(args.out / "keypoints.json").write_text(json.dumps(kp, indent=1, ensure_ascii=False) + "\n")
print("写好了：", args.out)
