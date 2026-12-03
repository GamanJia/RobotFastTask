"""E15B：给 e15b_make_garment.py 转出来的衣服做一个"平的两层布"的静止形状（用户 11-01：衣服别皱巴巴的，扬起来的时候也不要皱）。
LeHome 的模型是穿在身上那样鼓起来的立体形状（这件 T 恤前后隔 12 cm），拿它当静止形状，压平就到处起褶、挂起来也带着褶，铺平边缘还往上翘
（A 平铺放到带上只有 0.883）。这里：x、y 照立体形状往水平面投影，z 按顶点法向的竖直分量放到 ±h（前片 +h、后片 −h、侧缝和袖口那圈在中间），
得到一件平放着的 T 恤；e15_env.py --rest flat 时它就是布料的静止形状，也是平铺模板（覆盖率 1.0 = 这件 T 恤完全平铺）。
输出到 <新目录>：garment.usdc、keypoints.json、source_to_converted_vertex_indices.npy 照抄，flat.npz = 平的形状
（衣长沿世界 y、领口朝 +y，放在带子中线 y = 0.37、最低点在带面上方 1 mm）。先查投影以后有没有压扁、翻过来的三角形。
用法（65 号机）：python e15b_flat_rest.py <e15b_make_garment.py 的输出目录> <新目录> [--h 0.003]"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--h", type=float, default=0.003, help="前片 / 后片离中面多远（m）")
ap.add_argument("--belt-top", type=float, default=1.02)
ap.add_argument("--belt-y", type=float, default=0.37)
args = ap.parse_args()

from pxr import Usd, UsdGeom
st = Usd.Stage.Open(str(args.src / "garment.usdc"))
m = UsdGeom.Mesh(st.GetPrimAtPath("/Garment/mesh"))
P = np.asarray(m.GetPointsAttr().Get(), np.float64)
tri = np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
rest = np.load(args.src / "rest_world.npz")["positions"].astype(np.float64)   # 同一套顶点，已经转成领口朝 +y
assert len(rest) == len(P)

# 顶点法向（面积加权），按网格的朝向；前后两片的法向 z 分量一正一负
fn = np.cross(rest[tri[:, 1]] - rest[tri[:, 0]], rest[tri[:, 2]] - rest[tri[:, 0]])
vn = np.zeros_like(rest)
for k in range(3):
    np.add.at(vn, tri[:, k], fn)
vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
flat = rest.copy()
flat[:, 2] = args.h * vn[:, 2]

a3 = 0.5 * np.linalg.norm(fn, axis=1)
fxy = np.cross(flat[tri[:, 1]] - flat[tri[:, 0]], flat[tri[:, 2]] - flat[tri[:, 0]])
axy = 0.5 * np.linalg.norm(fxy, axis=1)
ratio = axy / np.maximum(a3, 1e-12)
# 翻过来：平的形状里三角形法向 z 的符号和立体形状里那块布朝上 / 朝下不一样（只看明显朝上 / 朝下的那些）
up = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
flip = (np.abs(up) > 0.5) & (np.sign(fxy[:, 2]) != np.sign(up))
print(f"三角形 {len(tri)}：平的形状里面积 < 立体形状的 10% 的 {int((ratio < 0.1).sum())} 个、< 30% 的 {int((ratio < 0.3).sum())} 个；"
      f"明显朝上 / 朝下的里面翻过来的 {int(flip.sum())} 个")
print(f"顶点法向竖直分量：|nz| > 0.7 的 {100 * (np.abs(vn[:, 2]) > 0.7).mean():.0f}%，< 0.3 的（侧缝、袖口那圈）{100 * (np.abs(vn[:, 2]) < 0.3).mean():.0f}%")
print("平的形状大小：", np.round(flat.max(0) - flat.min(0), 4).tolist(), "；面积（单层，俯视 1 cm 格子）",
      len(np.unique(np.floor(flat[:, :2] / 0.01).astype(np.int64), axis=0)), "格")

args.out.mkdir(parents=True, exist_ok=True)
for f in ("garment.usdc", "keypoints.json", "source_to_converted_vertex_indices.npy", "rest_world.npz"):
    shutil.copy2(args.src / f, args.out / f)
world = flat + [0.0 - flat[:, 0].mean(), args.belt_y - flat[:, 1].mean(), args.belt_top + 0.001 - flat[:, 2].min()]
np.savez_compressed(args.out / "flat.npz", positions=world.astype(np.float32))
kp = json.loads((args.out / "keypoints.json").read_text())
kp["rest"] = f"flat two-layer (e15b_flat_rest.py, h = {args.h})"
(args.out / "keypoints.json").write_text(json.dumps(kp, indent=1, ensure_ascii=False) + "\n")
print("写好了：", args.out)
