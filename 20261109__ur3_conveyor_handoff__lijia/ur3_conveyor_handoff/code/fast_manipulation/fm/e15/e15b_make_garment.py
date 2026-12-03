"""E15B（UR3 传送带展平 B）：把 LeHome 的一件衣服转成场景包那样的面状可变形体资源，e15_env.py --garment-dir 用。
做法照场景包把 LeHome TCLC_002 转成 long_sleeve_source_6_1.usdc 的那一套（11-01 对过：转换后的点 = 原始点 × 0.45、
合并位置重合的点，14746 → 14544 个；网格自己的 0.01 缩放不生效）：
- 原始网格的点 × LeHome 配置里的 scale（m），合并位置重合的点（同一个位置上 UV 缝两边各一份，不合并的话布在缝上是断开的）；
- 根节点 /Garment，渲染网格 /Garment/mesh（三角形、faceVarying 的 UV），一个 OmniPBR 材质（纯色，LeHome 的布料贴图不在这台机器上）；
  模拟网格（/Garment/sim_mesh）由 Isaac Lab 加载时自动生成，和场景包的长袖一样。
输出（<输出目录>/）：
- garment.usdc
- source_to_converted_vertex_indices.npy：原始顶点号 → 新顶点号
- keypoints.json：names = {LeHome 的 6 个角（两肩、两个袖口、下摆两侧）, 领口：collar_back 后中、collar_front 前中、collar_l / collar_r 两头}
  → 新顶点号；领口那一圈是网格边界里离两肩中点最近的那一圈
  裤子（11-03，--kind pant，LeHome 的 Pant_Long / Pant_Short 目录自动认）：LeHome 的 6 个点按 success_checker 的顺序是腰头两点、
  裤长中间两侧、两个裤脚 → waist_l / waist_r、mid_l / mid_r、hem_l / hem_r；腰口那一圈（离腰头两点中点最近的边界圈）的
  waist_back / waist_front / waist_corner_l / waist_corner_r（最左、最右，就是腰头两个角）；body_hw = 1.0：整条裤子都算"主体"。
  还写 kind（top / pant）和 label（录像说明里用的中文名）。
- rest_world.npz：静止形状（立体的衣服）平放、衣长沿世界 y（领口 / 腰头朝 +y、远离机械臂）的位置，平铺模板用它在带上放一次、等它落平（e15b_flat.sh）
用法（65 号机）：python e15b_make_garment.py <LeHome 衣服目录> <输出目录> [--color r,g,b] [--kind auto|top|pant] [--label 中文名]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

KP_NAMES = ["shoulder_l", "shoulder_r", "cuff_l", "cuff_r", "hem_l", "hem_r"]   # LeHome check_point 的顺序（同 e15_env.py）
KP_NAMES_PANT = ["waist_l", "waist_r", "mid_l", "mid_r", "hem_l", "hem_r"]      # LeHome 裤子的 6 个点（success_checker_chanllege.py）

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--color", default="0.20,0.38,0.62", help="衣服颜色（OmniPBR diffuse，0–1）")
ap.add_argument("--kind", default="auto", choices=["auto", "top", "pant"], help="auto：LeHome 目录名里有 Pant 就是裤子")
ap.add_argument("--label", default="", help="录像说明里的中文名（默认按 LeHome 目录名：短袖 / 长袖 / 短裤 / 长裤 + 网格名）")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
kind = args.kind if args.kind != "auto" else ("pant" if "Pant" in str(args.src) else "top")
names6 = KP_NAMES_PANT if kind == "pant" else KP_NAMES

cfg = json.loads(next(args.src.glob("*.json")).read_text())
usd = next(args.src.glob("*.usd"))
st = Usd.Stage.Open(str(usd))
mesh = next(UsdGeom.Mesh(p) for p in st.Traverse() if p.GetTypeName() == "Mesh")
pts = np.asarray(mesh.GetPointsAttr().Get(), np.float64) * float(cfg["scale"][0])
fvc = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
fvi = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
assert (fvc == 3).all(), "只处理三角网格"
st_pv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
uv, uv_interp = (np.asarray(st_pv.Get(), np.float32), st_pv.GetInterpolation()) if st_pv and st_pv.HasValue() else (None, None)

# 合并位置重合的点
key = np.round(pts / 1e-7).astype(np.int64)
_, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
order = np.argsort(first)                 # 新顶点按原来第一次出现的顺序排，尽量保持原来的顺序
rank = np.empty_like(order)
rank[order] = np.arange(len(order))
src2new = rank[inv.ravel()].astype(np.int32)
new_pts = pts[first[order]]
tri = src2new[fvi].reshape(-1, 3)
keep = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
print(f"{usd.name}: {len(pts)} 个点 → {len(new_pts)}（合并 {len(pts) - len(new_pts)}），三角形 {len(tri)}，退化去掉 {int((~keep).sum())}")
tri = tri[keep]
if uv is not None:
    if uv_interp == UsdGeom.Tokens.faceVarying:
        uv = uv.reshape(-1, 3, 2)[keep].reshape(-1, 2)
    elif uv_interp == UsdGeom.Tokens.vertex:
        uv = uv[first[order]]

# 衣服的坐标：LeHome 的网格平放时 x = 袖口到袖口，y = 衣长（领口那头 y 大还是小，按 LeHome 两肩和下摆的位置定），z = 前后
kp = {n: int(src2new[i]) for n, i in zip(names6, cfg["check_point"])}
sh = (new_pts[kp[names6[0]]] + new_pts[kp[names6[1]]]) / 2      # 两肩（裤子：腰头两点）的中点
hm = (new_pts[kp["hem_l"]] + new_pts[kp["hem_r"]]) / 2
up = np.sign(sh[1] - hm[1])               # +1：领口（腰头）那头在 +y
print("关键点（m，网格坐标）：", {n: np.round(new_pts[i], 3).tolist() for n, i in kp.items()}, "领口 / 腰头那头在", "+y" if up > 0 else "-y")

# 网格边界的几圈：领口、两个袖口、下摆。领口那一圈 = 圈的中心离两肩中点最近
edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
uniq, cnt = np.unique(edges, axis=0, return_counts=True)
bnd = uniq[cnt == 1]
parent = {}


def find(a):
    while parent.setdefault(a, a) != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


for a, b in bnd:
    parent[find(int(a))] = find(int(b))
loops = {}
for v in np.unique(bnd):
    loops.setdefault(find(int(v)), []).append(int(v))
loops = sorted((np.array(v) for v in loops.values()), key=len, reverse=True)
for k, lp in enumerate(loops[:8]):
    c = new_pts[lp].mean(0)
    print(f"  边界第 {k} 圈：{len(lp)} 个点，中心 {np.round(c, 3).tolist()}，x {new_pts[lp, 0].min():.3f}–{new_pts[lp, 0].max():.3f}，"
          f"y {new_pts[lp, 1].min():.3f}–{new_pts[lp, 1].max():.3f}")
neck = min(loops[:6], key=lambda lp: np.linalg.norm(new_pts[lp, :2].mean(0) - sh[:2]))   # 领口（裤子：腰口）那一圈
nk = new_pts[neck]
pre, side = ("waist_", "corner_") if kind == "pant" else ("collar_", "")
kp[pre + "back"] = int(neck[np.argmax(up * nk[:, 1])])         # 最靠领口 / 腰头那头（后领中 / 后腰）
kp[pre + "front"] = int(neck[np.argmin(up * nk[:, 1])])        # 前领口最低处 / 前腰
kp[pre + side + "l"] = int(neck[np.argmin(nk[:, 0])])          # 两头（裤子：腰头左右两个角）
kp[pre + side + "r"] = int(neck[np.argmax(nk[:, 0])])
loop_names = [pre + "back", pre + "front", pre + side + "l", pre + side + "r"]
print("领口 / 腰口那一圈：", len(neck), "个点；", {n: np.round(new_pts[kp[n]], 3).tolist() for n in loop_names})
if kind == "top":
    # 下摆那一圈（最靠下摆那头的圈）的最左、最右两点 = 下摆两个角；衣身半宽按它们量（11-03 TNLC_010 的袖口垂得低，
    # "平铺时最下面 5 cm"把袖口也算进去，量出 0.20 m）。e15_expert（衣身上角）和 e15b_body.py（衣身展平率）都认这两个点
    hem_loop = min(loops[:6], key=lambda lp: up * new_pts[lp, 1].mean())
    hk = new_pts[hem_loop]
    kp["hem_corner_l"] = int(hem_loop[np.argmin(hk[:, 0])])
    kp["hem_corner_r"] = int(hem_loop[np.argmax(hk[:, 0])])
    print("下摆那一圈：", len(hem_loop), "个点；", {n: np.round(new_pts[kp[n]], 3).tolist() for n in ("hem_corner_l", "hem_corner_r")})

# 写 USD（结构同场景包的 long_sleeve_source_6_1.usdc）
out_usd = args.out / "garment.usdc"
stage = Usd.Stage.CreateNew(str(out_usd))
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
root = UsdGeom.Xform.Define(stage, "/Garment")
stage.SetDefaultPrim(root.GetPrim())
mat = UsdShade.Material.Define(stage, "/Garment/Looks/OmniPBR")
sh_ = UsdShade.Shader.Define(stage, "/Garment/Looks/OmniPBR/Shader")
sh_.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
sh_.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
sh_.CreateIdAttr("OmniPBR")
sh_.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in args.color.split(",")]))
sh_.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.85)
out_ = sh_.CreateOutput("out", Sdf.ValueTypeNames.Token)
mat.CreateSurfaceOutput("mdl").ConnectToSource(out_)
mat.CreateDisplacementOutput("mdl").ConnectToSource(out_)
mat.CreateVolumeOutput("mdl").ConnectToSource(out_)
m = UsdGeom.Mesh.Define(stage, "/Garment/mesh")
m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(new_pts.astype(np.float32)))
m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tri)))
m.CreateFaceVertexIndicesAttr(Vt.IntArray(tri.ravel().tolist()))
m.CreateDoubleSidedAttr(True)
m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*new_pts.min(0).tolist()), Gf.Vec3f(*new_pts.max(0).tolist())]))
if uv is not None:
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                              UsdGeom.Tokens.faceVarying if uv_interp == UsdGeom.Tokens.faceVarying else UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray.FromNumpy(uv))
UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
stage.GetRootLayer().Save()

np.save(args.out / "source_to_converted_vertex_indices.npy", src2new)
cat = next((c for c in ("Top_Short", "Top_Long", "Pant_Short", "Pant_Long") if c in str(args.src)), "")
label = args.label or (({"Top_Short": "短袖", "Top_Long": "长袖", "Pant_Short": "短裤", "Pant_Long": "长裤"}.get(cat, "衣服"))
                       + f"（LeHome {usd.name.replace('_obj_exp.usd', '')}）")
meta = {"source": str(usd), "scale": cfg["scale"][0], "lehome_check_point": cfg["check_point"], "names": kp,
        "size_m": np.round(new_pts.max(0) - new_pts.min(0), 4).tolist(), "kind": kind, "label": label}
if kind == "pant":
    meta["body_hw"] = 1.0                 # e15b_body.py：整条裤子都算主体（上衣默认按下摆那一条的半宽，不算袖子）
(args.out / "keypoints.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
# 平放、衣长沿世界 y、领口朝 +y（远离机械臂），中心在原点、最低点 z = 0
rest = new_pts.copy()
if up < 0:
    rest[:, :2] *= -1                     # 绕 z 转 180°
rest -= [rest[:, 0].mean(), rest[:, 1].mean(), rest[:, 2].min()]
np.savez_compressed(args.out / "rest_world.npz", positions=rest.astype(np.float32))
print("写好了：", out_usd, "；平放的大小", np.round(rest.max(0) - rest.min(0), 3).tolist())
