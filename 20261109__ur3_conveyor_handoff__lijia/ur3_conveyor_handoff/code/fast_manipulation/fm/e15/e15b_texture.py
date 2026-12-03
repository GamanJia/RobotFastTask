"""E15B：给 e15b_make_garment.py 转出来的衣服换上 LeHome 的布料贴图（颜色 + 法线），只改外观、不改物理。
11-01 用户嫌衣服"皱巴巴"：纯色、没有法向的网格在 RTX 里按三角面打光，看着像揉过的锡纸（场景包的长袖也没法向，靠贴图遮住）；
打开细分（catmullClark）的话可变形体驱动的渲染网格整个不显示了，不能用。
贴图复制到 <衣服目录>/textures/，原来的 garment.usdc 存成 garment_plain.usdc。
用法（65 号机）：python e15b_texture.py <衣服目录> <LeHome Color_Texture 下的布料目录，如 Fabric079_1K-JPG> [--scale 4] [--tint 0.55,0.7,1.0]"""
import argparse
import shutil
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdShade

ap = argparse.ArgumentParser()
ap.add_argument("garment", type=Path)
ap.add_argument("fabric", type=Path)
ap.add_argument("--scale", type=float, default=4.0, help="贴图在 UV 里重复几次（这件 T 恤的 UV 铺满 0–1）")
ap.add_argument("--tint", default="0.55,0.70,1.0", help="颜色乘上这个（r,g,b）")
args = ap.parse_args()

usd = args.garment / "garment.usdc"
plain = args.garment / "garment_plain.usdc"
if not plain.exists():
    shutil.copy2(usd, plain)
tex = args.garment / "textures"
tex.mkdir(exist_ok=True)
for f in ("BaseColor.jpg", "Normal.jpg"):
    shutil.copy2(args.fabric / f, tex / f)
st = Usd.Stage.Open(str(usd))
sh = UsdShade.Shader(st.GetPrimAtPath("/Garment/Looks/OmniPBR/Shader"))
sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./textures/BaseColor.jpg"))
sh.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./textures/Normal.jpg"))
sh.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(args.scale, args.scale))
sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in args.tint.split(",")]))
sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.9)
st.GetRootLayer().Save()
print("贴图：", args.fabric.name, "重复", args.scale, "次，颜色乘", args.tint, "->", usd)
