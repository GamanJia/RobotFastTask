"""E15：生成 4 m 传送带的 USD 资产和 E15 的场景布局文件（只用 CPU，kit-less pxr）。

- 传送带用场景包自带的生成器 real_setup/build_tabletop_conveyor.py：长 4 m（用户 10-27 定"大概 4 米"），带宽和高度沿用 0.38 m / 0.10 m。
- 布局在场景包的 real_setup/tabletop_additions_3m_narrow_20cms.json 上改：
  - 带子中心 y 从 0.415 挪到 0.37：近侧边 0.18，比原来近 4.5 cm。再近就碰到底座的安装板（安装板前沿 y = 0.135，带子支架比带面宽约 3 cm）。
    可达范围的扫描结果见 reach.json：带子远侧一半，两台臂都只有底座正前方一小段够得着。
  - 主相机 D435i 放回实测位置：离底座连线 0.83 m、比桌面高 0.59 m，镜头对着两台机械臂中间，画面里要有两台机械臂。
  - 履带片按 2 cm 一片，数量随长度加到约 400 片。
用法：python make_assets.py --out $T3_DATA/e15（cgy_isaac61 的 python）
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

RT = Path(os.environ.get("CODE_ROOT") or os.path.join(os.environ["E15_PKG"], "code")) / "UR3_Conveyor_Scene/runtime"
sys.path.insert(0, str(RT / "real_setup"))
sys.path.insert(0, str(RT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=float, default=4.0)
    ap.add_argument("--width", type=float, default=0.38)
    ap.add_argument("--height", type=float, default=0.10)
    ap.add_argument("--belt-y", type=float, default=0.37)
    ap.add_argument("--speed", type=float, default=0.10)
    ap.add_argument("--camera", type=float, nargs=3, default=[0.0, 0.83, 1.51])
    ap.add_argument("--look-at", type=float, nargs=3, default=[0.0, 0.16, 1.02])
    ap.add_argument("--name", default="")
    args = ap.parse_args()
    from build_tabletop_conveyor import build

    out = Path(args.out)
    (out / "assets").mkdir(parents=True, exist_ok=True)
    tag = f"{args.length:g}m_w{args.width:g}m_h{args.height:g}m".replace(".", "p")
    asset = out / "assets" / f"tabletop_conveyor_{tag}.usdc"
    report = build(asset, args.length, args.width, args.height)
    base = json.loads((RT / "real_setup/tabletop_additions_3m_narrow_20cms.json").read_text())
    conv = base["conveyor"]
    half = args.length / 2 - 0.02
    perimeter = 4 * half + 2 * math.pi * 0.019
    conv.update({
        "asset": str(asset), "position_world_m": [0.0, args.belt_y, 0.92], "length_m": args.length,
        "belt_width_m": args.width, "belt_top_height_above_table_m": args.height, "belt_speed_m_s": args.speed,
        "tread_count": int(round(perimeter / 0.02)),
        "placement": "E15: long axis left-to-right, near edge moved 4.5 cm toward the UR3 bases for reach",
        "dimensions_status": "E15 simulation size (user 10-27: length about 4 m; may be tuned for success rate)",
    })
    lay = base["scene_layout"]
    lay["main_camera_position_world_m"] = list(args.camera)
    lay["main_camera_look_at_world_m"] = list(args.look_at)
    # 旁观相机保持场景包的远景：apply_scene_layout 要求它拍得到整张放大后的桌子。近景另外加一台（e15_env.py 的 E15Overview）
    base["description"] = ("E15 UR3 conveyor unfolding: 4 m belt, near edge closer to the arms, "
                           "main D435i back at the measured position aimed at both arms")
    base["conveyor"] = conv
    name = args.name or f"e15_layout_{tag}_y{args.belt_y:g}".replace(".", "p")
    path = out / f"{name}.json"
    path.write_text(json.dumps(base, indent=2) + "\n")
    print(json.dumps({"asset": str(asset), "layout": str(path), "tread_count": conv["tread_count"],
                      "asset_report": report}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
