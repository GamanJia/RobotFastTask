"""E15：用场景包的 AGKinematics 解两台机械臂的待机姿态（只用 CPU）。
待机：夹爪朝下，悬在带子近侧边上方，各在自己底座前面一点，不挡主相机看带面；夹爪张开。
场景包原来的初始姿态（重定向轨迹第 0 帧）机械臂是横着伸出去的，占画面又挡带子。
结果写到 --out（JSON：每台臂 6 个关节角 + 夹爪开口），e15_env.py 读它。
用法：python e15_home.py --scene <验证跑导出的 scene.usdc> --out $T3_DATA/e15/e15_home.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e15_reach import RT, base_link_world, target_pose  # noqa: E402,F401


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tcp", type=float, nargs=3, action="append", default=None,
                    help="右臂待机 TCP 候选（世界，m，可给多次，按顺序试）；左臂 x 取反")
    ap.add_argument("--width", type=float, default=0.10)
    args = ap.parse_args()
    from pxr import Usd
    from ag_trajectory_retarget import AGKinematics
    stage = Usd.Stage.Open(args.scene)
    kin = AGKinematics()
    out = {"tcp_world_m": {}, "joints_rad": {}, "gripper_width_m": args.width, "scene": args.scene}
    # 0.32 m 高、离底座 0.22 m 的点（第一版的默认）左臂解不出来：夹爪朝下时腕部要比 TCP 高 0.2 m 多，太高又太靠近底座
    candidates = args.tcp or [[0.26, 0.24, 1.17], [0.28, 0.26, 1.13], [0.30, 0.24, 1.10], [0.30, 0.30, 1.10]]
    for side, sx in (("Left", -1.0), ("Right", 1.0)):
        Bw = base_link_world(stage, side)
        Binv = np.linalg.inv(Bw)
        for c in candidates:
            p = np.array([sx * c[0], c[1], c[2]])
            Tw = target_pose(p, 0.0, 0.0, None)
            pb = Binv[:3, :3] @ p + Binv[:3, 3]
            seed = np.array([np.arctan2(pb[1], pb[0]), -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
            seed = np.clip(seed, kin.limits[:, 0], kin.limits[:, 1])
            res, info = kin.inverse_with_restarts(Binv @ Tw, seed, args.width, restart_count=8)
            if res.success:
                break
            print(side, "候选", c, "解不出来：", res.reason)
        else:
            raise SystemExit(f"{side} 待机姿态的候选都解不出来")
        out["tcp_world_m"][side] = p.tolist()
        out["joints_rad"][side] = [float(v) for v in res.joints]
        print(side, np.round(res.joints, 3), "位置误差", res.position_error)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
