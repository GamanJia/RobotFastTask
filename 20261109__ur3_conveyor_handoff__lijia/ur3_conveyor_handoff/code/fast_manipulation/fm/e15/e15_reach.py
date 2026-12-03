"""E15：用场景里真实的 UR3 + AG 夹爪模型，逐格解逆运动学，扫两台机械臂在带面上够得着哪里（只用 CPU，不起仿真）。

做法：
- 带面上每 4 cm 一个格子。TCP（两个夹爪垫的中点）放在带面上方 --tcp-clearance（默认 1.5 cm），手指朝下。
- 夹爪绕竖直轴转 0° 和 90° 各试一次；都解不出来，再试朝机械臂方向倾 20°。
- 用场景包的 AGKinematics.inverse_with_restarts 解，接受条件和场景包一样：位置误差 1 mm、姿态误差 0.01 rad。
- 再要求手肘、腕部都在桌面以上。
- 两台机械臂 base_link 的世界位姿，取自验证跑导出的场景（scene.usdc）。
- 忽略自碰撞、两臂互相碰撞，以及和传送带支架的碰撞，结果偏乐观；放下时还要留出夹爪下降的余量。
第一版在关节空间随机采样，样本太稀，可达区碎成很多块，换成了现在逐格解 IK 的办法。
用法（65 号机，cgy_isaac61 的 python）：
  python e15_reach.py --scene <验证跑导出的 scene.usdc> --out $RUNS/fast_manipulation/e15/reach
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

RT = Path(os.environ.get("CODE_ROOT") or os.path.join(os.environ["E15_PKG"], "code")) / "UR3_Conveyor_Scene/runtime"
sys.path.insert(0, str(RT))
_KIN = None


def base_link_world(stage, side: str) -> np.ndarray:
    from pxr import Usd, UsdGeom
    for prim in Usd.PrimRange(stage.GetPrimAtPath(f"/World/Robots/{side}")):
        if prim.GetName() == "base_link":
            return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    raise RuntimeError(f"找不到 /World/Robots/{side} 下的 base_link")


def target_pose(p, yaw, tilt, toward):
    """手指（TCP +Z）朝下、闭合方向（+X）绕竖直轴转 yaw；tilt 让手指朝 toward（水平单位向量）方向倾斜。"""
    from scipy.spatial.transform import Rotation as R
    down = R.from_rotvec([np.pi, 0, 0])                      # +Z -> -Z
    rot = R.from_rotvec([0, 0, yaw]) * down
    if tilt:
        axis = np.cross([0, 0, 1], np.r_[toward, 0])
        rot = R.from_rotvec(axis / np.linalg.norm(axis) * np.radians(tilt)) * rot
    T = np.eye(4)
    T[:3, :3] = rot.as_matrix()
    T[:3, 3] = p
    return T


def solve_cell(job):
    global _KIN
    if _KIN is None:
        from ag_trajectory_retarget import AGKinematics
        _KIN = AGKinematics()
    kin = _KIN
    Bw, p, table_z = job
    Binv = np.linalg.inv(Bw)
    pb = Binv[:3, :3] @ p + Binv[:3, 3]
    pan = np.arctan2(pb[1], pb[0])
    toward_world = (Bw[:2, 3] - p[:2]) / max(np.linalg.norm(Bw[:2, 3] - p[:2]), 1e-6)
    seed = np.clip(np.array([pan, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0]), kin.limits[:, 0], kin.limits[:, 1])
    for tilt in (0.0, 20.0):
        for yaw in (0.0, np.pi / 2):
            Tw = target_pose(p, yaw, tilt, toward_world)
            res, _ = kin.inverse_with_restarts(Binv @ Tw, seed, 0.06, restart_count=3, max_evaluations=150)
            if not res.success:
                continue
            T = np.eye(4)
            zs = []
            for joint, angle in zip(kin._joints, res.joints):
                T = T @ joint.relative(angle)
                zs.append((Bw @ T)[2, 3])
            if zs[2] > table_z + 0.05 and zs[3] > p[2] + 0.03:
                return True, tilt
    return False, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--belt-heights", type=float, nargs="+", default=[0.05, 0.10], help="带面离桌面多高（m）")
    ap.add_argument("--tcp-clearance", type=float, default=0.015)
    ap.add_argument("--table-z", type=float, default=0.92)
    ap.add_argument("--step", type=float, default=0.04)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    from pxr import Usd

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(args.scene)
    bases = {s: base_link_world(stage, s) for s in ("Left", "Right")}
    xs = np.round(np.arange(-1.0, 1.0 + 1e-9, args.step), 3)
    ys = np.round(np.arange(0.10, 0.70 + 1e-9, args.step), 3)
    report = {"scene": args.scene, "base_link_world": {s: b[:3, 3].tolist() for s, b in bases.items()},
              "tcp_clearance_m": args.tcp_clearance, "grid_step_m": args.step, "cases": []}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for bh in args.belt_heights:
        z = args.table_z + bh + args.tcp_clearance
        grids, tilted = {}, {}
        for side, Bw in bases.items():
            cells = [(iy, ix) for iy, y in enumerate(ys) for ix, x in enumerate(xs)
                     if np.hypot(x - Bw[0, 3], y - Bw[1, 3]) <= 0.80]
            jobs = [(Bw, np.array([xs[ix], ys[iy], z]), args.table_z) for iy, ix in cells]
            with ProcessPoolExecutor(args.workers) as ex:
                res = list(ex.map(solve_cell, jobs, chunksize=8))
            g = np.zeros((len(ys), len(xs)), bool)
            t = np.zeros_like(g)
            for (iy, ix), (ok, tilt) in zip(cells, res):
                g[iy, ix] = ok
                t[iy, ix] = ok and bool(tilt)
            grids[side], tilted[side] = g, t
        both = grids["Left"] & grids["Right"]
        lines = {}
        for iy, y in enumerate(ys):
            row = {}
            for name, g in (("left", grids["Left"]), ("right", grids["Right"]), ("both", both)):
                xx = xs[g[iy]]
                row[name] = [float(xx.min()), float(xx.max())] if len(xx) else None
            lines[f"{y:.2f}"] = row
        report["cases"].append({"belt_height_above_table_m": bh, "lines_y": lines,
                                "reachable_cells": {s: int(g.sum()) for s, g in grids.items()}, "both_cells": int(both.sum()),
                                "cells_needing_tilt": {s: int(t.sum()) for s, t in tilted.items()}})
        fig, ax = plt.subplots(figsize=(10, 3.8))
        img = grids["Left"].astype(int) + 2 * grids["Right"].astype(int)
        ax.imshow(img, origin="lower", extent=[xs[0] - args.step / 2, xs[-1] + args.step / 2, ys[0] - args.step / 2, ys[-1] + args.step / 2],
                  cmap=matplotlib.colors.ListedColormap(["white", "#7fb3d5", "#f5b041", "#58d68d"]), vmin=0, vmax=3, aspect="equal")
        for yb in (0.225, 0.605):
            ax.axhline(yb, color="k", ls="--", lw=0.8)
        for Bw in bases.values():
            ax.plot(Bw[0, 3], Bw[1, 3], "k^")
        ax.set_title(f"belt top +{bh:.2f} m: blue = left only, orange = right only, green = both (dashed: current belt edges)")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        fig.tight_layout()
        fig.savefig(out / f"reach_h{int(round(bh * 100)):02d}.png", dpi=110)
        plt.close(fig)
    (out / "reach.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    for c in report["cases"]:
        print(f"带面比桌面高 {c['belt_height_above_table_m']:.2f} m：可达格子 {c['reachable_cells']}，两臂都够得着 {c['both_cells']}，要倾斜才够得着 {c['cells_needing_tilt']}")
        for y, row in c["lines_y"].items():
            if any(row.values()):
                print(f"  y = {y}：左臂 {row['left']}，右臂 {row['right']}，两臂都够得着 {row['both']}")
    print("base_link 世界坐标：", report["base_link_world"])


if __name__ == "__main__":
    main()
