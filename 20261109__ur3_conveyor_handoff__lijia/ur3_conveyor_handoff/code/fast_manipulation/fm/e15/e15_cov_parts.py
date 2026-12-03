"""E15：把一个回合最后（或某个时刻）的覆盖率拆开看：衣身自己铺开了多少、两只袖子各铺开了多少、袖子压在衣身上多少，衣身配准误差多大。
各部分的覆盖率 = 这部分顶点占的 1 cm 格子数 ÷ 平铺时这部分占的格子数。
用法（65 号机，cgy_isaac61 的 python）：CODE_ROOT=... python e15_cov_parts.py <运行目录>... [--t 秒]
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--t", type=float, default=None, help="带子开动以后的秒数（cloth_track，每 4 个顶点取 1 个）；不给就用最终的全部顶点")
a = ap.parse_args()
RT = os.environ["CODE_ROOT"] + "/UR3_Conveyor_Scene/runtime"
flat = np.load(RT + "/fingertip-batches-20261018/group-03/teacher/initial_cloth_state.npz")["positions_table_m"].astype(float)


def cells(p):
    return {tuple(c) for c in np.floor(p[:, :2] / 0.01).astype(np.int64)}


for run in a.runs:
    if a.t is None:
        c, f = np.load(run + "/final_cloth.npz")["positions"].astype(float), flat
    else:
        d = np.load(run + "/cloth_track.npz")
        c = d["positions"].astype(float)[int(np.argmin(np.abs(d["t_belt_s"] - a.t)))]
        f = flat[::4]
    fc = f[:, :2] - flat[:, :2].mean(0)
    parts = {"衣身": np.abs(fc[:, 0]) < 0.14, "左袖": fc[:, 0] <= -0.14, "右袖": fc[:, 0] >= 0.14}
    total = len(cells(c)) / len(cells(f))
    out = [f"总 {total:.3f}（相对平铺在带上 {total / 0.883:.3f}）"]
    got = {}
    for k, m in parts.items():
        got[k] = cells(c[m])
        out.append(f"{k} {len(got[k]) / len(cells(f[m])):.2f}")
    overlap = len(got["衣身"] & (got["左袖"] | got["右袖"])) / len(cells(f))
    # 衣身配准（同 e15_expert._register）：二维刚体变换（可以是镜像），去掉误差最大的 30% 再配
    body = np.abs(fc[:, 0]) < 0.12
    P, Q = fc[body], c[body, :2]
    keep = np.ones(len(P), bool)
    for _ in range(3):
        pm, qm = P[keep].mean(0), Q[keep].mean(0)
        U, _, Vt = np.linalg.svd((P[keep] - pm).T @ (Q[keep] - qm))
        R = Vt.T @ U.T
        res = np.linalg.norm((P - pm) @ R.T + qm - Q, axis=1)
        keep = res <= np.percentile(res, 70)
    out.append(f"袖压衣身 {overlap:.2f}")
    out.append(f"衣身配准误差中位数 {np.median(res) * 100:.1f} cm")
    print(f"{os.path.basename(run.rstrip('/')):8s} " + " | ".join(out))
    sys.stdout.flush()
