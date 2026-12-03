"""E15：不起仿真，拿存下的布料快照把专家的状态机走一遍（IK 一律当解得出、抓一律当抓住），查代码错误和挑点结果。
布料不会动，所以只看流程和挑出来的点，不看效果。
用法（65 号机，cgy_isaac61 的 python）：CODE_ROOT=... T3=... RUNS=... python e15_offline_check.py <运行目录> [专家参数 k=v,...]
"""
import json
import os
import sys

import numpy as np

RT = os.environ["CODE_ROOT"] + "/UR3_Conveyor_Scene/runtime"
sys.path.insert(0, os.environ["T3"] + "/fm/e15")
from e15_expert import Expert  # noqa: E402

run = sys.argv[1]
params = {"strategy": "fling2"}
for kv in (sys.argv[2].split(",") if len(sys.argv) > 2 else []):
    k, v = kv.split("=")
    params[k] = float(v) if v.replace(".", "").replace("-", "").isdigit() else v
lh = json.load(open(RT + "/assets/long_sleeve/TCLC_002_obj_exp.json"))["check_point"]
to = np.load(RT + "/assets/long_sleeve/source_to_converted_vertex_indices.npy")
kp = {n: int(to[i]) for n, i in zip(["shoulder_l", "shoulder_r", "cuff_l", "cuff_r", "hem_l", "hem_r"], lh)}
flat = np.load(RT + "/fingertip-batches-20261018/group-03/teacher/initial_cloth_state.npz")["positions_table_m"].astype(float)
d = np.load(run + "/final_cloth.npz")
cloth = np.asarray(d["start"], float).copy()
cloth[:, 0] += -0.10 - float(np.median(cloth[:, 0]))          # 衣服团挪到挑点的地方

ex = Expert(0.05, 1.02, {"Left": [-0.26, 0.24, 1.17], "Right": [0.26, 0.24, 1.17]}, flat, lambda s, p, t: True, params,
            keypoints=kp)
# 配准自检：平铺的样子转 30°、镜像、平移以后，配准误差应该是 0
th = np.radians(30)
Rt = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([1, -1])
moved = flat.copy()
moved[:, :2] = ex.flat_c @ Rt.T + [0.05, 0.37]
Rm, tv = ex._register(moved)
print("register self-test max err (m):", round(float(np.abs(ex.flat_c @ Rm.T + tv - moved[:, :2]).max()), 6))
print("pair on pile:", None if ex._pick_pair(cloth) is None else "found")
t, last = 0.0, None
for k in range(2400):
    ex.step(t, cloth, None)
    for a in ex.arms.values():
        if a.state == "carry" and a.grip_ok is None:
            a.grip_ok = True
    if ex.phase != last:
        print(f"t={t:6.2f} phase {ex.phase:8s} arms " + " ".join(f"{s[0]}:{a.state}" for s, a in ex.arms.items()))
        last = ex.phase
    if ex.phase == "done":
        break
    t += 1 / 30
print("events:", [e.get("event") or e.get("phase") for e in ex.log][:40])
