"""E15：不起仿真，直接从"两只手都抓住了两个袖口"开始把 tpose 后半段（T 字挂开 → 扬 → 放 → 45° 铺 → 补救 → 收手）走一遍，
查代码错误。布料不动（用平铺的样子），IK 一律当解得出、抓一律当抓住。用法：CODE_ROOT=... T3=... python e15_offline_tpose.py"""
import json
import os
import sys

import numpy as np

RT = os.environ["CODE_ROOT"] + "/UR3_Conveyor_Scene/runtime"
sys.path.insert(0, os.environ["T3"] + "/fm/e15")
from e15_expert import Expert  # noqa: E402

lh = json.load(open(RT + "/assets/long_sleeve/TCLC_002_obj_exp.json"))["check_point"]
to = np.load(RT + "/assets/long_sleeve/source_to_converted_vertex_indices.npy")
kp = {n: int(to[i]) for n, i in zip(["shoulder_l", "shoulder_r", "cuff_l", "cuff_r", "hem_l", "hem_r"], lh)}
flat = np.load(RT + "/fingertip-batches-20261018/group-03/teacher/initial_cloth_state.npz")["positions_table_m"].astype(float)
cloth = flat.copy()
cloth[:, :2] += [0.0, 0.37] - flat[:, :2].mean(0)
cloth[:, 2] += 1.02 - flat[:, 2].min()
ex = Expert(0.05, 1.02, {"Left": [-0.26, 0.24, 1.17], "Right": [0.26, 0.24, 1.17]}, flat, lambda s, p, t: True,
            {"strategy": "tpose", "fix_sleeve_only": 0.0}, keypoints=kp)
L, R = ex.arms["Left"], ex.arms["Right"]
L.node, R.node, ex.d_pair_now = kp["cuff_l"], kp["cuff_r"], 0.43
for a in (L, R):
    a.state, a.grip_ok = "carry", True
ex.phase = "grasp_bottom"
t, last = 10.0, None
for k in range(1500):
    ex.step(t, cloth, None)
    for a in ex.arms.values():
        if a.state == "carry" and a.grip_ok is None:
            a.grip_ok = True
    if ex.phase != last:
        print(f"t={t:6.2f} phase {ex.phase:12s} " + " ".join(f"{s[0]}:{a.state}@{np.round(a.target, 2).tolist()}" for s, a in ex.arms.items()))
        last = ex.phase
    if ex.phase == "done":
        break
    t += 1 / 30
print([e for e in ex.log if e.get("phase") == "spread"])
