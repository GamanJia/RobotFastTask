"""E15 调试：拿一次运行存下的布料快照（cloth_track.npz，每 4 个顶点取 1 个），用真实 IK（只用 CPU）重放 pull 策略挑尾巴那一步，
看每个候选点在哪个倾角、哪个预测位置解不出来、为什么。
用法（65 号机，cgy_isaac61 的 python）：CODE_ROOT=... T3=... python e15_debug_pick.py <运行目录> <带子开动后的秒数>
"""
import json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation
RT = os.environ["CODE_ROOT"] + "/UR3_Conveyor_Scene/runtime"
sys.path.insert(0, RT); sys.path.insert(0, os.environ["T3"] + "/fm/e15")
from ag_trajectory_retarget import AGKinematics
from e15_expert import Expert
run = sys.argv[1]; t_query = float(sys.argv[2])
kin = AGKinematics()
bases = {k: np.asarray(v) for k, v in json.load(open(run + "/bases.json")).items()}
down = Rotation.from_rotvec([np.pi, 0, 0])
def tool_rot(side, pos, tilt):
    tw = bases[side][:2, 3] - np.asarray(pos, float)[:2]; tw = tw / max(np.linalg.norm(tw), 1e-6)
    axis = np.array([-tw[1], tw[0], 0.0]); yaw = (np.arctan2(axis[1], axis[0]) + np.pi / 2) % np.pi - np.pi / 2
    rot = Rotation.from_rotvec([0, 0, yaw * min(1.0, tilt / 15.0)]) * down
    if tilt: rot = Rotation.from_rotvec(axis * np.radians(tilt)) * rot
    return rot.as_matrix()
why = {}
def feasible(side, pos, tilt, width=0.06):
    Bw = bases[side]; Binv = np.linalg.inv(Bw); T = np.eye(4); T[:3, :3] = tool_rot(side, pos, tilt); T[:3, 3] = pos
    pb = Binv[:3, :3] @ np.asarray(pos, float) + Binv[:3, 3]
    seed = np.clip(np.array([np.arctan2(pb[1], pb[0]), -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0]), kin.limits[:, 0], kin.limits[:, 1])
    res, _ = kin.inverse_with_restarts(Binv @ T, seed, width, restart_count=4, max_evaluations=150)
    if not res.success:
        why[(side, tuple(np.round(pos, 3)), tilt)] = "ik:" + res.reason; return False
    M, zs = np.eye(4), []
    for j, a in zip(kin._joints, res.joints):
        M = M @ j.relative(a); zs.append((Bw @ M)[2, 3])
    ok = zs[2] > 0.92 + 0.05 and zs[3] > pos[2] + 0.03
    if not ok: why[(side, tuple(np.round(pos, 3)), tilt)] = f"elbow {zs[2]:.3f} wrist {zs[3]:.3f}"
    return ok
d = np.load(run + "/cloth_track.npz"); T, P = d["t_belt_s"], d["positions"].astype(np.float32)
k = int(np.argmin(np.abs(T - t_query))); cloth = P[k]
r = json.load(open(run + "/report.json"))
params = json.load(open(run + "/expert_params.json"))
ex = Expert(0.1, r["belt_top_world_z_m"], {"Left": [-0.26, 0.24, 1.17], "Right": [0.26, 0.24, 1.17]}, d["flat"], feasible, params)
print(f"snapshot t={T[k]:.2f}: x_back {np.percentile(cloth[:,0],3):.3f} x_front {np.percentile(cloth[:,0],97):.3f} cy {np.median(cloth[:,1]):.3f} zmax-belt {cloth[:,2].max()-1.02:.3f}")
x_back = float(np.percentile(cloth[:, 0], 3)); cy = float(np.median(cloth[:, 1]))
cand, score = ex._cands(cloth, cy - 0.14, cy + 0.06, x_back + 0.08)
print("candidates:", len(cand))
top = float(cloth[:, 2].max()) + params["clear"] + 0.015
for idx in cand[np.argsort(-score)][:6]:
    a, g, c = ex._path(cloth[idx], 0.0, params["t_app_tail"]); a[2] = max(a[2], top)
    pts = (a, g, c, c + [0.1 * (params["t_stretch"] + params["t_lay"] + 0.3), 0, 0])
    res = {tilt: [feasible("Left", p, tilt) for p in pts] for tilt in params["tilts"]}
    print(" node", np.round(cloth[idx], 3), "a", np.round(a, 3), "g", np.round(g, 3), {t: "".join("1" if v else "0" for v in vv) for t, vv in res.items()})
for kk, v in list(why.items())[:8]: print("  why", kk, v)
