"""E15-C c05: where can the left hand hang the shirt (z = belt + 0.28) at each tilt?  Same check as e15_env.feasible (AGKinematics from a
standard seed, elbow 5 cm above the table, wrist 3 cm above the TCP), bases from a run.  usage: python reach_drag.py <run dir>"""
import json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0, os.path.expanduser("~/workspace/chenguangyu/code/UR3_Conveyor_Scene/runtime"))
from ag_trajectory_retarget import AGKinematics
kin = AGKinematics()
run = sys.argv[1]
bases = {k: np.array(v) for k, v in json.load(open(run + "/bases.json")).items()}
bt = json.load(open(run + "/report.json"))["belt_top_world_z_m"]
TABLE_Z, down = 0.92, Rotation.from_rotvec([np.pi, 0, 0])

def tool_rot(side, pos, tilt):
    tw = bases[side][:2, 3] - np.asarray(pos, float)[:2]
    tw = tw / max(np.linalg.norm(tw), 1e-6)
    axis, k = np.array([-tw[1], tw[0], 0.0]), min(1.0, tilt / 15.0)
    yaw = (np.arctan2(axis[1], axis[0]) + np.pi / 2) % np.pi - np.pi / 2
    rot = Rotation.from_rotvec([0, 0, yaw * k]) * down
    if tilt:
        rot = Rotation.from_rotvec(axis * np.radians(tilt)) * rot
    return rot.as_matrix()

def feasible(side, pos, tilt, width=0.06):
    Bw = bases[side]; Binv = np.linalg.inv(Bw)
    T = np.eye(4); T[:3, :3] = tool_rot(side, pos, tilt); T[:3, 3] = pos
    pb = Binv[:3, :3] @ np.asarray(pos, float) + Binv[:3, 3]
    seed = np.clip(np.array([np.arctan2(pb[1], pb[0]), -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0]), kin.limits[:, 0], kin.limits[:, 1])
    res, _ = kin.inverse_with_restarts(Binv @ T, seed, width, restart_count=4, max_evaluations=150)
    if not res.success:
        return False
    M, zs = np.eye(4), []
    for joint, angle in zip(kin._joints, res.joints):
        M = M @ joint.relative(angle); zs.append((Bw @ M)[2, 3])
    return zs[2] > TABLE_Z + 0.05 and zs[3] > pos[2] + 0.03

xs = np.round(np.arange(-0.12, 0.221, 0.02), 2)
print("Left base", np.round(bases["Left"][:3, 3], 3), " belt top", bt, " hang z = belt + 0.28")
for y in (0.34, 0.30, 0.26):
    for tilt in (35, 45, 60):
        row = "".join("#" if feasible("Left", np.array([x, y, bt + 0.28]), tilt) else "." for x in xs)
        print("y %.2f tilt %2d  x %+.2f..%+.2f  %s" % (y, tilt, xs[0], xs[-1], row))
