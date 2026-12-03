"""E15 UR3 双臂传送带衣服展平的仿真环境（Isaac Sim 6.1 + 场景包里的 Isaac Lab 快照）。

场景照用户的场景包（code/UR3_Conveyor_Scene）搭，构件都用包里现成的函数：
- 桌子、两台 UR3 + AG 夹爪（重力补偿：机械臂受 1 g、衣服受 --gravity）；
- 衣服用面状可变形体，材料和碰撞偏移取自包里那条示教的 meta.json；
- 实验室布局：主相机 D435i、相机支架、背景板、两个腕部 D405（restore_inspection_layout）；
- 传送带：E15 的布局文件（make_assets.py 生成，4 m 长），履带片每步按带速写位姿和速度，衣服靠摩擦带着走（conveyor_transport）。
E15 改的地方：
- 衣服先揉成团：捏住随机一点挂起来、再松开，在 2 g 下掉到带子上堆成一团（--settle 秒，带子不动；--crumple rotate 是 10-27 的旧做法）；
- 主相机按布局文件放（默认实测位置，对着两台机械臂中间）；
- 录主相机和两个腕部相机，30 帧/秒。
--mode transport：机械臂不动，只看衣服揉团、上带、往右走（第 A 步：核对场景、主视角、揉团）。
用法见 scripts/e15_run.sh。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# Capture at import time: the source file may be edited while a long batch is
# running, so hashing at episode completion would misidentify loaded code.
ENV_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

RT = Path(os.environ.get("CODE_ROOT") or os.path.join(os.environ["E15_PKG"], "code")) / "UR3_Conveyor_Scene/runtime"
sys.path.insert(0, str(RT))
from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab.physics import PhysicsCfg  # noqa: E402

TEACHER = RT / "fingertip-batches-20261018/group-03/teacher"
TRAJECTORY = RT / "fingertip-offset-2mm-delay-030s-20261018/retarget/ur3_retargeted_trajectory.npz"
TABLE_Z = 0.92
XY_SHIFT = np.array([0.027, 0.35, 0.0])
ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
AG_JOINTS = ["left_main_joint", "left_tip_joint", "right_main_joint", "right_tip_joint"]
BASES = {"Left": (-0.36, 0.02, 0.932), "Right": (0.36, 0.02, 0.932)}
DT = 1 / 90.0


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=1, ensure_ascii=False) + "\n")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    p.add_argument("--physics", default="isaacsim_physx")
    p.add_argument("--layout", type=Path, required=True, help="E15 布局文件（make_assets.py 生成）")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replay-actions", type=Path, default=None,
                   help="验收专用：重放导出数据的 NPZ actions(N,14), fps=30；不运行专家控制器，不算新示教")
    p.add_argument("--replay-state", type=Path, default=None,
                   help="已停用的历史诊断参数：GPU 面状布料不支持可靠的运行中位置恢复")
    p.add_argument("--replay-grasp-targets", type=Path, default=None,
                   help="诊断专用：恢复源专家每臂抓取目标和局部半径；属于条件重放，不代表纯动作重放验收")
    p.add_argument("--replay-initialize-state", action="store_true",
                   help="重放诊断：直接以快照创建布料场景，跳过重新揉团，避免中途切换已有布料状态")
    p.add_argument("--replay-warmup-steps", type=int, default=0,
                   help="诊断专用：动作开始前固定快照预热接触缓存的步数；不计入动作时间")
    p.add_argument("--replay-use-authored-state", action="store_true",
                   help="诊断专用：使用 USD 中已写入的初始快照，跳过运行时布料位置写入")
    p.add_argument("--replay-initialization-dt", type=float, default=None,
                   help="诊断专用：仅缩短创建物理视图的预热步，正式仿真步长不变")
    p.add_argument("--mode", choices=["transport", "demo"], default="transport",
                   help="transport：机械臂不动，只送衣服；demo：脚本专家操作（e15_expert.py）")
    p.add_argument("--grab-x", type=float, default=-0.15, help="demo：右手在哪里合爪（世界 x，m；左臂底座 x = -0.36）")
    p.add_argument("--after", type=float, default=2.0, help="demo：专家进入 hold 以后再录几秒")
    p.add_argument("--gravity", type=float, default=19.62, help="衣服受的重力（m/s²）：2 g = 19.62（场景包和 LeHome 的设定），1 g = 9.81")
    p.add_argument("--seconds", type=float, default=20.0, help="带子开动以后跑几秒")
    p.add_argument("--settle", type=float, default=4.2, help="开头带子不动的时间（秒）：挂 --hang 秒、往下放、松开、堆好")
    p.add_argument("--crumple", choices=["hang", "rotate"], default="hang",
                   help="hang：捏住随机一点挂起来、再松开（默认）；rotate：整张衣服随机转到竖着丢下（10-27 的做法）")
    p.add_argument("--hang", type=float, default=1.0, help="crumple=hang：挂几秒再往下放")
    p.add_argument("--lower-speed", type=float, default=0.25,
                   help="crumple=hang：捏点往下放的速度（m/s），放到离带面 6 cm 松开。直接松手的话衣服顶上从 0.4 m 高掉下来，"
                        "2 g 下撞到带子时约 4 m/s，一步走 4 cm，穿过 2 mm 厚的履带片（10-28 crumple_hang：9 个里 3 个有顶点掉到带面以下）")
    p.add_argument("--speed", type=float, default=None, help="带速（m/s），不给就用布局文件里的")
    p.add_argument("--seed", type=int, default=0, help="揉团的随机种子")
    p.add_argument("--drop-x", type=float, default=-1.55, help="在带子上哪里丢下衣服（世界 x，m）")
    p.add_argument("--drop-y", type=float, default=None, help="丢衣服的世界 y（m），不给就是带子中线")
    p.add_argument("--expert", default="", help="demo：专家参数，覆盖 e15_expert.DEFAULTS。JSON，或者不带引号的 "
                   "k=v,k=v（数值；隔着 ssh / tmux / bash 好几层，JSON 的引号容易被吃掉）")
    p.add_argument("--grasp", choices=["attach", "friction"], default="attach",
                   help="attach：合爪以后，夹在两个垫子之间的布料顶点用 PhysX 顶点-刚体绑定绑到指头上（SoftGym / GarmentLab "
                        "这类仿真的常用做法；垫子之间没有布就抓空）；friction：只靠摩擦（场景包的做法；10-27 试过，带子一拖就滑走）")
    p.add_argument("--rest", choices=["asset", "flat"], default="asset",
                   help="布料的静止形状：asset = 场景包衣服模型本身（立体的衣服，默认）；flat = 参照的平铺样子（实验用，改了布料物理，"
                        "结果要单独标出来）。立体的静止形状让平铺的衣服放到带上边缘翘起来，覆盖率只有 0.883（10-28 batch_flat/flat_ride）")
    p.add_argument("--attach-local", type=float, default=0.0,
                   help="attach 时只绑目标点周围（平铺时这个半径内，m）那一片布；0 = 垫子之间的都绑。从上面夹衣服团只夹得到最上面"
                        "一两层，原来的盒子 4 cm 高，衣服团里一夹几百个顶点（10-28 f2_s2 左手 904 个），衣服挂起来是一坨")
    p.add_argument("--grip-stiffness", type=float, default=50.0, help="AG 夹爪关节刚度（场景包 50）")
    p.add_argument("--grip-effort", type=float, default=6.0, help="AG 夹爪关节力矩上限（N·m，场景包 6）")
    p.add_argument("--flat", action="store_true", help="不揉团，平铺放在带子上")
    p.add_argument("--start-npz", type=Path, default=None,
                   help="从存下来的布料状态开局（某个回合的 final_cloth.npz）：不揉团，x 挪到 --start-x，最低点放到带面上方 3 mm。"
                        "调补救动作用（配 --expert start_fix=1），不算任务数据")
    p.add_argument("--start-x", type=float, default=0.0, help="--start-npz：衣服中心（x 的中位数）放到哪（世界 x，m）")
    p.add_argument("--garment-dir", type=Path, default=None,
                   help="E15B：换一件衣服（e15b_make_garment.py 的输出目录：garment.usdc、keypoints.json、平铺模板 flat.npz，"
                        "没有 flat.npz 时用静止形状 rest_world.npz）；不给就是场景包的长袖")
    p.add_argument("--air-snap", type=float, default=0.0,
                   help="E15B：在空中抓（专家给了 attach_r 的那一下）垫子之间没夹到布时，TCP 这么近（m）、目标点附近的布也算抓住；0 = 不用")
    p.add_argument("--air-drag", type=float, default=0.0,
                   help="E15B 11-04：空气阻力，给法向阻力系数 C_d（平板迎风约 1.2）；0 = 关（默认，之前的批都是关的）。"
                        "Isaac Sim 6.1 的面状可变形体没有空气阻力（只有 linear_damping 0.1），左手一停衣服就像钟摆一样晃回去团在手底下，甩也只是摆。"
                        "开了以后从带子开动起（揉团不变）每个物理步给每个三角形加 F = -0.5 ρ C_d A |v_n| v_n（v_n = 三个顶点平均速度的法向分量），"
                        "平分给三个顶点，按顶点质量（面密度 density × surface_thickness × 平铺面积 / 3）改顶点速度")
    p.add_argument("--air-rho", type=float, default=1.2, help="--air-drag 的空气密度（kg/m³）")
    p.add_argument("--bend-k", type=float, default=1.0,
                   help="E15B：布料弯曲刚度乘这个数（场景包 surface_bend_stiffness = 100）。用户 11-01 嫌衣服皱巴巴的：刚度低，一受压就起满碎褶")
    p.add_argument("--hide-settle", action="store_true",
                   help="E15B：揉团那 --settle 秒不录（录像、joints.npz 都从带子开动开始）。用户 11-01：衣服一出现就要在带子上，"
                        "不要先从空中掉下来")
    p.add_argument("--res", type=int, nargs=2, default=[640, 480], help="主相机分辨率")
    p.add_argument("--wrist-res", type=int, nargs=2, default=[320, 240])
    p.add_argument("--home", type=Path, default=None, help="待机姿态（e15_home.py 解的）；不给就用场景包验证过的初始姿态（机械臂横着伸出去）")
    add_launcher_args(p)
    # 这个版本的 Isaac Lab 由调用方声明 --headless（AppLauncher 读它），要在 add_launcher_args 之后加（同场景包）
    p.add_argument("--headless", action="store_true", help="不开窗口")
    a = p.parse_args()
    if a.replay_state is not None:
        p.error("GPU surface cloth runtime position restore is unsupported (see try_attach comments). Use the source seeded initialization with --replay-actions only; historical snapshot probes are not acceptance runs.")
    if a.replay_state is not None and a.replay_actions is None:
        p.error("--replay-state requires --replay-actions")
    if a.replay_grasp_targets is not None and a.replay_actions is None:
        p.error("--replay-grasp-targets requires --replay-actions")
    if a.replay_initialize_state and a.replay_state is None:
        p.error("--replay-initialize-state requires --replay-state")
    if a.replay_warmup_steps < 0 or (a.replay_warmup_steps and not a.replay_initialize_state):
        p.error("--replay-warmup-steps must be nonnegative and requires --replay-initialize-state")
    if a.replay_use_authored_state and (not a.replay_initialize_state or a.replay_warmup_steps):
        p.error("--replay-use-authored-state requires --replay-initialize-state and no warmup")
    if a.replay_initialization_dt is not None and (
            not a.replay_use_authored_state or not 0 < a.replay_initialization_dt <= DT):
        p.error("--replay-initialization-dt requires authored state and 0 < dt <= 1/90")
    a.enable_cameras, a.require_kit = True, True
    return a


def crumple_rotate(flat: np.ndarray, rng: np.random.Generator, center_xy, belt_top: float):
    """10-27 的做法：平铺的衣服整体随机转到差不多竖着（刚体旋转），从带面上方 2–10 cm 丢下。
    衣服平铺有 0.5 × 0.33 m，竖起来倒下去常常出了带子（带宽 0.38 m）：batch_hem 里 6 个种子 2 个开局不全在带面上。
    10-28 试过只让衣长那边竖起来、袖子顺着带子，反而 8 个里 6 个出界（总是横着倒向带子两边），已经改回原样。"""
    c = flat.mean(0)
    spin = rng.uniform(0, 2 * np.pi)                 # 衣服平面内先转：决定哪一边朝上
    tilt = np.radians(rng.uniform(65, 110))          # 立起来
    yaw = rng.uniform(0, 2 * np.pi)                  # 朝向
    R = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", tilt) * Rotation.from_euler("z", spin)
    p = (flat - c) @ R.as_matrix().T
    lift = rng.uniform(0.02, 0.10)
    p += np.array([center_xy[0], center_xy[1], 0.0]) - [p[:, 0].mean(), p[:, 1].mean(), 0.0]
    p[:, 2] += belt_top + lift - p[:, 2].min()
    return p.astype(np.float32), None, None, {"mode": "rotate", "spin_rad": spin, "tilt_rad": tilt, "yaw_rad": yaw,
                                              "lift_m": lift, "center_world_m": [float(center_xy[0]), float(center_xy[1])]}


def crumple_hang(flat: np.ndarray, rng: np.random.Generator, center_xy, belt_top: float):
    """FlingBot、Cloth Funnels 造初始状态的办法：捏住衣服上随机一点提起来，垂下来以后松手，掉下去自己堆成一团。
    这里：把平铺的衣服刚体转到"捏住的那点在最上面、衣服平面竖直、朝向随机"，最低点离带面 3 cm；
    那一点 1.5 cm 内的顶点在开头用顶点绑定钉在空中（main 里建），挂 --hang 秒（2 g 下自己收成窄长的一条），再松开。
    垂着的衣服很窄，掉下去是往下堆，不会像整张竖着的衣服那样横着倒出带子。
    返回 (初始位置, 钉住的顶点, 钉点的世界位置, 说明)。"""
    c = flat.mean(0)
    P = int(rng.integers(len(flat)))
    u = (c - flat[P]) * [1.0, 1.0, 0.0]
    if np.linalg.norm(u) < 0.03:                     # 捏的地方离衣服中心太近：方向随便取
        u = np.array([np.cos(rng.uniform(0, 2 * np.pi)), 0.0, 0.0]) + [0.0, 1e-3, 0.0]
    u = u / np.linalg.norm(u)                        # 平铺状态里从捏点指向衣服中心 → 转到竖直向下
    w = np.array([0.0, 0.0, 1.0])                    # 平铺时的法向 → 转到水平，大致沿 ±y：垂着的衣服平面顺着带子，
    psi = rng.choice([0.5, 1.5]) * np.pi + rng.uniform(-0.4, 0.4)   # 放下来不会横着摊出带子（crumple_lower 的 s1、s6）
    a1, a2 = np.array([0.0, 0.0, -1.0]), np.array([np.cos(psi), np.sin(psi), 0.0])
    R = np.stack([a1, a2, np.cross(a2, a1)], 1) @ np.stack([u, w, np.cross(w, u)], 1).T
    q = (flat - flat[P]) @ R.T
    # 最低点离带面 12 cm：2 g 下刚开始那一下衣服会往下抻好几厘米，离得太近底下撞到带子、穿过 2 mm 的履带片卡在下面
    # （crumple_lower：最低点离带面 3 cm 时，s0、s2、s7 在第 0.3 秒就有顶点在带面以下 1–3 cm）
    pin = np.array([center_xy[0], center_xy[1], belt_top + 0.12 - q[:, 2].min()])
    near = np.where(np.linalg.norm(flat - flat[P], axis=1) <= 0.015)[0]
    return (q + pin).astype(np.float32), near, pin, {"mode": "hang", "pinch_vertex": P, "yaw_rad": psi,
                                                     "pin_world_m": pin.round(4).tolist(), "pinned_nodes": int(len(near)),
                                                     "center_world_m": [float(center_xy[0]), float(center_xy[1])]}


def coverage(points: np.ndarray, cell: float = 0.01) -> float:
    """俯视投影面积（m²）：衣服顶点落在的 1 cm 格子数 × 格子面积。顶点很密（14544 个），占格子数近似覆盖面积。"""
    ij = np.unique(np.floor(points[:, :2] / cell).astype(np.int64), axis=0)
    return float(len(ij) * cell * cell)


def main(args, physics_cfg):
    import torch
    import warp as wp
    import carb
    import imageio.v2 as imageio
    import omni.kit.app
    import omni.physics.tensors as tensors
    import omni.replicator.core as rep
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg, DeformableObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab_physx.sim.schemas import (PhysxArticulationRootPropertiesCfg, PhysxRigidBodyPropertiesCfg,
                                            PhysxDeformableBodyPropertiesCfg)
    from isaaclab_physx.sim.spawners.materials import PhysxSurfaceDeformableBodyMaterialCfg
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, PhysxSchema, Vt
    from ag_trajectory_retarget import command_width_to_angle
    from restore_inspection_layout import restore_layout
    from scene_layout_overrides import apply_scene_layout, restore_replay_camera
    from tabletop_additions import add_tabletop_assets
    from conveyor_transport import prepare_belt, tread_poses

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    layout = json.loads(args.layout.read_text())
    conv = layout["conveyor"]
    speed = float(conv["belt_speed_m_s"] if args.speed is None else args.speed)
    belt_top = conv["position_world_m"][2] + conv["belt_top_height_above_table_m"]
    meta = json.loads((TEACHER / "meta.json").read_text())
    initial = np.load(TEACHER / "initial_cloth_state.npz")
    if args.garment_dir is None:
        flat = (np.asarray(initial["positions_table_m"], np.float32) + XY_SHIFT + [0, 0, TABLE_Z]).astype(np.float32)
    else:
        gd = args.garment_dir
        flat = np.load(gd / "flat.npz" if (gd / "flat.npz").exists() else gd / "rest_world.npz")["positions"].astype(np.float32)
    rng = np.random.default_rng(args.seed)
    initial_cloth_velocity = None
    if args.replay_initialize_state:
        with np.load(args.replay_state, allow_pickle=False) as checkpoint:
            checkpoint_nodal_state = checkpoint["nodal_state"]
            assert checkpoint_nodal_state.shape == (1, len(flat), 6) and np.isfinite(checkpoint_nodal_state).all()
            start = checkpoint_nodal_state[0, :, :3].astype(np.float32).copy()
            initial_cloth_velocity = checkpoint_nodal_state[0, :, 3:].astype(np.float32).copy()
        args.settle = 0.0
        pin_nodes = pin_pos = None
        crumple = {"replay_initialized_from": str(args.replay_state.resolve())}
    elif args.start_npz is not None:
        s0 = np.load(args.start_npz)["positions"].astype(np.float32)
        shift = np.array([args.start_x - float(np.median(s0[:, 0])), 0.0, belt_top + 0.003 - float(s0[:, 2].min())], np.float32)
        start, crumple = s0 + shift, {"from_npz": str(args.start_npz), "shift_m": shift.round(4).tolist()}
        pin_nodes = pin_pos = None
    elif args.flat:
        shift = np.array([args.drop_x, conv["position_world_m"][1], belt_top + 0.003]) - [flat[:, 0].mean(), flat[:, 1].mean(), flat[:, 2].min()]
        start, crumple = flat + shift.astype(np.float32), {"flat": True}
        pin_nodes = pin_pos = None
    else:
        drop_y = conv["position_world_m"][1] if args.drop_y is None else args.drop_y
        fn = crumple_hang if args.crumple == "hang" else crumple_rotate
        start, pin_nodes, pin_pos, crumple = fn(flat, rng, (args.drop_x, drop_y), belt_top)

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device, physics=physics_cfg,
                                                              render_interval=1, gravity=(0.0, 0.0, -args.gravity)))
    stage = sim.stage
    # Seen_3 s478 exhausted the original 4M contact allocation. This is GPU
    # resource capacity, not a cloth material or expert-controller parameter.
    PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(sim.cfg.physics_prim_path)).CreateGpuMaxDeformableSurfaceContactsAttr(8 * 1048576)

    def box(path, size, position, color):
        cfg = sim_utils.CuboidCfg(size=tuple(size), collision_props=sim_utils.CollisionPropertiesCfg(),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(color), roughness=0.5))
        cfg.func(path, cfg, translation=tuple(position))

    # 桌子照场景包（1.4 × 1.05 的原始桌面，布局文件再放大到 4.2 × 3.15）
    box("/World/Ground", (10, 10, 0.05), (0, 0, -0.025), (0.22, 0.24, 0.26))
    box("/World/Table/Top", (1.4, 1.05, 0.035), (0, 0.35, 0.9025), (0.10, 0.11, 0.12))
    for i, x in enumerate((-0.62, 0.62)):
        for j, y in enumerate((-0.095, 0.795)):
            box(f"/World/Table/Leg{i}{j}", (0.045, 0.045, 0.885), (x, y, 0.4425), (0.48, 0.50, 0.52))
    light = sim_utils.DomeLightCfg(intensity=1200, color=(0.75, 0.75, 0.75))
    light.func("/World/Light", light)

    # 机械臂：初始姿态用场景包验证过的那一个（重定向轨迹的第 0 帧），控制增益同场景包的运行入口（刚度 ×4、阻尼 ×2）
    actions0 = np.asarray(np.load(TRAJECTORY)["actions"][0], dtype=float).reshape(2, 7)
    if args.home is not None:
        hj = json.loads(args.home.read_text())
        actions0 = np.array([[*hj["joints_rad"][s], hj["gripper_width_m"]] for s in ("Left", "Right")])
    home = []
    for one in actions0:
        ang = command_width_to_angle(float(one[6]))
        home.append(np.array([*one[:6], ang, -ang, -ang, ang], dtype=np.float32))
    arms = []
    for idx, side in enumerate(("Left", "Right")):
        cfg = ArticulationCfg(
            prim_path=f"/World/Robots/{side}",
            spawn=sim_utils.UsdFileCfg(usd_path=str(RT / "assets/ur3_ag105145.usdc"),
                                       rigid_props=PhysxRigidBodyPropertiesCfg(disable_gravity=False),
                                       articulation_props=PhysxArticulationRootPropertiesCfg(
                                           enabled_self_collisions=True, solver_position_iteration_count=16,
                                           solver_velocity_iteration_count=16, fix_root_link=True)),
            init_state=ArticulationCfg.InitialStateCfg(pos=BASES[side], rot=(0.0, 0.0, 0.0, 1.0),
                                                       joint_pos=dict(zip(ARM_JOINTS + AG_JOINTS, home[idx])),
                                                       joint_vel={n: 0.0 for n in ARM_JOINTS + AG_JOINTS}),
            actuators={
                "arm": ImplicitActuatorCfg(joint_names_expr=ARM_JOINTS,
                                           joint_effort_limit={"shoulder.*|elbow_joint": 56.0, "wrist.*": 12.0},
                                           joint_velocity_limit=3.15,
                                           stiffness={"shoulder.*|elbow_joint": 8000.0, "wrist.*": 2000.0},
                                           damping={"shoulder.*|elbow_joint": 200.0, "wrist.*": 60.0}),
                "gripper": ImplicitActuatorCfg(joint_names_expr=AG_JOINTS, joint_effort_limit=args.grip_effort,
                                               joint_velocity_limit=1.5, stiffness=args.grip_stiffness,
                                               damping=3.0 * (args.grip_stiffness / 50.0) ** 0.5)})
        arms.append(cfg.class_type(cfg))
        box(f"/World/MountPlates/{side}", (0.23, 0.23, 0.012), (BASES[side][0], 0.02, 0.926), (0.15, 0.17, 0.19))

    # 衣服：面状可变形体。当前形状要在第一个 PhysX actor 建出来之前写进 USD（场景包的经验：之后再设会留下旧的接触状态）
    asset = RT / meta["surface_garment_asset"] if args.garment_dir is None else args.garment_dir / "garment.usdc"
    cloth_cfg = DeformableObjectCfg(
        prim_path="/World/Garment",
        init_state=DeformableObjectCfg.InitialStateCfg(pos=tuple(np.asarray(initial["reset_position_world_m"]) + XY_SHIFT
                                                                  + [0, 0, TABLE_Z - meta["tabletop_z_m"]]),
                                                       rot=tuple(np.asarray(initial["reset_quaternion_xyzw"]))),
        spawn=sim_utils.UsdFileCfg(usd_path=str(asset),
                                   deformable_props=PhysxDeformableBodyPropertiesCfg(
                                       solver_position_iteration_count=32, self_collision=True, linear_damping=0.1,
                                       max_linear_velocity=-1.0, collision_iteration_multiplier=2.0),
                                   physics_material=PhysxSurfaceDeformableBodyMaterialCfg(**{
                                       **meta["surface_physics_material"],
                                       "surface_bend_stiffness": meta["surface_physics_material"]["surface_bend_stiffness"] * args.bend_k})))
    garment = cloth_cfg.class_type(cloth_cfg)
    rest_debug = None
    sim_mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Garment/sim_mesh"))
    col = PhysxSchema.PhysxCollisionAPI.Apply(sim_mesh.GetPrim())
    col.CreateRestOffsetAttr(float(meta["surface_rest_offset_m"]))
    col.CreateContactOffsetAttr(float(meta["surface_contact_offset_m"]))
    for name in ("sim_mesh", "mesh"):
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Garment/" + name))
        prim = mesh.GetPrim()
        original = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        inv = np.linalg.inv(np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())))
        bind = prim.GetAttribute("deformablePose:default:omniphysics:points")
        if args.rest == "flat":
            rest = (flat @ inv[:3, :3] + inv[3, :3]).astype(np.float32)
            prim.CreateAttribute("deformablePose:default:omniphysics:points", Sdf.ValueTypeNames.Point3fArray).Set(
                Vt.Vec3fArray.FromNumpy(rest))
            # 11-01：上面那个只是渲染网格绑到模拟网格的 bindPose；布料物理上的静止形状是模拟网格的 omniphysics:restShapePoints
            # （omni.physx deformableUtils.set_physics_surface_deformable_body）。原来只改 bindPose，布料物理其实没变
            if name == "sim_mesh":
                rs = prim.GetAttribute("omniphysics:restShapePoints")
                if not rs or len(rs.Get() or []) != len(rest):
                    raise RuntimeError("模拟网格没有 omniphysics:restShapePoints，或者顶点数对不上，改不了静止形状")
                rs0 = np.asarray(rs.Get(), np.float64)
                rest_debug = {"orig_rest_minus_points_max_m": float(np.abs(rs0 - original).max()),
                              "orig_rest_bbox_m": (rs0.max(0) - rs0.min(0)).round(4).tolist(),
                              "points_bbox_m": (original.max(0) - original.min(0)).round(4).tolist(),
                              "new_rest_bbox_m": (rest.max(0) - rest.min(0)).round(4).tolist(),
                              "local_to_world_diag": np.round(np.diag(np.linalg.inv(inv))[:3], 4).tolist(),
                              "tri_attr": prim.GetAttribute("omniphysics:restTriVtxIndices").IsValid()}
                rs.Set(Vt.Vec3fArray.FromNumpy(rest))
        elif not bind or not bind.HasAuthoredValueOpinion():
            prim.CreateAttribute("deformablePose:default:omniphysics:points", Sdf.ValueTypeNames.Point3fArray).Set(
                Vt.Vec3fArray.FromNumpy(original))
        local = start @ inv[:3, :3] + inv[3, :3]
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
        velocity_local = np.zeros_like(local, dtype=np.float32) if initial_cloth_velocity is None else initial_cloth_velocity @ inv[:3, :3]
        mesh.CreateVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(velocity_local.astype(np.float32)))

    # 旁观相机（apply_scene_layout 会按布局文件里的 spectator_* 摆它；录一路给录像浏览页看全景）
    from pxr import Gf
    spectator = UsdGeom.Camera.Define(stage, "/World/Cameras/Replay")
    spectator.CreateFocalLengthAttr(24.0)
    spectator.CreateHorizontalApertureAttr(36.0)
    spectator.CreateVerticalApertureAttr(27.0)
    spectator.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
    spectator.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.95, -1.05, 1.85), Gf.Vec3d(0, 0.35, 1.0), Gf.Vec3d(0, 0, 1)).GetInverse())

    # 实验室布局 + E15 布局（相机位置、4 m 传送带、履带片）
    restore_layout(stage, disable_added_collisions=True, report_path=out / "layout_restoration.json")
    layout_report = apply_scene_layout(stage, args.layout, report_path=out / "scene_layout_overrides.json")
    additions = add_tabletop_assets(stage, args.layout)
    belt = prepare_belt(stage, args.layout, speed)
    # 履带片加厚：场景包的履带片只有 2 mm 厚、接触偏移 1 mm，带面下面没有别的碰撞体。衣服放下、被夹爪压、或者挂着的时候
    # 一抻，顶点就穿过履带片卡在带面下面 3–13 mm（10-28 batch_lift7：放下以后 20–56% 的顶点在带面以下，用户看录像发现"穿过传送带"）。
    # 改成 12 mm 厚、接触偏移 3 mm，履带片中线往下挪 5 mm，上表面高度不变（世界 z 仍是 belt_top）；
    # 另外在上面那一段履带片底下垫一块不动的碰撞体兜底（在传送带内部碰撞组里，不和履带片互相碰）。
    tread_t = 0.012
    belt["center_z"] -= (tread_t - 0.002) / 2
    for prim in Usd.PrimRange(stage.GetPrimAtPath(conv["prim_path"] + "/Treads")):
        if not prim.GetName().startswith("Tread_"):
            continue
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                sx, sy, _ = op.Get()
                op.Set(Gf.Vec3f(sx, sy, tread_t))
        PhysxSchema.PhysxCollisionAPI(prim).GetContactOffsetAttr().Set(0.003)
    bed = UsdGeom.Cube.Define(stage, conv["prim_path"] + "/TreadBed")
    bed.CreateSizeAttr(1.0)
    bed.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, float(belt_top - tread_t - 0.012 - conv["position_world_m"][2])))
    bed.AddScaleOp().Set(Gf.Vec3f(float(conv["length_m"]) - 0.05, float(conv["belt_width_m"]), 0.024))
    bed.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(bed.GetPrim())
    write_json(out / "scene_additions.json", {**additions, "belt_speed_m_s": speed, "tread_count": belt["count"]})

    settings = carb.settings.get_settings()
    rep.settings.set_render_rtx_realtime(antialiasing="DLAA")
    settings.set("/rtx-transient/post/aa/limitedOps", True)
    settings.set("/rtx-transient/dlssg/enabled", False)
    rep.orchestrator.set_capture_on_play(False)
    # 近景旁观相机（给录像浏览页）：前右上方看两台机械臂和带子中段。不归 apply_scene_layout 管（它要求旁观相机拍到整张桌子）
    overview = UsdGeom.Camera.Define(stage, "/World/Cameras/E15Overview")
    overview.CreateFocalLengthAttr(26.0)
    overview.CreateHorizontalApertureAttr(36.0)
    overview.CreateVerticalApertureAttr(20.25)
    overview.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
    # 10-28：原来在 (1.55, -1.35, 1.85)、焦距 18，机械臂在画面里太小；挪近、焦距加长
    overview.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.05, -0.95, 1.62), Gf.Vec3d(-0.02, 0.30, 1.04), Gf.Vec3d(0, 0, 1)).GetInverse())
    cams = {"main": ("/World/Cameras/D435i", tuple(args.res)),
            "overview": ("/World/Cameras/E15Overview", (960, 540)),
            "wrist_left": ("/World/Robots/Left/AG105145/base/D405", tuple(args.wrist_res)),
            "wrist_right": ("/World/Robots/Right/AG105145/base/D405", tuple(args.wrist_res))}
    annot = {}
    for key, (path, res) in cams.items():
        product = rep.create.render_product(path, res)
        a = rep.AnnotatorRegistry.get_annotator("rgb")
        a.attach(product)
        annot[key] = a

    if pin_nodes is not None:          # 揉团：捏住的那几个顶点绑在一个小刚体上（不碰撞、不受重力），像履带片一样每步写位姿和速度
        pin_cube = UsdGeom.Cube.Define(stage, "/World/CrumplePin")
        pin_cube.CreateSizeAttr(0.01)
        pin_cube.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pin_pos]))
        pin_cube.CreateVisibilityAttr("invisible")
        UsdPhysics.RigidBodyAPI.Apply(pin_cube.GetPrim()).CreateKinematicEnabledAttr(False)
        UsdPhysics.MassAPI.Apply(pin_cube.GetPrim()).CreateMassAttr(1.0)
        PhysxSchema.PhysxRigidBodyAPI.Apply(pin_cube.GetPrim()).CreateDisableGravityAttr(True)
        pin_prim = stage.DefinePrim("/World/Attachments/CrumplePin", "OmniPhysicsVtxXformAttachment")
        pin_prim.CreateRelationship("omniphysics:src0").SetTargets([Sdf.Path("/World/Garment/sim_mesh")])
        pin_prim.CreateRelationship("omniphysics:src1").SetTargets([Sdf.Path("/World/CrumplePin")])
        pin_prim.CreateAttribute("omniphysics:vtxIndicesSrc0", Sdf.ValueTypeNames.IntArray).Set(
            Vt.IntArray([int(i) for i in pin_nodes]))
        pin_prim.CreateAttribute("omniphysics:localPositionsSrc1", Sdf.ValueTypeNames.Point3fArray).Set(
            Vt.Vec3fArray.FromNumpy((start[pin_nodes] - pin_pos).astype(np.float32)))
        pin_prim.CreateAttribute("omniphysics:attachmentEnabled", Sdf.ValueTypeNames.Bool).Set(True)

    if args.replay_initialization_dt is None:
        sim.reset()
    else:
        # The bundled manager integrates twice while creating tensor views.
        # A full-size warmup changes a freshly authored snapshot before the
        # first recorded action. Override only this process's warmup getter,
        # restoring it before any normal simulation step or recording.
        from isaaclab_physx.physics.physx_manager import PhysxManager
        manager = PhysxManager
        original_getter = manager.__dict__.get("get_physics_dt")
        manager.get_physics_dt = classmethod(lambda cls: args.replay_initialization_dt)
        try:
            sim.reset()
        finally:
            if original_getter is None:
                delattr(manager, "get_physics_dt")
            else:
                manager.get_physics_dt = original_getter
    if layout_report.get("applied"):
        restore_replay_camera(stage, layout_report)
    joint_ids = []
    for idx, arm in enumerate(arms):
        ids, names = arm.find_joints(ARM_JOINTS + AG_JOINTS, preserve_order=True)
        joint_ids.append(ids)
        q = arm.data.joint_pos.torch.clone()
        q[0, ids] = torch.as_tensor(home[idx], device=sim.device)
        arm.write_joint_position_to_sim_index(position=q)
        arm.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        arm.update(DT)
        mass = arm.data.body_mass.torch.to(device=sim.device, dtype=torch.float32)
        force = torch.zeros((*mass.shape, 3), device=sim.device, dtype=torch.float32)
        force[..., 2] = mass * 9.81          # 场景重力是衣服的；机械臂只受 1 g
        arm.permanent_wrench_composer.set_forces_and_torques_index(forces=force, is_global=True)

    # 和场景包一样：reset 以后把布料状态写一遍、再同步一次 Fabric。不这样的话，渲染出来的衣服一直停在初始形状，
    # 物理上它已经跟着带子走了（10-27 第一次跑 E15 就是这样：物理走了 2 m，画面上衣服原地不动）
    state0 = np.concatenate([start, np.zeros_like(start) if initial_cloth_velocity is None else initial_cloth_velocity], axis=1).astype(np.float32)
    if not args.replay_use_authored_state:
        garment.write_nodal_state_to_sim_index(torch.as_tensor(state0[None], device=sim.device))
    sim.forward()
    manager = sim.physics_manager
    if getattr(manager, "_view", None) is not None:
        manager._view.update_articulations_kinematic()
    if hasattr(manager, "_sync_fabric_after_resume"):
        manager._sync_fabric_after_resume()

    from ag_trajectory_retarget import AGKinematics
    kin = AGKinematics()
    bases_w = {}
    for side, arm in zip(("Left", "Right"), arms):
        bid = arm.find_bodies("base_link")[0][0]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(arm.data.body_link_quat_w.torch[0, bid].cpu().numpy()).as_matrix()
        T[:3, 3] = arm.data.body_link_pos_w.torch[0, bid].cpu().numpy()
        bases_w[side] = T
    write_json(out / "bases.json", {k: v.tolist() for k, v in bases_w.items()})
    q_cmd = [h.copy() for h in home]          # 当前下发的关节目标（每臂 10 个：6 个臂 + 4 个 AG）
    ik_seed = {s: home[i][:6].astype(float).copy() for i, s in enumerate(("Left", "Right"))}
    ik_fail = {"Left": 0, "Right": 0}
    ik_fail_phase = {}
    down = Rotation.from_rotvec([np.pi, 0, 0])

    def tool_rot(side, pos, tilt, closing=None):
        """手指朝下，再往外（背离底座）倾 tilt 度；闭合方向水平、和倾斜方向垂直（两个指尖一样高）。
        倾角从 0 涨到 15° 的过程中，闭合方向从待机时的世界 x 慢慢转到这个方向，免得腕部突然拧。
        closing（E15B）：闭合方向直接给定（水平，世界 x、y）——在空中抓垂着的布时取布面的水平法向，两个垫子分在布的两面，
        手指在布面里插下去；倾的方向取这个方向两侧里背离底座的那一侧。"""
        tw = bases_w[side][:2, 3] - np.asarray(pos, float)[:2]
        tw = tw / max(np.linalg.norm(tw), 1e-6)
        if closing is None:
            axis, k = np.array([-tw[1], tw[0], 0.0]), min(1.0, tilt / 15.0)
        else:
            axis, k = np.array([closing[0], closing[1], 0.0], float), 1.0
            axis /= max(np.linalg.norm(axis), 1e-6)
            if axis[1] * tw[0] - axis[0] * tw[1] < 0:       # 指尖倾向 (-axis_y, axis_x)，要背离底座
                axis = -axis
        yaw = (np.arctan2(axis[1], axis[0]) + np.pi / 2) % np.pi - np.pi / 2
        rot = Rotation.from_rotvec([0, 0, yaw * k]) * down
        if tilt:
            rot = Rotation.from_rotvec(axis * np.radians(tilt)) * rot
        return rot.as_matrix()

    def solve(side, pos, width, tilt=0.0, closing=None):
        """先从上一个解接着解；不行再换几个起点（限制每个关节最多跳 0.8 rad）。解不出来返回 None，调用方保持上一个目标。"""
        Binv = np.linalg.inv(bases_w[side])
        T = np.eye(4)
        T[:3, :3] = tool_rot(side, pos, tilt, closing)
        T[:3, 3] = pos
        res = kin.inverse(Binv @ T, ik_seed[side], width, max_evaluations=120)
        if not res.success:
            res, _ = kin.inverse_with_restarts(Binv @ T, ik_seed[side], width, restart_count=4,
                                               max_evaluations=120, max_joint_step=0.8)
        if not res.success:
            ik_fail[side] += 1
            key = f"{side}:{expert.arms[side].state if expert is not None else '-'}"
            ik_fail_phase[key] = ik_fail_phase.get(key, 0) + 1
            return None
        ik_seed[side] = res.joints.copy()
        ang = command_width_to_angle(float(width))
        return np.array([*res.joints, ang, -ang, -ang, ang], dtype=np.float32)

    feas_cache = {}

    def feasible(side, pos, tilt, width=0.06, closing=None):
        """专家规划用：从标准起点解（不看当前姿态），还要手肘在桌面 5 cm 以上、腕部比 TCP 高 3 cm 以上。按 1 cm 缓存。"""
        key = (side, *np.round(np.asarray(pos, float), 2).tolist(), float(tilt),
               None if closing is None else round(float(np.arctan2(closing[1], closing[0])) % np.pi, 1))
        if key in feas_cache:
            return feas_cache[key]
        Bw = bases_w[side]
        Binv = np.linalg.inv(Bw)
        T = np.eye(4)
        T[:3, :3] = tool_rot(side, pos, tilt, closing)
        T[:3, 3] = pos
        pb = Binv[:3, :3] @ np.asarray(pos, float) + Binv[:3, 3]
        seed = np.clip(np.array([np.arctan2(pb[1], pb[0]), -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0]),
                       kin.limits[:, 0], kin.limits[:, 1])
        res, _ = kin.inverse_with_restarts(Binv @ T, seed, width, restart_count=4, max_evaluations=150)
        ok = bool(res.success)
        if ok:
            M, zs = np.eye(4), []
            for joint, angle in zip(kin._joints, res.joints):
                M = M @ joint.relative(angle)
                zs.append((Bw @ M)[2, 3])
            ok = zs[2] > TABLE_Z + 0.05 and zs[3] > pos[2] + 0.03
        feas_cache[key] = ok
        return ok

    def tcp_world(idx, side):
        q = arms[idx].data.joint_pos.torch[0, joint_ids[idx]].cpu().numpy()
        return (bases_w[side] @ kin.forward(q[:6], 0.06))[:3, 3]

    # 夹住布料（--grasp attach）：合爪那一刻，把夹在两个垫子之间的布料顶点用 PhysX 的顶点-刚体绑定
    # （OmniPhysicsVtxXformAttachment）绑到这只手的左指上，张爪时关掉。垫子之间没有布（少于 3 个顶点）就算抓空。
    # 哪些顶点算夹住：TCP 坐标系里 |x| ≤ 间隙/2 + 3 mm、|y| ≤ 1.1 cm、-1.7 cm ≤ z ≤ 2.4 cm（垫子内侧面的实际大小，
    # 指尖那头多留 7 mm：贴着带面的平布是靠指尖贴着带面合拢铲起来的。10-28 lift 里右手抓被拖平的那一截，
    # 原来只多留 3 mm，平铺的一层布在指尖下面，只夹到 0–3 个顶点）。
    # 10-27 试过的两种不行：
    #   只摩擦：提起来没问题，带子一拖就从垫子之间滑走（flag_v3 / w2 / w4：合爪宽度 0–4 mm、夹爪刚度 50–200 都一样）；
    #   每步用张量接口把这些顶点的位置写成跟着 TCP 走（pin）：写进去读回来是对的，但物理走一步又回到自己的轨迹上，
    #   GPU 上的面状布料求解器不认中途写的位置（pindbg_s0：偏差 2 mm 涨到 30 cm）。面状可变形体也不支持 kinematic target。
    attach_state, attach_tried, attach_log, attach_n = {}, {"Left": False, "Right": False}, [], [0]

    def tcp_pose(idx, side, width):
        q = arms[idx].data.joint_pos.torch[0, joint_ids[idx]].cpu().numpy()
        return bases_w[side] @ kin.forward(q[:6], width)

    def body_pose(idx, name):
        bid = arms[idx].find_bodies(name)[0][0]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(arms[idx].data.body_link_quat_w.torch[0, bid].cpu().numpy()).as_matrix()
        T[:3, 3] = arms[idx].data.body_link_pos_w.torch[0, bid].cpu().numpy()
        return T

    def try_attach(idx, side, cloth, width, t):
        T = tcp_pose(idx, side, width)
        loc = (cloth - T[:3, 3]) @ T[:3, :3]
        sel = (np.abs(loc[:, 0]) <= width / 2 + 0.003) & (np.abs(loc[:, 1]) <= 0.011) & (loc[:, 2] >= -0.017) & (loc[:, 2] <= 0.024)
        target = expert.arms[side].node
        r_loc = getattr(expert.arms[side], "attach_r", None) or args.attach_local     # 专家可以按这一下抓改半径（quick 在空中抓）
        replay_air = replay is not None and target is None and any(s != side for s in attach_state)
        allow_snap = bool(getattr(expert.arms[side], "attach_r", None)) or replay_air
        if replay_air:
            r_loc = float(expert.P["q_attach_r"])
        if target is None and replay is not None:
            # A closed gripper must bind one local material patch, rather than
            # multiple distant parts of a folded garment inside the same pads.
            # Use the nearest actual pad-contact vertex, without expert labels.
            candidates = np.flatnonzero(sel)
            if len(candidates) == 0 and replay_air and args.air_snap > 0:
                candidates = np.flatnonzero(np.linalg.norm(loc, axis=1) < args.air_snap)
            if len(candidates):
                target = int(candidates[np.argmin(np.linalg.norm(loc[candidates], axis=1))])
        if r_loc > 0 and target is not None:
            sel &= np.linalg.norm(flat[:, :2] - flat[target, :2], axis=1) <= r_loc
        nodes = np.where(sel)[0]
        rec = {"t_s": round(t, 3), "arm": side, "event": "attach", "nodes": int(len(nodes))}
        # Environment-side grasp metadata for faithful physics diagnostics;
        # these are not additional policy actions or observations.
        rec.update(target_node=int(target) if target is not None else None,
                   local_radius_m=float(r_loc),
                   air_snap_eligible=allow_snap,
                   selected_vertex_indices=[int(node) for node in nodes])
        if len(nodes) < 3 and args.air_snap > 0 and allow_snap:
            # E15B 在空中抓垂着的布：垫子之间没夹到布、可 TCP air_snap 内有目标点附近的布，也算抓住（仿真上的简化：
            # 11-01 b05–b10 空中抓 114 次只成 45 次，抓空的目标点多半离 TCP 只有 1–3 cm——手从上往下插的时候夹爪本体把布顶开了）
            snap = np.linalg.norm(cloth - T[:3, 3], axis=1) < args.air_snap
            if r_loc > 0 and target is not None:
                snap &= np.linalg.norm(flat[:, :2] - flat[target, :2], axis=1) <= r_loc
            if snap.sum() >= 3:
                nodes = np.where(snap)[0]
                rec.update(mode="snap", nodes=int(len(nodes)))
                rec["selected_vertex_indices"] = [int(node) for node in nodes]
        expert.arms[side].grip_ok = len(nodes) >= 3
        rec["closing"] = expert.arms[side].closing
        if len(nodes) < 3:              # 抓空：记下布在夹爪坐标系里在哪（x 闭合方向、y 垫子宽、z 顺着手指往下），分清是方向不对还是被推开了
            near = np.where(np.linalg.norm(cloth - T[:3, 3], axis=1) < 0.04)[0]
            if target is not None:
                rec["target_local_m"] = np.round(loc[target], 4).tolist()
            rec["near4cm"] = int(len(near))
            if len(near):
                ln = np.abs(loc[near])
                rec["near_min_abs_local_m"] = np.round(ln.min(0), 4).tolist()
                rec["near_in_pad_yz"] = int(((ln[:, 1] <= 0.011) & (loc[near, 2] >= -0.017) & (loc[near, 2] <= 0.024)).sum())
        if len(nodes) >= 3:
            B = body_pose(idx, "left_tip")
            local = (cloth[nodes] - B[:3, 3]) @ B[:3, :3]
            attach_n[0] += 1
            path = f"/World/Attachments/{side}_{attach_n[0]}"
            prim = stage.DefinePrim(path, "OmniPhysicsVtxXformAttachment")
            prim.CreateRelationship("omniphysics:src0").SetTargets([Sdf.Path("/World/Garment/sim_mesh")])
            prim.CreateRelationship("omniphysics:src1").SetTargets([Sdf.Path(f"/World/Robots/{side}/AG105145/left_tip")])
            prim.CreateAttribute("omniphysics:vtxIndicesSrc0", Sdf.ValueTypeNames.IntArray).Set(Vt.IntArray([int(i) for i in nodes]))
            prim.CreateAttribute("omniphysics:localPositionsSrc1", Sdf.ValueTypeNames.Point3fArray).Set(
                Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
            prim.CreateAttribute("omniphysics:attachmentEnabled", Sdf.ValueTypeNames.Bool).Set(True)
            attach_state[side] = {"i": idx, "path": path, "nodes": nodes, "local": local}
            rec["prim"] = path
        attach_log.append(rec)

    def detach(side, t):
        st = attach_state.pop(side, None)
        if st is not None:
            stage.GetPrimAtPath(st["path"]).GetAttribute("omniphysics:attachmentEnabled").Set(False)
            attach_log.append({"t_s": round(t, 3), "arm": side, "event": "detach"})

    def attach_check(cloth, t):
        """绑住的顶点离它们该在的地方（指头的位姿 × 局部位置）多远：确认绑定真的起作用。"""
        for side, st in attach_state.items():
            B = body_pose(st["i"], "left_tip")
            want = st["local"] @ B[:3, :3].T + B[:3, 3]
            attach_log.append({"t_s": round(t, 3), "arm": side, "event": "attach_check",
                               "max_err_m": round(float(np.linalg.norm(cloth[st["nodes"]] - want, axis=1).max()), 5)})

    def apply(qs, vs=None):
        """关节位置目标；vs 是速度前馈（同场景包 portable_launch 的 --velocity-feedforward），不给就是 0。
        不加前馈时阻尼项一直往回拉，快速接近时 TCP 落后目标 3 cm 以上（10-27 flag_v2）。"""
        for idx, arm in enumerate(arms):
            arm.actuators.target_command.set_position_index(
                value=torch.as_tensor(qs[idx], device=sim.device).reshape(1, 10), joint_ids=joint_ids[idx])
            vel = torch.zeros((1, 10), device=sim.device) if vs is None else \
                torch.as_tensor(vs[idx], device=sim.device, dtype=torch.float32).reshape(1, 10)
            arm.actuators.target_command.set_velocity_index(value=vel, joint_ids=joint_ids[idx])
            arm.write_data_to_sim()

    def hold():
        for idx, arm in enumerate(arms):
            arm.actuators.target_command.set_position_index(
                value=torch.as_tensor(home[idx], device=sim.device).reshape(1, 10), joint_ids=joint_ids[idx])
            arm.actuators.target_command.set_velocity_index(
                value=torch.zeros((1, 10), device=sim.device), joint_ids=joint_ids[idx])
            arm.write_data_to_sim()

    drag = None
    if args.air_drag > 0:              # --air-drag：三角形（模拟网格的面）、顶点质量都按平铺模板算一次
        fvi_d = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Garment/sim_mesh")).GetFaceVertexIndicesAttr().Get()
        if not fvi_d:
            fvi_d = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Garment/mesh")).GetFaceVertexIndicesAttr().Get()
        tri_d = np.asarray(fvi_d, np.int64).reshape(-1, 3)
        fa = 0.5 * np.linalg.norm(np.cross(flat[tri_d[:, 1]] - flat[tri_d[:, 0]], flat[tri_d[:, 2]] - flat[tri_d[:, 0]]), axis=1)
        va = np.zeros(len(flat))
        np.add.at(va, tri_d.ravel(), np.repeat(fa / 3.0, 3))
        mat = meta["surface_physics_material"]
        sigma = float(mat["density"]) * float(mat["surface_thickness"])
        tt = torch.as_tensor(tri_d, device=sim.device)
        drag = {"t": (tt[:, 0], tt[:, 1], tt[:, 2]), "n": len(flat), "k": 0.5 * args.air_rho * args.air_drag,
                "inv_m": torch.as_tensor(1.0 / np.maximum(va * sigma, 1e-9), device=sim.device, dtype=torch.float32)[:, None],
                "info": {"cd": args.air_drag, "rho": args.air_rho, "areal_density_kg_m2": sigma, "triangles": int(len(tri_d)),
                         "mass_kg": round(float(va.sum() * sigma), 4)}, "max_dv": torch.zeros((), device=sim.device)}

    def apply_drag():
        """--air-drag：读这一步开始时的顶点位置、速度，按三角形法向算空气阻力，改顶点速度写回去（显式一步，|Δv| 不超过 |v| 的一半）。"""
        t0_, t1_, t2_ = drag["t"]
        n = drag["n"]
        x = garment.data.nodal_pos_w.torch.reshape(-1, 3)[:n]
        v_all = garment.data.nodal_vel_w.torch.reshape(-1, 3).clone()
        v = v_all[:n]
        c = torch.cross(x[t1_] - x[t0_], x[t2_] - x[t0_], dim=1)
        a2 = c.norm(dim=1).clamp_min(1e-12)
        nrm = c / a2[:, None]
        vn = (((v[t0_] + v[t1_] + v[t2_]) / 3.0) * nrm).sum(1)
        f = (-drag["k"] * (0.5 * a2) * vn.abs() * vn / 3.0)[:, None] * nrm
        fv = torch.zeros_like(v)
        for ti in drag["t"]:
            fv.index_add_(0, ti, f)
        dv = fv * drag["inv_m"] * DT
        sc = (0.5 * v.norm(dim=1) / dv.norm(dim=1).clamp_min(1e-12)).clamp(max=1.0)
        dv = dv * sc[:, None]
        drag["max_dv"] = torch.maximum(drag["max_dv"], dv.norm(dim=1).max())     # 留在 GPU 上，最后才读，不每步同步
        v_all[:n] = v + dv
        garment.write_nodal_velocity_to_sim_index(v_all.reshape(1, -1, 3).contiguous())

    def read_cloth():
        view = garment.root_view
        raw = view.get_simulation_nodal_positions()
        value = raw if isinstance(raw, torch.Tensor) else wp.to_torch(raw)
        return value.reshape(view.count, view.max_simulation_nodes_per_body, 3)[0].detach().cpu().numpy().copy()

    def read_cloth_velocity():
        view = garment.root_view
        raw = view.get_simulation_nodal_velocities()
        value = raw if isinstance(raw, torch.Tensor) else wp.to_torch(raw)
        return value.reshape(view.count, view.max_simulation_nodes_per_body, 3)[0].detach().cpu().numpy().copy()

    def frame(key):
        v = np.asarray(annot[key].get_data())
        return np.ascontiguousarray(v[:, :, :3], dtype=np.uint8) if v.ndim == 3 and v.shape[0] > 0 else None

    physics = tensors.create_simulation_view("torch")
    treads = physics.create_rigid_body_view(conv["prim_path"] + "/Treads/Tread_*")
    if treads.count != belt["count"]:
        raise RuntimeError("履带片不全")
    t_idx = torch.arange(treads.count, device=sim.device, dtype=torch.int32)
    pin_view, pin_released = None, False
    if pin_nodes is not None:
        pin_view = physics.create_rigid_body_view("/World/CrumplePin")
        pin_idx = torch.arange(1, device=sim.device, dtype=torch.int32)
    order = np.array([int(p.rsplit("_", 1)[1]) for p in treads.prim_paths])
    writers = {k: imageio.get_writer(str(out / f"{k}.mp4"), fps=30, codec="libx264", quality=8, macro_block_size=16,
                                     ffmpeg_log_level="error", output_params=["-movflags", "+faststart"]) for k in cams}
    for _ in range(20):
        sim.render()

    def snap(tag):
        for k in cams:
            f = frame(k)
            if f is not None:
                imageio.imwrite(out / f"{k}_{tag}.png", f)
    if not args.hide_settle:
        snap("initial")
    flat_area = coverage(flat)
    rows, distance, tick = [], 0.0, 0
    track_t, track_p = [], []          # 每 30 步存一份布料位置（每 4 个顶点取 1 个），事后画俯视图看形状
    bad_start, start_on_belt = None, None
    n_settle, n_total = int(round(args.settle / DT)), int(round((args.settle + args.seconds) / DT))
    expert = None
    trace = []
    if args.mode == "demo":
        from e15_expert import Expert
        hj = json.loads(args.home.read_text()) if args.home is not None else None
        home_tcp = hj["tcp_world_m"] if hj else {s: tcp_world(i, s).tolist() for i, s in enumerate(("Left", "Right"))}
        if args.expert.strip().startswith("{"):
            over = json.loads(args.expert)
        else:
            def num(v):
                try:
                    return float(v)
                except ValueError:
                    return v.strip()          # strategy=pull 这类字符串
            over = {k.strip(): num(v) for k, v in (kv.split("=") for kv in args.expert.split(",") if kv.strip())}
        params = {"grab_x": args.grab_x, **over}
        # 布料边界顶点（只属于一个三角形的边），专家挑点时奖励抓边
        fvi = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Garment/sim_mesh")).GetFaceVertexIndicesAttr().Get()
        if not fvi:                      # 模拟网格没存面就用渲染网格（两者顶点一样多、一一对应）
            fvi = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Garment/mesh")).GetFaceVertexIndicesAttr().Get()
        tri = np.asarray(fvi).reshape(-1, 3)
        edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
        uniq, cnt = np.unique(edges, axis=0, return_counts=True)
        boundary = np.unique(uniq[cnt == 1])
        # 衣服的"角"：LeHome 这件长袖的 check_point（原始网格的顶点号），用场景包的对应表换成这里的顶点号
        if args.garment_dir is None:
            lh = json.loads((RT / "assets/long_sleeve/TCLC_002_obj_exp.json").read_text())["check_point"]
            to_conv = np.load(RT / "assets/long_sleeve/source_to_converted_vertex_indices.npy")
            kp_names = ["shoulder_l", "shoulder_r", "cuff_l", "cuff_r", "hem_l", "hem_r"]
            keypoints = {n: int(to_conv[i]) for n, i in zip(kp_names, lh)}
        else:                            # 换过的衣服：e15b_make_garment.py 已经换好顶点号，另外有领口几个点
            keypoints = {k: int(v) for k, v in json.loads((args.garment_dir / "keypoints.json").read_text())["names"].items()}
        expert = Expert(speed, belt_top, home_tcp, flat, feasible, params, boundary=boundary, keypoints=keypoints, tri=tri,
                        bases={s: bases_w[s][:2, 3] for s in ("Left", "Right")})
        write_json(out / "expert_params.json", expert.P)
    q_prev, q_next, done_at = [q.copy() for q in q_cmd], [q.copy() for q in q_cmd], None
    replay = None
    replay_start_tick = n_settle
    replay_close_since = {s: None for s in ("Left", "Right")}
    replay_previous_width = {s: np.nan for s in ("Left", "Right")}
    if args.replay_actions is not None:
        if expert is None:
            raise ValueError("--replay-actions requires --mode demo for recording")
        with np.load(args.replay_actions, allow_pickle=False) as source:
            replay = source["actions"].astype(np.float32)
            assert float(source["fps"]) == 30
            offset = float(source["start_time_s"]) if "start_time_s" in source else 0.0
            assert np.isfinite(offset) and offset >= 0
            replay_start_tick += int(round(offset / DT))
        assert replay.ndim == 2 and replay.shape[1] == 14 and len(replay) > 0
        assert np.isfinite(replay).all()
        assert np.all((replay[:, [6, 13]] >= 0) & (replay[:, [6, 13]] <= .145))
        # Retain the environment's attachment mechanism, without expert target
        # vertex selection, IK, or observation-dependent trajectory replanning.
        for arm_state in expert.arms.values():
            arm_state.node = None
            arm_state.attach_r = None
        if args.replay_grasp_targets is not None:
            targets = json.loads(args.replay_grasp_targets.read_text())
            for side in ("Left", "Right"):
                target = int(targets[side]["node"])
                assert 0 <= target < len(flat)
                expert.arms[side].node = target
                radius = targets[side].get("attach_r")
                assert radius is None or (np.isfinite(radius) and radius > 0)
                expert.arms[side].attach_r = radius
        expert.phase = "replay"
        expert.log = []
    # 训练数据（30 Hz，和录像帧对齐）：每帧录两台臂的实测关节角（6 个臂关节 + 4 个夹爪关节，顺序同 ARM_JOINTS + AG_JOINTS），
    # 每次解 IK 录下发的关节目标和夹爪开口指令。录像第 k 帧是第 3k 步之后截的图，对应的动作是第 3k 步解出来的目标
    rec = {"frame_tick": [], "q": [], "cmd_tick": [], "q_cmd": [], "width_cmd": []}
    t0 = time.time()
    app = omni.kit.app.get_app()
    def restore_replay_cloth(value):
        # Use independent contiguous input buffers: the IsaacLab cache may
        # alias a PhysX read buffer and makes immediate readback insufficient.
        indices = torch.arange(garment.root_view.count, dtype=torch.int32, device=sim.device)
        positions = torch.as_tensor(value[..., :3].copy(), device=sim.device).contiguous()
        velocities = torch.as_tensor(value[..., 3:].copy(), device=sim.device).contiguous()
        garment.root_view.set_simulation_nodal_positions(
            wp.from_torch(positions, dtype=wp.vec3f), wp.from_torch(indices))
        garment.root_view.set_simulation_nodal_velocities(
            wp.from_torch(velocities, dtype=wp.vec3f), wp.from_torch(indices))
    if args.replay_warmup_steps:
        # Restore the same requested state before every preflight step, so
        # contact caches can initialize without changing the requested start.
        # No expert controller, grasp attachment, or action tape runs here.
        warmup_displacements = []
        for _ in range(args.replay_warmup_steps):
            restore_replay_cloth(state0[None])
            hold()
            sim.forward()
            sim.step(render=False)
            for arm in arms:
                arm.update(DT)
            garment.update(DT)
            warmup_displacements.append(float(np.linalg.norm(read_cloth() - start, axis=-1).mean()))
        write_json(out / "replay_warmup.json", {
            "steps": args.replay_warmup_steps,
            "mean_displacement_per_step_m": warmup_displacements,
            "note": "Diagnostic cache initialization only; exact checkpoint restored again at action start.",
        })
    while tick < n_total and app.is_running():
        if tick == n_settle:
            if args.replay_state is not None:
                np.savez_compressed(out / "pre_restore_state.npz",
                    nodal_state=np.concatenate([read_cloth(), read_cloth_velocity()], axis=-1)[None])
                with np.load(args.replay_state, allow_pickle=False) as checkpoint:
                    nodal_state = checkpoint["nodal_state"]
                    assert int(checkpoint["seed"]) == args.seed
                    assert nodal_state.shape == tuple(garment.data.nodal_state_w.torch.shape)
                    assert np.isfinite(nodal_state).all()
                    if not args.replay_use_authored_state:
                        garment.write_nodal_state_to_sim_index(torch.as_tensor(nodal_state, device=sim.device))
                    for i, arm in enumerate(arms):
                        q = arm.data.joint_pos.torch.clone()
                        dq = arm.data.joint_vel.torch.clone()
                        q[0, joint_ids[i]] = torch.as_tensor(checkpoint["q"][i], device=sim.device)
                        dq[0, joint_ids[i]] = torch.as_tensor(checkpoint["dq"][i], device=sim.device)
                        arm.write_joint_position_to_sim_index(position=q)
                        arm.write_joint_velocity_to_sim_index(velocity=dq)
                sim.forward()
                for arm in arms:
                    arm.update(DT)
                garment.update(DT)
                # Read the PhysX view directly. Equality of IsaacLab's cached
                # buffers alone cannot prove the simulator accepted a reset.
                engine_state = np.concatenate([read_cloth(), read_cloth_velocity()], axis=-1)[None]
                diff = np.abs(engine_state - nodal_state)
                write_json(out / "restore_engine_check.json", {
                    "position_max_error_m": float(diff[..., :3].max()),
                    "velocity_max_error_m_s": float(diff[..., 3:].max()),
                    "source": str(args.replay_state.resolve()),
                    "checked_direct_physx_view": True,
                })
            # Observation-only checkpoint. Capture full positions AND velocities
            # before any moving-belt step; preserve the original expert path.
            np.savez_compressed(out / "belt_start_state.npz",
                nodal_state=np.concatenate([read_cloth(), read_cloth_velocity()], axis=-1)[None],
                q=np.stack([arm.data.joint_pos.torch[0, joint_ids[i]].detach().cpu().numpy() for i, arm in enumerate(arms)]),
                dq=np.stack([arm.data.joint_vel.torch[0, joint_ids[i]].detach().cpu().numpy() for i, arm in enumerate(arms)]),
                seed=args.seed, tick=tick, dt_s=DT, source="direct_physx_view")
        v = 0.0 if tick < n_settle else speed
        pose = tread_poses(belt, distance)[order]
        nxt = tread_poses(belt, distance + v * DT)[order]
        vel = np.zeros((treads.count, 6), np.float32)
        vel[:, :3] = (nxt[:, :3] - pose[:, :3]) / DT
        ang, ang2 = 2 * np.arctan2(pose[:, 4], pose[:, 6]), 2 * np.arctan2(nxt[:, 4], nxt[:, 6])
        vel[:, 4] = ((ang2 - ang + np.pi) % (2 * np.pi) - np.pi) / DT
        treads.set_transforms(torch.as_tensor(pose, device=sim.device), t_idx)
        treads.set_velocities(torch.as_tensor(vel, device=sim.device), t_idx)
        distance += v * DT
        if expert is None:
            hold()
        elif replay is not None:
            if tick % 3 == 0:
                q_prev = [q.copy() for q in q_next]
                widths = [np.nan, np.nan]
                if tick >= replay_start_tick:
                    ri = min((tick - replay_start_tick) // 3, len(replay) - 1)
                    t_now = (tick - n_settle) * DT
                    for i, s in enumerate(("Left", "Right")):
                        one = replay[ri, i * 7:(i + 1) * 7]
                        width = float(one[6]); widths[i] = width
                        ang = command_width_to_angle(width)
                        q_next[i] = np.array([*one[:6], ang, -ang, -ang, ang], dtype=np.float32)
                        # Match the reference close -> settle -> carry order.
                        # The closing ramp is already in the exported actions;
                        # only the original t_settle remains after fully closed.
                        opening = width > replay_previous_width[s] + 1e-5
                        replay_previous_width[s] = width
                        if opening or width > float(expert.P["close_w"]) + 1e-6:
                            replay_close_since[s] = None
                            if s in attach_state:
                                detach(s, t_now)
                        else:
                            if replay_close_since[s] is None:
                                replay_close_since[s] = t_now
                            if (s not in attach_state and args.grasp == "attach"
                                    and t_now - replay_close_since[s] + 1e-9 >= float(expert.P["t_settle"])):
                                try_attach(i, s, read_cloth(), width, t_now)
                    if ri == len(replay) - 1 and done_at is None:
                        done_at = tick
                        expert.phase = "replay_done"
                        expert.log.append({"phase": "replay_done", "t_s": round(t_now, 3)})
                rec["cmd_tick"].append(tick)
                rec["q_cmd"].append(np.stack(q_next).astype(np.float32))
                rec["width_cmd"].append(widths)
            a = (tick % 3 + 1) / 3.0
            apply([q_prev[i] + a * (q_next[i] - q_prev[i]) for i in range(2)],
                  [(q_next[i] - q_prev[i]) / (3 * DT) for i in range(2)])
            if done_at is not None and tick - done_at >= int(args.after / DT):
                n_total = tick + 1
        else:
            if tick % 3 == 0:                         # 30 Hz 解一次 IK，中间 3 步线性插值
                cloth_now = read_cloth()
                tcp_now = {s: tcp_world(i, s) for i, s in enumerate(("Left", "Right"))}
                goals = expert.step(max(0.0, (tick - n_settle) * DT), cloth_now, tcp_now) if tick >= n_settle else None
                q_prev = [q.copy() for q in q_next]
                if goals is not None:
                    t_now = (tick - n_settle) * DT
                    for i, s in enumerate(("Left", "Right")):
                        st = expert.arms[s].state
                        if st in ("pending", "app"):
                            attach_tried[s] = False
                        elif st == "carry" and not attach_tried[s]:
                            attach_tried[s] = True
                            if args.grasp == "attach":
                                try_attach(i, s, cloth_now, float(expert.P["close_w"]), t_now)
                            else:
                                expert.arms[s].grip_ok = True
                        elif st in ("reopen", "release", "up", "back", "done") and s in attach_state:
                            detach(s, t_now)
                    if tick % 30 == 0 and attach_state:
                        attach_check(cloth_now, t_now)
                if goals is not None:
                    oks = {}
                    for i, s in enumerate(("Left", "Right")):
                        sol = solve(s, *goals[s])
                        oks[s] = sol is not None
                        if sol is not None:
                            q_next[i] = sol
                        else:
                            # IK 解不出来时手臂停在上一个解，可夹爪开口照样按指令变：不然松手那一刻正好解不出来，夹爪合着不张开，
                            # 绑定虽然关了，布还被两个垫子夹着（摩擦），手臂回待机位时把铺好的衣服拖走（10-28 batch_t6 a_s7：0.70 → 0.42）
                            ang = command_width_to_angle(float(goals[s][1]))
                            q_next[i] = q_next[i].copy()
                            q_next[i][6:] = [ang, -ang, -ang, ang]
                    if tick % 9 == 0:                 # 10 Hz 记一条：目标 / 实际 TCP / 夹爪 / 倾角 / IK 是否解出 / 抓的顶点离 TCP 多远
                        row = {"t": round((tick - n_settle) * DT, 2), "ph": expert.phase}
                        for s in ("Left", "Right"):
                            a = expert.arms[s]
                            d = None if a.node is None else round(float(np.linalg.norm(cloth_now[a.node] - tcp_now[s])), 3)
                            row[s[0]] = [a.state, np.round(goals[s][0], 3).tolist(), np.round(tcp_now[s], 3).tolist(),
                                         round(float(goals[s][1]), 3), round(float(goals[s][2]), 1), oks[s], d]
                        trace.append(row)
                if (expert.phase in ("done", "no_pick") or expert.phase.endswith("_done")) and done_at is None:
                    done_at = tick
                rec["cmd_tick"].append(tick)
                rec["q_cmd"].append(np.stack(q_next).astype(np.float32))
                rec["width_cmd"].append([float(goals[s][1]) if goals is not None else np.nan for s in ("Left", "Right")])
            a = (tick % 3 + 1) / 3.0
            apply([q_prev[i] + a * (q_next[i] - q_prev[i]) for i in range(2)],
                  [(q_next[i] - q_prev[i]) / (3 * DT) for i in range(2)])
            if done_at is not None and tick - done_at >= int(args.after / DT):
                n_total = tick + 1
        if drag is not None and tick >= n_settle:
            apply_drag()
        sim.step(render=False)
        for arm in arms:
            arm.update(DT)
        garment.update(DT)
        sim.render()
        tick += 1
        if tick == n_settle + 1:
            physical_state = np.concatenate([read_cloth(), read_cloth_velocity()], axis=-1)[None]
            np.savez_compressed(out / "state_after_first_step.npz", nodal_state=physical_state)
            # Record the reference expert's first moving-belt step too. This
            # observation lets replay diagnostics distinguish ordinary solver
            # motion from a discontinuity introduced by restoring a checkpoint.
            with np.load(out / "belt_start_state.npz") as belt_start:
                initial_step_displacement = np.linalg.norm(
                    physical_state[..., :3] - belt_start["nodal_state"][..., :3], axis=-1)
            write_json(out / "first_step_evolution.json", {
                "elapsed_physics_s": DT,
                "mean_position_change_m": float(initial_step_displacement.mean()),
                "max_position_change_m": float(initial_step_displacement.max()),
                "is_replay": replay is not None,
            })
        if args.replay_state is not None and tick == n_settle + 1:
            with np.load(out / "pre_restore_state.npz") as previous:
                before = previous["nodal_state"]
            displacement = np.linalg.norm(physical_state[..., :3] - nodal_state[..., :3], axis=-1)
            previous_displacement = np.linalg.norm(physical_state[..., :3] - before[..., :3], axis=-1)
            write_json(out / "restore_evolution_check.json", {
                "elapsed_physics_s": DT,
                "mean_position_change_from_requested_m": float(displacement.mean()),
                "max_position_change_from_requested_m": float(displacement.max()),
                "mean_position_change_from_pre_restore_m": float(previous_displacement.mean()),
                "note": "Diagnostic of first-step reset persistence; not a flattening acceptance result.",
            })
        if args.hide_settle and tick == n_settle:
            snap("initial")
        if tick % 3 == 0 and not (args.hide_settle and tick <= n_settle):
            for k, w in writers.items():
                f = frame(k)
                if f is not None:
                    w.append_data(f)
            if expert is not None:
                rec["frame_tick"].append(tick)
                rec["q"].append(np.stack([arms[i].data.joint_pos.torch[0, joint_ids[i]].cpu().numpy()
                                          for i in range(2)]).astype(np.float32))
        if pin_view is not None and not pin_released:              # 揉团：挂着 → 往下放 → 离带面 6 cm 松开
            t_s = tick * DT
            z_end = belt_top + 0.06
            if tick == int(round(args.hang / DT)):
                hang_end = read_cloth()
                crumple["hanging_bbox_xyz_m"] = (hang_end.max(0) - hang_end.min(0)).round(3).tolist()
                crumple["hanging_lowest_above_belt_m"] = round(float(hang_end[:, 2].min() - belt_top), 4)
            z = pin_pos[2] - max(0.0, t_s - args.hang) * args.lower_speed
            vz = -args.lower_speed if t_s > args.hang else 0.0
            if z <= z_end:
                stage.GetPrimAtPath("/World/Attachments/CrumplePin").GetAttribute("omniphysics:attachmentEnabled").Set(False)
                pin_released = True
                crumple["released_at_s"] = round(t_s, 3)
            else:
                pin_view.set_transforms(torch.tensor([[pin_pos[0], pin_pos[1], z, 0, 0, 0, 1]], device=sim.device,
                                                     dtype=torch.float32), pin_idx)
                pin_view.set_velocities(torch.tensor([[0, 0, vz, 0, 0, 0]], device=sim.device, dtype=torch.float32), pin_idx)
        if tick == n_settle and bad_start is None:        # 揉团丢下来以后、带子开动之前：衣服要全在带面上
            p0 = read_cloth()
            on = (np.abs(p0[:, 1] - conv["position_world_m"][1]) <= conv["belt_width_m"] / 2) & (p0[:, 2] > belt_top - 0.01)
            bad_start = bool(on.mean() < 0.995) and not args.flat and args.start_npz is None   # 平铺放的不算（几个顶点压进履带片缝里 1 cm 就被判作废，10-28 flat_f2）
            start_on_belt = round(float(on.mean()), 4)
            if bad_start and args.mode == "demo":
                n_total = tick + 1                      # 开局就作废：不用再跑了，批量造数据时换下一个种子
        if tick % 30 == 0:
            p = read_cloth()
            if not np.isfinite(p).all():
                raise RuntimeError(f"布料出现 NaN（第 {tick} 步）")
            track_t.append(round((tick - n_settle) * DT, 3))
            track_p.append(p[::4].astype(np.float16))
            rows.append({"t_s": round(tick * DT, 3), "t_belt_s": round((tick - n_settle) * DT, 3), "belt_speed_m_s": v,
                         "center_m": p.mean(0).round(4).tolist(),
                         "z_max_above_belt_m": round(float(p[:, 2].max() - belt_top), 4),
                         "bbox_xy_m": (p[:, :2].max(0) - p[:, :2].min(0)).round(3).tolist(),
                         "coverage": round(coverage(p) / flat_area, 3)})
    for w in writers.values():
        w.close()
    final = read_cloth()
    for k in cams:
        f = frame(k)
        if f is not None:
            imageio.imwrite(out / f"{k}_final.png", f)
    np.savez_compressed(out / "final_cloth.npz", positions=final, start=start)
    if not track_p:  # A reset diagnostic may intentionally run less than 30 ticks.
        track_t.append((tick - n_settle) * DT)
        track_p.append(final[::4].astype(np.float16))
    np.savez_compressed(out / "cloth_track.npz", t_belt_s=np.array(track_t), positions=np.stack(track_p), stride=4,
                        flat=flat[::4])
    if expert is not None:
        np.savez_compressed(out / "joints.npz", **{k: np.asarray(v) for k, v in rec.items()}, dt_s=DT, settle_steps=n_settle,
                            arms=np.array(["Left", "Right"]), joint_names=np.array(ARM_JOINTS + AG_JOINTS))
    report = {"mode": args.mode, "gravity_m_s2": args.gravity, "belt_speed_m_s": speed, "settle_s": args.settle,
              "garment": str(args.garment_dir) if args.garment_dir is not None else "long_sleeve", "hide_settle": args.hide_settle,
              "rest": args.rest, "rest_debug": rest_debug, "bend_k": args.bend_k,
              "air_drag": None if drag is None else {**drag["info"], "max_dv_m_s": round(float(drag["max_dv"]), 4)},
              "grip_stiffness": args.grip_stiffness, "grip_effort": args.grip_effort,
              "seconds": args.seconds, "seed": args.seed, "crumple": crumple, "belt_top_world_z_m": belt_top,
              "flat_area_m2": flat_area, "final_coverage": round(coverage(final) / flat_area, 3),
              "wall_s": round(time.time() - t0, 1), "steps_per_s": round(n_total / max(time.time() - t0, 1e-6), 1),
              "samples": rows}
    report.update(bad_start=bad_start, start_on_belt_fraction=start_on_belt)
    report.update(belt_start_checkpoint="belt_start_state.npz", gpu_deformable_contact_capacity=8 * 1048576)
    report["runtime_provenance"] = {
        "environment_source_sha256_at_import": ENV_SOURCE_SHA256,
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "warp": str(wp.__version__),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if args.replay_warmup_steps:
        report["replay_warmup_steps"] = args.replay_warmup_steps
    if args.replay_use_authored_state:
        report["replay_use_authored_state"] = True
    if args.replay_initialization_dt is not None:
        report["replay_initialization_dt_s"] = args.replay_initialization_dt
    if replay is not None:
        report.update(replay_actions=str(args.replay_actions.resolve()), replay_frames=len(replay),
                      replay_grasp_targets=str(args.replay_grasp_targets.resolve()) if args.replay_grasp_targets is not None else None,
                      replay_conditional_on_expert_targets=args.replay_grasp_targets is not None,
                      replay_initialized_from_checkpoint=args.replay_initialize_state,
                      replay_state=str(args.replay_state.resolve()) if args.replay_state is not None else None,
                      replay_start_time_s=(replay_start_tick-n_settle)*DT,
                      replay_expert_controller_used=False, replay_grip_rule="fully closed plus original t_settle; nearest pad-contact patch; second-hand grasp uses original q_attach_r and air_snap distance while other hand holds; opening detaches")
    on_belt = (np.abs(final[:, 1] - conv["position_world_m"][1]) <= conv["belt_width_m"] / 2) & (final[:, 2] > belt_top - 0.01)
    flat_cells = (final[:, 2] - belt_top) < 0.03
    c = final[:, :2] - final[:, :2].mean(0)
    w, V = np.linalg.eigh(c.T @ c)
    report.update(on_belt_fraction=round(float(on_belt.mean()), 4), low_fraction=round(float(flat_cells.mean()), 4),
                  final_major_axis_deg=round(float(np.degrees(np.arctan2(V[1, -1], V[0, -1]))) % 180, 1),
                  final_bbox_xy_m=(final[:, :2].max(0) - final[:, :2].min(0)).round(3).tolist(),
                  final_z_max_above_belt_m=round(float(final[:, 2].max() - belt_top), 4))
    if expert is not None:
        report.update(expert_log=expert.log, ik_failures=ik_fail, ik_failures_by_state=ik_fail_phase,
                      final_phase=expert.phase, grasp_mode=args.grasp, attach_log=attach_log)
        write_json(out / "trace.json", trace)
    write_json(out / "report.json", report)
    print("E15_RESULT " + json.dumps({k: v for k, v in report.items() if k != "samples"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    args = parse_args()
    try:
        with launch_simulation(cfg=PhysicsCfg(), launcher_args=args) as physics_cfg:
            main(args, physics_cfg)
    except Exception as exc:
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "error.json", {"error": repr(exc), "traceback": traceback.format_exc()})
        raise
