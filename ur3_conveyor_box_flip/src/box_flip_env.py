"""Isaac Sim 6.1 simulation environment: UR3 dual-arm conveyor express-box flipping (v2).

Supports BOTH single-episode mode (`--out ...`) and high-throughput persistent-session
batch mode (`--batch-manifest shards/shard_0.json`) with:
  - 100% visually-causal two-stage fast & continuous expert (zero t=0 hidden-face leakage!)
  - Real main-camera D435i frustum + pixel visibility verification at t_trigger
  - 30 Hz synchronized RTX rendering (renders ONLY on 30 Hz capture ticks -> ~3x faster!)
  - Automatic raw PNG Visual Jev keyframe extraction (`entry`, `reveal`, `mid_neg`, `verify_pos`)
  - Per-frame `subgoal_prompt` stored in `joints.npz` for LeRobot v2.1 export
  - Exact 1.0 s (30 frames) clean static `home_pose` tail + `t_place_done_s` timestamp
  - Open-loop 14D action replay (`--replay-actions`)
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

ENV_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
RT = Path(
    os.environ.get(
        "UR3_SCENE_RUNTIME",
        str(WORKSPACE_ROOT / "20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/code/UR3_Conveyor_Scene/runtime"),
    )
)
sys.path.insert(0, str(RT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab.physics import PhysicsCfg  # noqa: E402

TABLE_Z = 0.92
ARM_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
AG_JOINTS = ["left_main_joint", "left_tip_joint", "right_main_joint", "right_tip_joint"]
BASES = {"Left": (-0.36, 0.02, 0.932), "Right": (0.36, 0.02, 0.932)}
DT = 1.0 / 90.0

CANONICAL_FACE_ROTS = {
    "up": Rotation.identity().as_matrix(),
    "bottom": Rotation.from_euler("x", 180.0, degrees=True).as_matrix(),
    "side_px": Rotation.from_euler("y", 90.0, degrees=True).as_matrix(),
    "side_mx": Rotation.from_euler("y", -90.0, degrees=True).as_matrix(),
    "side_py": Rotation.from_euler("x", -90.0, degrees=True).as_matrix(),
    "side_my": Rotation.from_euler("x", 90.0, degrees=True).as_matrix(),
}


def write_json(path: Path, value) -> None:
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    p.add_argument("--physics", default="isaacsim_physx")
    p.add_argument("--layout", type=Path, default=PROJECT_ROOT / "configs/scene_layout.json")
    p.add_argument("--home", type=Path, default=PROJECT_ROOT / "configs/home_pose.json")
    p.add_argument("--catalog", type=Path, default=PROJECT_ROOT / "configs/box_catalog.json")
    p.add_argument("--out", type=Path, default=None, help="Output dir for single-episode mode")
    p.add_argument("--batch-manifest", type=Path, default=None,
                   help="Persistent-session JSON manifest of episodes to collect in one Isaac Sim process")
    p.add_argument("--mode", choices=["transport", "demo"], default="demo")
    p.add_argument("--box-id", default="random_seen")
    p.add_argument("--qr-init",
                   choices=["need_flip", "bottom", "side", "side_px", "side_mx", "side_py", "side_my", "up", "any"],
                   default="need_flip")
    p.add_argument("--yaw-deg", type=float, default=None)
    p.add_argument("--drop-x", type=float, default=-0.33)
    p.add_argument("--drop-y", type=float, default=None)
    p.add_argument("--speed", type=float, default=None)
    p.add_argument("--gravity", type=float, default=9.81)
    p.add_argument("--settle", type=float, default=0.45)
    p.add_argument("--hide-settle", action="store_true", default=True)
    p.add_argument("--record-settle", dest="hide_settle", action="store_false")
    p.add_argument("--seconds", type=float, default=11.0)
    p.add_argument("--after", type=float, default=1.0, help="Exact trailing home_pose hold seconds after done (1.0s = 30 frames)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--expert", default="")
    p.add_argument("--grip-stiffness", type=float, default=380.0)
    p.add_argument("--grip-effort", type=float, default=45.0)
    p.add_argument("--pad-friction", type=float, default=3.2)
    p.add_argument("--replay-actions", type=Path, default=None)
    p.add_argument("--res", type=int, nargs=2, default=[640, 480])
    p.add_argument("--wrist-res", type=int, nargs=2, default=[320, 240])
    p.add_argument("--record-overview", action="store_true", default=True)
    p.add_argument("--no-overview", dest="record_overview", action="store_false")
    p.add_argument("--save-usd", action="store_true")
    add_launcher_args(p)
    p.add_argument("--headless", action="store_true")
    a = p.parse_args()
    if a.out is None and a.batch_manifest is None:
        p.error("Either --out or --batch-manifest must be specified")
    a.enable_cameras, a.require_kit = True, True
    return a


def select_box_and_pose(
    catalog: dict,
    box_id_arg: str,
    qr_init_arg: str,
    yaw_deg_arg: float | None,
    drop_x: float,
    drop_y_arg: float | None,
    belt_top: float,
    rng: np.random.Generator,
) -> tuple[dict, str, np.ndarray, np.ndarray, float]:
    boxes = catalog["boxes"]
    if box_id_arg == "random":
        chosen_id = str(rng.choice(list(boxes.keys())))
    elif box_id_arg == "random_seen":
        chosen_id = str(rng.choice(catalog["seen_ids"]))
    elif box_id_arg == "random_unseen":
        chosen_id = str(rng.choice(catalog["unseen_ids"]))
    else:
        if box_id_arg not in boxes:
            raise ValueError(f"Unknown --box-id {box_id_arg!r}; available: {sorted(boxes.keys())}")
        chosen_id = box_id_arg
    box_meta = boxes[chosen_id]
    size = np.array(box_meta["size_xyz_m"], dtype=float)

    def is_stable_face(face_name: str) -> bool:
        Rm = CANONICAL_FACE_ROTS[face_name]
        iv = int(np.argmax(np.abs(Rm[2, :])))
        other = [size[i] for i in range(3) if i != iv]
        return bool(size[iv] / min(other) <= 1.75)

    if qr_init_arg in CANONICAL_FACE_ROTS:
        face_name = qr_init_arg
    elif qr_init_arg == "side":
        side_cands = [f for f in ("side_px", "side_mx", "side_py", "side_my") if is_stable_face(f)]
        face_name = str(rng.choice(side_cands or ["side_py", "side_my"]))
    elif qr_init_arg == "need_flip":
        side_cands = [f for f in ("side_px", "side_mx", "side_py", "side_my") if is_stable_face(f)]
        if rng.random() < 0.42 or not side_cands:
            face_name = "bottom"
        else:
            face_name = str(rng.choice(side_cands))
    else:
        cands = [f for f in CANONICAL_FACE_ROTS if is_stable_face(f)]
        face_name = str(rng.choice(cands))

    yaw_deg = float(rng.uniform(0.0, 360.0)) if yaw_deg_arg is None else float(yaw_deg_arg)
    R_init = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ CANONICAL_FACE_ROTS[face_name]
    iv = int(np.argmax(np.abs(R_init[2, :])))
    d_vert = float(size[iv])
    drop_y = float(rng.uniform(0.30, 0.34)) if drop_y_arg is None else float(drop_y_arg)
    pos_init = np.array([float(drop_x), drop_y, belt_top + d_vert / 2.0 + 0.002], dtype=float)
    return box_meta, face_name, pos_init, R_init, yaw_deg


def parse_expert_overrides(spec: str) -> dict:
    s = spec.strip()
    if not s:
        return {}
    if s.startswith("{"):
        return json.loads(s)
    out = {}
    for kv in s.split(","):
        if not kv.strip():
            continue
        k, v = kv.split("=", 1)
        try:
            out[k.strip()] = float(v)
        except ValueError:
            out[k.strip()] = v.strip()
    return out


def project_qr_face_main_cam(
    main_rgb: np.ndarray | None,
    box_pos: np.ndarray,
    box_rot: np.ndarray,
    box_size: np.ndarray,
    cam_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    label_scale: float = 0.66,
) -> dict:
    """Project local +Z QR label patch onto main (640x480) image & check real visible label pixels."""
    hx = 0.5 * float(box_size[0]) * label_scale
    hy = 0.5 * float(box_size[1]) * label_scale
    hz = 0.5 * float(box_size[2])
    corners_loc = np.array([
        [-hx, -hy, hz],
        [+hx, -hy, hz],
        [+hx, +hy, hz],
        [-hx, +hy, hz],
    ], dtype=float)
    corners_w = corners_loc @ box_rot.T + box_pos
    corners_h = np.concatenate([corners_w, np.ones((4, 1))], axis=1)
    # USD camera local frame: +X right, +Y up, -Z forward!
    pts_c = (corners_h @ cam_w2c.T)[:, :3]
    if np.any(pts_c[:, 2] >= -0.05):
        return {"in_bounds": False, "proj_area_px": 0.0, "bright_label_px": 0, "pixel_visible_ok": False, "bbox_xyxy": None}
    u = cx + fx * (pts_c[:, 0] / (-pts_c[:, 2]))
    v = cy - fy * (pts_c[:, 1] / (-pts_c[:, 2]))
    h_img, w_img = (480, 640) if main_rgb is None else main_rgb.shape[:2]
    in_bounds = bool(np.all((u >= 4) & (u <= w_img - 5) & (v >= 4) & (v <= h_img - 5)))
    # Shoelace projected polygon area
    area = 0.5 * abs(float(np.dot(u, np.roll(v, -1)) - np.dot(v, np.roll(u, -1))))
    x0, x1 = int(max(0, np.floor(u.min()))), int(min(w_img - 1, np.ceil(u.max())))
    y0, y1 = int(max(0, np.floor(v.min()))), int(min(h_img - 1, np.ceil(v.max())))
    bright_px = 0
    if main_rgb is not None and x1 > x0 and y1 > y0:
        crop = main_rgb[y0 : y1 + 1, x0 : x1 + 1]
        luma = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
        bright_px = int(np.sum(luma > 130.0))
    ok = bool(in_bounds and area >= 220.0 and (main_rgb is None or bright_px >= 90))
    return {
        "in_bounds": in_bounds,
        "proj_area_px": round(area, 1),
        "bright_label_px": bright_px,
        "pixel_visible_ok": ok,
        "bbox_xyxy": [x0, y0, x1, y1],
        "corners_uv": [[round(float(u[i]), 2), round(float(v[i]), 2)] for i in range(4)],
    }


def verify_final_qr_in_image(main_rgb: np.ndarray | None, proj_info: dict) -> str | None:
    """Rectify projected top-face trapezoid via homography and decode QR with cv2.QRCodeDetector."""
    if main_rgb is None:
        return None
    try:
        import cv2
        det = cv2.QRCodeDetector()
        c_uv = proj_info.get("corners_uv")
        if c_uv is not None and len(c_uv) == 4:
            src = np.array(c_uv, dtype=np.float32)
            # Pad slightly outward from label center so QR quiet-zone is intact
            ctr = src.mean(axis=0, keepdims=True)
            src_pad = ctr + 1.18 * (src - ctr)
            dst = np.array([[0, 0], [320, 0], [320, 320], [0, 320]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(src_pad, dst)
            warped = cv2.warpPerspective(main_rgb, M, (320, 320), flags=cv2.INTER_CUBIC)
            data, _, _ = det.detectAndDecode(cv2.cvtColor(warped, cv2.COLOR_RGB2BGR))
            if data:
                return str(data)
        bbox = proj_info.get("bbox_xyxy")
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            h, w = main_rgb.shape[:2]
            pad = 16
            crop = main_rgb[max(0, y0 - pad) : min(h, y1 + pad), max(0, x0 - pad) : min(w, x1 + pad)]
            if crop.size > 0:
                big = cv2.resize(crop, (0, 0), fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                data, _, _ = det.detectAndDecode(cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
                if data:
                    return str(data)
        return None
    except Exception:
        return None


def main(args: argparse.Namespace, physics_cfg) -> None:
    import carb
    import imageio.v2 as imageio
    import isaaclab.sim as sim_utils
    import omni.kit.app
    import omni.physics.tensors as tensors
    import omni.replicator.core as rep
    import torch
    from ag_trajectory_retarget import AGKinematics, command_width_to_angle
    from box_flip_expert import BimanualBoxFlipExpert
    from conveyor_transport import prepare_belt, tread_poses
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationRootPropertiesCfg, PhysxRigidBodyPropertiesCfg
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
    from restore_inspection_layout import restore_layout
    from scene_layout_overrides import apply_scene_layout, restore_replay_camera
    from tabletop_additions import add_tabletop_assets

    layout = json.loads(args.layout.read_text())
    home_cfg = json.loads(args.home.read_text())
    catalog = json.loads(args.catalog.read_text())
    conv = layout["conveyor"]
    speed = float(conv["belt_speed_m_s"] if args.speed is None else args.speed)
    belt_top = float(conv["position_world_m"][2] + conv["belt_top_height_above_table_m"])
    main_cam_pos = np.array(layout["scene_layout"]["main_camera_position_world_m"], dtype=float)
    main_cam_look = np.array(layout["scene_layout"]["main_camera_look_at_world_m"], dtype=float)

    # Build episode job list (either 1 single episode or persistent batch manifest!)
    if args.batch_manifest is not None:
        mdata = json.loads(args.batch_manifest.read_text())
        jobs = mdata["episodes"] if isinstance(mdata, dict) else mdata
    else:
        jobs = [{
            "out": str(args.out.resolve()),
            "box_id": args.box_id,
            "qr_init": args.qr_init,
            "yaw_deg": args.yaw_deg,
            "drop_x": args.drop_x,
            "drop_y": args.drop_y,
            "seed": args.seed,
            "mode": args.mode,
            "replay_actions": str(args.replay_actions) if args.replay_actions else None,
        }]

    # Filter already-completed episodes in batch mode so worker is 100% resumable!
    if args.batch_manifest is not None:
        pending = [j for j in jobs if not (Path(j["out"]) / "report.json").is_file()]
        print(f"[worker] Manifest {args.batch_manifest.name}: {len(pending)}/{len(jobs)} episodes pending", flush=True)
        if not pending:
            return
        jobs = pending

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=DT,
            device=args.device,
            physics=physics_cfg,
            render_interval=1,
            gravity=(0.0, 0.0, -float(args.gravity)),
        )
    )
    stage = sim.stage

    def make_box_prim(path: str, size, position, color):
        cfg = sim_utils.CuboidCfg(
            size=tuple(size),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(color), roughness=0.5),
        )
        cfg.func(path, cfg, translation=tuple(position))

    make_box_prim("/World/Ground", (10, 10, 0.05), (0, 0, -0.025), (0.22, 0.24, 0.26))
    make_box_prim("/World/Table/Top", (1.4, 1.05, 0.035), (0, 0.35, 0.9025), (0.10, 0.11, 0.12))
    for i, x in enumerate((-0.62, 0.62)):
        for j, y in enumerate((-0.095, 0.795)):
            make_box_prim(f"/World/Table/Leg{i}{j}", (0.045, 0.045, 0.885), (x, y, 0.4425), (0.48, 0.50, 0.52))
    light = sim_utils.DomeLightCfg(intensity=1350, color=(0.82, 0.82, 0.82))
    light.func("/World/Light", light)
    UsdGeom.Xform.Define(stage, "/World/Garment")

    home_w = float(home_cfg.get("gripper_width_m", 0.14))
    home_vec = []
    for side in ("Left", "Right"):
        ang = command_width_to_angle(home_w)
        home_vec.append(np.array([*home_cfg["joints_rad"][side], ang, -ang, -ang, ang], dtype=np.float32))

    arms = []
    for idx, side in enumerate(("Left", "Right")):
        cfg = ArticulationCfg(
            prim_path=f"/World/Robots/{side}",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(RT / "assets/ur3_ag105145.usdc"),
                rigid_props=PhysxRigidBodyPropertiesCfg(disable_gravity=False),
                articulation_props=PhysxArticulationRootPropertiesCfg(
                    enabled_self_collisions=True,
                    solver_position_iteration_count=24,
                    solver_velocity_iteration_count=16,
                    fix_root_link=True,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=BASES[side],
                rot=(0.0, 0.0, 0.0, 1.0),
                joint_pos=dict(zip(ARM_JOINTS + AG_JOINTS, home_vec[idx])),
                joint_vel={n: 0.0 for n in ARM_JOINTS + AG_JOINTS},
            ),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=ARM_JOINTS,
                    joint_effort_limit={"shoulder.*|elbow_joint": 56.0, "wrist.*": 12.0},
                    joint_velocity_limit=3.15,
                    stiffness={"shoulder.*|elbow_joint": 8000.0, "wrist.*": 2000.0},
                    damping={"shoulder.*|elbow_joint": 200.0, "wrist.*": 60.0},
                ),
                "gripper": ImplicitActuatorCfg(
                    joint_names_expr=["left_main_joint", "right_main_joint"],
                    joint_effort_limit=float(args.grip_effort),
                    joint_velocity_limit=3.2,
                    stiffness=float(args.grip_stiffness),
                    damping=4.5 * (float(args.grip_stiffness) / 50.0) ** 0.5,
                ),
                "gripper_parallel_tips": ImplicitActuatorCfg(
                    joint_names_expr=["left_tip_joint", "right_tip_joint"],
                    joint_effort_limit=float(args.grip_effort) * 1.5,
                    joint_velocity_limit=5.0,
                    stiffness=float(args.grip_stiffness) * 2.5,
                    damping=6.0 * (float(args.grip_stiffness) / 50.0) ** 0.5,
                ),
            },
        )
        arms.append(cfg.class_type(cfg))
        make_box_prim(f"/World/MountPlates/{side}", (0.23, 0.23, 0.012), (BASES[side][0], 0.02, 0.926), (0.15, 0.17, 0.19))

        pad_mat_prim = stage.GetPrimAtPath(f"/World/Robots/{side}/Materials/AG_contact")
        if pad_mat_prim:
            pmat = UsdPhysics.MaterialAPI.Apply(pad_mat_prim)
            pmat.CreateStaticFrictionAttr(float(args.pad_friction))
            pmat.CreateDynamicFrictionAttr(float(args.pad_friction * 0.88))
            pmat.CreateRestitutionAttr(0.0)
            pxmat = PhysxSchema.PhysxMaterialAPI.Apply(pad_mat_prim)
            pxmat.CreateFrictionCombineModeAttr("max")
            pxmat.CreateRestitutionCombineModeAttr("min")
        for tip_part in ("AG105145/left_tip/part_001", "AG105145/right_tip/part_024"):
            tp = stage.GetPrimAtPath(f"/World/Robots/{side}/{tip_part}")
            if tp:
                pcol = PhysxSchema.PhysxCollisionAPI.Apply(tp)
                pcol.CreateRestOffsetAttr(0.0)
                pcol.CreateContactOffsetAttr(0.002)

    spectator = UsdGeom.Camera.Define(stage, "/World/Cameras/Replay")
    spectator.CreateFocalLengthAttr(24.0)
    spectator.CreateHorizontalApertureAttr(36.0)
    spectator.CreateVerticalApertureAttr(27.0)
    spectator.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
    spectator.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.95, -1.05, 1.85), Gf.Vec3d(0, 0.35, 1.0), Gf.Vec3d(0, 0, 1)).GetInverse()
    )

    first_out = Path(jobs[0]["out"]).resolve()
    first_out.mkdir(parents=True, exist_ok=True)
    restore_layout(stage, disable_added_collisions=True, report_path=first_out / "layout_restoration.json")
    layout_report = apply_scene_layout(stage, args.layout, report_path=first_out / "scene_layout_overrides.json")
    additions = add_tabletop_assets(stage, args.layout)
    belt = prepare_belt(stage, args.layout, speed)

    tread_mat_prim = stage.DefinePrim(conv["prim_path"] + "/TreadPhysicsMaterial", "Material")
    tread_pmat = UsdPhysics.MaterialAPI.Apply(tread_mat_prim)
    tread_pmat.CreateStaticFrictionAttr(1.25)
    tread_pmat.CreateDynamicFrictionAttr(1.05)
    tread_pmat.CreateRestitutionAttr(0.0)
    tread_pxmat = PhysxSchema.PhysxMaterialAPI.Apply(tread_mat_prim)
    tread_pxmat.CreateFrictionCombineModeAttr("average")
    tread_pxmat.CreateRestitutionCombineModeAttr("min")
    tread_mat_shade = UsdShade.Material(tread_mat_prim)

    tread_t = 0.012
    belt["center_z"] -= (tread_t - 0.002) / 2.0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(conv["prim_path"] + "/Treads")):
        if not prim.GetName().startswith("Tread_"):
            continue
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                sx, sy, _ = op.Get()
                op.Set(Gf.Vec3f(sx, sy, tread_t))
        PhysxSchema.PhysxCollisionAPI(prim).GetContactOffsetAttr().Set(0.002)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            tread_mat_shade, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics"
        )
    bed = UsdGeom.Cube.Define(stage, conv["prim_path"] + "/TreadBed")
    bed.CreateSizeAttr(1.0)
    bed.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, float(belt_top - tread_t - 0.012 - conv["position_world_m"][2])))
    bed.AddScaleOp().Set(Gf.Vec3f(float(conv["length_m"]) - 0.05, float(conv["belt_width_m"]), 0.024))
    bed.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(bed.GetPrim())

    # Extract exact main camera intrinsics & world-to-camera matrix from /World/Cameras/D435i
    d435_prim = stage.GetPrimAtPath("/World/Cameras/D435i")
    d435_cam = UsdGeom.Camera(d435_prim)
    fl_mm = float(d435_cam.GetFocalLengthAttr().Get())
    hap_mm = float(d435_cam.GetHorizontalApertureAttr().Get())
    vap_mm = float(d435_cam.GetVerticalApertureAttr().Get())
    w_res, h_res = int(args.res[0]), int(args.res[1])
    fx = fl_mm / hap_mm * w_res
    fy = fl_mm / vap_mm * h_res
    cx, cy = 0.5 * w_res, 0.5 * h_res
    xf_c2w = UsdGeom.XformCache().GetLocalToWorldTransform(d435_prim)
    # Gf.Matrix4d is row-vector convention -> transpose for standard column-vector numpy matrix
    cam_c2w = np.array([[float(xf_c2w[r][c]) for c in range(4)] for r in range(4)], dtype=float).T
    cam_w2c = np.linalg.inv(cam_c2w)

    # Render settings & cameras (created ONCE across the entire persistent session!)
    settings = carb.settings.get_settings()
    rep.settings.set_render_rtx_realtime(antialiasing="DLAA")
    settings.set("/rtx-transient/post/aa/limitedOps", True)
    settings.set("/rtx-transient/dlssg/enabled", False)
    rep.orchestrator.set_capture_on_play(False)

    cams = {
        "main": ("/World/Cameras/D435i", tuple(args.res)),
        "wrist_left": ("/World/Robots/Left/AG105145/base/D405", tuple(args.wrist_res)),
        "wrist_right": ("/World/Robots/Right/AG105145/base/D405", tuple(args.wrist_res)),
    }
    if args.record_overview:
        overview = UsdGeom.Camera.Define(stage, "/World/Cameras/BoxOverview")
        overview.CreateFocalLengthAttr(26.0)
        overview.CreateHorizontalApertureAttr(36.0)
        overview.CreateVerticalApertureAttr(20.25)
        overview.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
        overview.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.05, -0.95, 1.62), Gf.Vec3d(-0.02, 0.30, 1.04), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
        cams["overview"] = ("/World/Cameras/BoxOverview", (960, 540))

    annot = {}
    for key, (path, res) in cams.items():
        product = rep.create.render_product(path, res)
        a = rep.AnnotatorRegistry.get_annotator("rgb")
        a.attach(product)
        annot[key] = a

    def frame(key: str):
        v = np.asarray(annot[key].get_data())
        return np.ascontiguousarray(v[:, :, :3], dtype=np.uint8) if v.ndim == 3 and v.shape[0] > 0 else None

    kin = AGKinematics()
    home_q = {s: np.array(home_cfg["joints_rad"][s], dtype=float) for s in ("Left", "Right")}
    app = omni.kit.app.get_app()

    # Pre-spawn ALL needed box prims ONCE before sim.reset() so PhysX views stay 100% valid
    # across unlimited persistent episodes (0 scene rebuilds, 0 view invalidations, <5 ms switch)!
    needed_box_ids = sorted({
        (j.get("box_id", args.box_id) if j.get("box_id", args.box_id) in catalog["boxes"] else bid)
        for j in jobs
        for bid in (
            [j.get("box_id", args.box_id)]
            if j.get("box_id", args.box_id) in catalog["boxes"]
            else list(catalog["boxes"].keys())
        )
    })
    # Hidden underground parking shelf far outside every camera frustum for inactive boxes
    make_box_prim("/World/BoxParkingFloor", (12.0, 4.0, 0.10), (0.0, -4.0, -4.05), (0.1, 0.1, 0.1))
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/BoxParkingFloor")).MakeInvisible()
    park_pos_map: dict[str, np.ndarray] = {}
    box_prim_paths: dict[str, str] = {}
    for b_idx, bid in enumerate(needed_box_ids):
        bmeta = catalog["boxes"][bid]
        bpath = f"/World/ExpressBoxes/{bid}"
        box_prim_paths[bid] = bpath
        bsize = np.array(bmeta["size_xyz_m"], dtype=float)
        pp = np.array([-3.0 + 0.5 * b_idx, -4.0, -4.0 + float(bsize[2]) / 2.0 + 0.01], dtype=float)
        park_pos_map[bid] = pp
        bx = UsdGeom.Xform.Define(stage, bpath)
        bx.GetPrim().GetReferences().AddReference(str(bmeta["usd_path"]))
        bx.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pp]))
        bx.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(bx.GetPrim())
        rb_api.CreateSolverPositionIterationCountAttr(32)
        rb_api.CreateSolverVelocityIterationCountAttr(16)
        rb_api.CreateLinearDampingAttr(0.25)
        rb_api.CreateAngularDampingAttr(0.35)
        rb_api.CreateMaxDepenetrationVelocityAttr(1.5)
        rb_api.CreateEnableCCDAttr(True)
        col_prim = stage.GetPrimAtPath(bpath + "/Collider")
        if col_prim:
            capi = PhysxSchema.PhysxCollisionAPI.Apply(col_prim)
            capi.CreateRestOffsetAttr(0.0)
            capi.CreateContactOffsetAttr(0.002)
        bpmat_prim = stage.GetPrimAtPath(bpath + "/PhysicsMaterial")
        if bpmat_prim:
            bpx = PhysxSchema.PhysxMaterialAPI.Apply(bpmat_prim)
            bpx.CreateFrictionCombineModeAttr("average")
            bpx.CreateRestitutionCombineModeAttr("min")

    if args.save_usd:
        stage.Export(str(first_out / "scene.usdc"))

    # ONE single sim.reset() for the entire persistent session!
    sim.reset()
    if layout_report.get("applied"):
        restore_replay_camera(stage, layout_report)

    joint_ids = [arm.find_joints(ARM_JOINTS + AG_JOINTS, preserve_order=True)[0] for arm in arms]
    physics = tensors.create_simulation_view("torch")
    treads = physics.create_rigid_body_view(conv["prim_path"] + "/Treads/Tread_*")
    t_idx = torch.arange(treads.count, device=sim.device, dtype=torch.int32)
    order = np.array([int(p.rsplit("_", 1)[1]) for p in treads.prim_paths])
    box_views = {bid: physics.create_rigid_body_view(bpath) for bid, bpath in box_prim_paths.items()}
    b_idx_t = torch.zeros(1, device=sim.device, dtype=torch.int32)
    zero_vel_t = torch.zeros((1, 6), device=sim.device, dtype=torch.float32)

    bases_w = {}
    for side, arm in zip(("Left", "Right"), arms):
        bid = arm.find_bodies("base_link")[0][0]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(arm.data.body_link_quat_w.torch[0, bid].cpu().numpy()).as_matrix()
        T[:3, 3] = arm.data.body_link_pos_w.torch[0, bid].cpu().numpy()
        bases_w[side] = T
    home_T = {s: bases_w[s] @ kin.forward(home_q[s], home_w) for s in ("Left", "Right")}

    # =========================================================================
    # Execute each episode in the job list cleanly inside this Isaac Sim session!
    # =========================================================================
    for job_idx, job in enumerate(jobs):
        if not app.is_running():
            break
        out = Path(job["out"]).resolve()
        out.mkdir(parents=True, exist_ok=True)
        ep_mode = job.get("mode", args.mode)
        ep_seed = int(job.get("seed", args.seed))
        ep_box_id = job.get("box_id", args.box_id)
        ep_qr_init = job.get("qr_init", args.qr_init)
        ep_yaw = job.get("yaw_deg", args.yaw_deg)
        ep_drop_x = float(job.get("drop_x", args.drop_x))
        ep_drop_y = job.get("drop_y", args.drop_y)
        ep_replay_path = Path(job["replay_actions"]) if job.get("replay_actions") else None

        rng = np.random.default_rng(ep_seed)
        box_meta, face_name, pos_init, R_init, yaw_deg = select_box_and_pose(
            catalog, ep_box_id, ep_qr_init, ep_yaw, ep_drop_x, ep_drop_y, belt_top, rng
        )
        active_bid = box_meta["box_id"]
        box_size = np.array(box_meta["size_xyz_m"], dtype=float)
        box_view = box_views[active_bid]

        # Park all inactive boxes underground and place active box cleanly at (pos_init, R_init)!
        for bid_k, bv in box_views.items():
            if bid_k == active_bid:
                q_xyzw = Rotation.from_matrix(R_init).as_quat()
                tf_init = np.array([[pos_init[0], pos_init[1], pos_init[2], q_xyzw[0], q_xyzw[1], q_xyzw[2], q_xyzw[3]]], dtype=np.float32)
            else:
                pp = park_pos_map[bid_k]
                tf_init = np.array([[pp[0], pp[1], pp[2], 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
            bv.set_transforms(torch.as_tensor(tf_init, device=sim.device), b_idx_t)
            bv.set_velocities(zero_vel_t, b_idx_t)

        # Reset arms strictly to home_pose and treads to distance=0
        for idx, arm in enumerate(arms):
            q = arm.data.joint_pos.torch.clone()
            q[0, joint_ids[idx]] = torch.as_tensor(home_vec[idx], device=sim.device)
            arm.write_joint_position_to_sim_index(position=q)
            arm.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
            arm.actuators.target_command.set_position_index(
                value=torch.as_tensor(home_vec[idx], device=sim.device).reshape(1, 10), joint_ids=joint_ids[idx]
            )
            arm.actuators.target_command.set_velocity_index(
                value=torch.zeros((1, 10), device=sim.device, dtype=torch.float32), joint_ids=joint_ids[idx]
            )
            arm.write_data_to_sim()
            arm.update(DT)

        pose0 = tread_poses(belt, 0.0)[order]
        treads.set_transforms(torch.as_tensor(pose0, device=sim.device), t_idx)
        treads.set_velocities(torch.zeros((treads.count, 6), device=sim.device, dtype=torch.float32), t_idx)
        sim.forward()
        manager = sim.physics_manager
        if getattr(manager, "_view", None) is not None:
            manager._view.update_articulations_kinematic()
        if hasattr(manager, "_sync_fabric_after_resume"):
            manager._sync_fabric_after_resume()

        def read_box():
            tf = box_view.get_transforms()[0].detach().cpu().numpy().astype(float)
            vel = box_view.get_velocities()[0].detach().cpu().numpy().astype(float)
            pos = tf[:3]
            quat_xyzw = tf[3:7]
            rot = Rotation.from_quat(quat_xyzw).as_matrix()
            return pos, rot, quat_xyzw, vel[:3]

        p0_check, R0_check, _, _ = read_box()
        if np.linalg.norm(p0_check - pos_init) > 0.015 or np.max(np.abs(R0_check - R_init)) > 0.05:
            raise RuntimeError(f"Tick-0 box pose mismatch for {out.name}! got={p0_check} vs {pos_init}")

        ik_seed = {s: home_q[s].copy() for s in ("Left", "Right")}
        ik_fail = {"Left": 0, "Right": 0}
        ik_fail_phase: dict[str, int] = {}

        def solve_endpoint_ik(side: str, T_w: np.ndarray, seed: np.ndarray, width_m: float):
            Binv = np.linalg.inv(bases_w[side])
            T_b = Binv @ T_w
            candidates = [seed]
            if side == "Right":
                candidates.extend([
                    np.array([1.35, -1.33, 1.30, 0.02, -0.25, 1.57]),
                    np.array([1.35, -1.33, 1.30, 0.02, -0.25, -1.57]),
                    np.array([1.35, -1.33, 1.30, 0.02, -0.25, 0.0]),
                    np.array([1.65, -1.50, 1.30, -1.40, -0.80, 0.0]),
                ])
            best_q, best_score = None, 1e9
            for s0 in candidates:
                res, _ = kin.inverse_with_restarts(T_b, s0, float(width_m), restart_count=6, max_evaluations=160)
                if not res.success:
                    continue
                q = res.joints
                M = np.eye(4); zs = []
                for j, a in zip(kin._joints, q):
                    M = M @ j.relative(a); zs.append((bases_w[side] @ M)[2, 3])
                if min(zs) < TABLE_Z + 0.06:
                    continue
                wrist_fold_pen = max(0.0, abs(float(q[1] + q[2] + q[3])) - 2.2) * 10.0
                score = wrist_fold_pen + float(np.linalg.norm(q - seed))
                if score < best_score:
                    best_score, best_q = score, q.copy()
            return best_q

        def solve_step_ik(side: str, mode: str, target: np.ndarray, width_m: float, cur_phase: str):
            ang = command_width_to_angle(float(np.clip(width_m, 0.0, 0.145)))
            if mode == "joint":
                q6 = np.asarray(target, dtype=float)
                ik_seed[side] = q6.copy()
                return np.array([*q6, ang, -ang, -ang, ang], dtype=np.float32)
            Binv = np.linalg.inv(bases_w[side])
            res = kin.inverse(Binv @ target, ik_seed[side], float(width_m), max_evaluations=140)
            if not res.success or res.max_joint_step > 0.45:
                res2, _ = kin.inverse_with_restarts(
                    Binv @ target, ik_seed[side], float(width_m), restart_count=6, max_evaluations=140, max_joint_step=0.60
                )
                if res2.success:
                    res = res2
            if not res.success:
                ik_fail[side] += 1
                key = f"{side}:{cur_phase}"
                ik_fail_phase[key] = ik_fail_phase.get(key, 0) + 1
                return None
            ik_seed[side] = res.joints.copy()
            return np.array([*res.joints, ang, -ang, -ang, ang], dtype=np.float32)

        def apply_arm_targets(qs, vs=None) -> None:
            for idx, arm in enumerate(arms):
                q_target = np.asarray(qs[idx], dtype=np.float32).copy()
                v_target = np.zeros(10, dtype=np.float32) if vs is None else np.asarray(vs[idx], dtype=np.float32).copy()
                q_meas = arm.data.joint_pos.torch[0, joint_ids[idx]].detach().cpu().numpy()
                dq_meas = arm.data.joint_vel.torch[0, joint_ids[idx]].detach().cpu().numpy()
                q_target[7] = -float(q_meas[6])
                q_target[9] = -float(q_meas[8])
                v_target[7] = -float(dq_meas[6])
                v_target[9] = -float(dq_meas[8])
                arm.actuators.target_command.set_position_index(
                    value=torch.as_tensor(q_target, device=sim.device).reshape(1, 10), joint_ids=joint_ids[idx]
                )
                arm.actuators.target_command.set_velocity_index(
                    value=torch.as_tensor(v_target, device=sim.device).reshape(1, 10), joint_ids=joint_ids[idx]
                )
                arm.write_data_to_sim()

        writers = {
            k: imageio.get_writer(
                str(out / f"{k}.mp4"),
                fps=30,
                codec="libx264",
                quality=8,
                macro_block_size=16,
                ffmpeg_log_level="error",
                output_params=["-movflags", "+faststart"],
            )
            for k in cams
        }

        jev_dir = out / "jev_frames"
        jev_dir.mkdir(parents=True, exist_ok=True)
        jev_frames: dict[str, dict] = {}

        def capture_jev_triple(tag: str, t_belt_s: float, qr_n: np.ndarray, cached_frames: dict[str, np.ndarray]) -> None:
            tilt = float(np.degrees(np.arccos(np.clip(float(qr_n[2]), -1.0, 1.0))))
            entry = {"t_s": round(t_belt_s, 4), "qr_tilt_deg": round(tilt, 2)}
            for ck in ("main", "wrist_left", "wrist_right"):
                f = cached_frames.get(ck)
                if f is not None:
                    p_img = jev_dir / f"{tag}_{ck}.png"
                    imageio.imwrite(p_img, f)
                    entry[ck] = str(p_img.resolve())
            jev_frames[tag] = entry

        n_settle = int(round(args.settle / DT))
        n_total = int(round((args.settle + args.seconds) / DT))
        expert: BimanualBoxFlipExpert | None = None
        if ep_mode == "demo" and ep_replay_path is None:
            overrides = parse_expert_overrides(args.expert)
            expert = BimanualBoxFlipExpert(
                belt_speed=speed,
                belt_top_z=belt_top,
                box_size_xyz=box_size,
                home_tcp_poses=home_T,
                home_width_m=home_w,
                params=overrides,
                home_joints=home_q,
                ik_solve_fn=solve_endpoint_ik,
                main_cam_pos=main_cam_pos,
                main_cam_look=main_cam_look,
            )

        replay = None
        if ep_replay_path is not None:
            with np.load(ep_replay_path, allow_pickle=False) as src:
                key = "actions" if "actions" in src.files else "action"
                replay = src[key].astype(np.float32)
                assert float(src["fps"]) == 30.0
            assert replay.ndim == 2 and replay.shape[1] == 14 and len(replay) > 0

        rec = {"frame_tick": [], "q": [], "cmd_tick": [], "q_cmd": [], "width_cmd": [], "subgoal_idx": []}
        subgoal_vocab: list[str] = []
        subgoal_map: dict[str, int] = {}

        def get_subgoal_id(prompt: str) -> int:
            if prompt not in subgoal_map:
                subgoal_map[prompt] = len(subgoal_vocab)
                subgoal_vocab.append(prompt)
            return subgoal_map[prompt]

        box_rec = {"t_belt_s": [], "pos_w": [], "quat_xyzw": [], "qr_normal_w": [], "lin_vel_w": []}
        trace = []
        q_prev = [h.copy() for h in home_vec]
        q_next = [h.copy() for h in home_vec]
        done_at: int | None = None
        distance = 0.0
        tick = 0
        max_joint_vel = 0.0
        entry_proj_info: dict | None = None
        last_main_rgb: np.ndarray | None = None
        t_wall0 = time.time()

        # Initial short render warmup only on first job of session
        for _ in range(12 if job_idx == 0 else 4):
            sim.render()

        while tick < n_total and app.is_running():
            v = 0.0 if tick < n_settle else speed
            pose = tread_poses(belt, distance)[order]
            nxt = tread_poses(belt, distance + v * DT)[order]
            vel = np.zeros((treads.count, 6), np.float32)
            vel[:, :3] = (nxt[:, :3] - pose[:, :3]) / DT
            ang1 = 2.0 * np.arctan2(pose[:, 4], pose[:, 6])
            ang2 = 2.0 * np.arctan2(nxt[:, 4], nxt[:, 6])
            vel[:, 4] = ((ang2 - ang1 + np.pi) % (2.0 * np.pi) - np.pi) / DT
            treads.set_transforms(torch.as_tensor(pose, device=sim.device), t_idx)
            treads.set_velocities(torch.as_tensor(vel, device=sim.device), t_idx)
            distance += v * DT

            if expert is None and replay is None:
                apply_arm_targets(home_vec)
            elif replay is not None:
                if tick % 3 == 0:
                    q_prev = [q.copy() for q in q_next]
                    widths = [home_w, home_w]
                    if tick >= n_settle:
                        ri = min((tick - n_settle) // 3, len(replay) - 1)
                        for i in range(2):
                            one = replay[ri, i * 7 : (i + 1) * 7]
                            w = float(np.clip(one[6], 0.0, 0.145))
                            widths[i] = w
                            ang = command_width_to_angle(w)
                            q_next[i] = np.array([*one[:6], ang, -ang, -ang, ang], dtype=np.float32)
                        if ri == len(replay) - 1 and done_at is None:
                            done_at = tick
                    rec["cmd_tick"].append(tick)
                    rec["q_cmd"].append(np.stack(q_next).astype(np.float32))
                    rec["width_cmd"].append(widths)
                alpha = (tick % 3 + 1) / 3.0
                apply_arm_targets(
                    [q_prev[i] + alpha * (q_next[i] - q_prev[i]) for i in range(2)],
                    [(q_next[i] - q_prev[i]) / (3.0 * DT) for i in range(2)],
                )
                if done_at is not None and tick - done_at >= int(round(0.3 / DT)):
                    n_total = tick + 1
            else:
                if tick % 3 == 0:
                    box_pos, box_rot, _, _ = read_box()
                    arm_q_now = {
                        side: arms[i].data.joint_pos.torch[0, joint_ids[i]].cpu().numpy()
                        for i, side in enumerate(("Left", "Right"))
                    }
                    q_prev = [q.copy() for q in q_next]
                    widths = [home_w, home_w]
                    if tick >= n_settle:
                        t_belt = (tick - n_settle) * DT
                        pix_ok = True
                        if expert.phase == "wait_box" and box_pos[0] >= expert.P["pick_trigger_x"]:
                            # Render fresh main RGB at exact trigger tick & verify real visible label pixels!
                            sim.render()
                            main_trig = frame("main")
                            entry_proj_info = project_qr_face_main_cam(
                                main_trig, box_pos, box_rot, box_size, cam_w2c, fx, fy, cx, cy,
                                label_scale=float(box_meta.get("label_scale", 0.66)),
                            )
                            pix_ok = bool(entry_proj_info["pixel_visible_ok"])
                        goals = expert.step(t_belt, box_pos, box_rot, arm_q_now=arm_q_now, pixel_visible_ok=pix_ok)
                        oks = {}
                        for i, side in enumerate(("Left", "Right")):
                            mode_s, target_s, w_s = goals[side]
                            widths[i] = float(w_s)
                            sol = solve_step_ik(side, mode_s, target_s, w_s, expert.phase)
                            oks[side] = sol is not None
                            if sol is not None:
                                q_next[i] = sol
                            else:
                                ang = command_width_to_angle(float(np.clip(w_s, 0.0, 0.145)))
                                q_next[i] = q_next[i].copy()
                                q_next[i][6:] = [ang, -ang, -ang, ang]
                        if tick % 9 == 0:
                            trace.append({
                                "t": round(t_belt, 3),
                                "ph": expert.phase,
                                "box_pos": np.round(box_pos, 4).tolist(),
                                "qr_n": np.round(box_rot[:, 2], 4).tolist(),
                                "L_w": round(widths[0], 4),
                                "R_w": round(widths[1], 4),
                                "ik_ok": oks,
                            })
                        if expert.phase == "done" and done_at is None:
                            done_at = tick
                    rec["cmd_tick"].append(tick)
                    rec["q_cmd"].append(np.stack(q_next).astype(np.float32))
                    rec["width_cmd"].append(widths)
                alpha = (tick % 3 + 1) / 3.0
                apply_arm_targets(
                    [q_prev[i] + alpha * (q_next[i] - q_prev[i]) for i in range(2)],
                    [(q_next[i] - q_prev[i]) / (3.0 * DT) for i in range(2)],
                )
                if done_at is not None:
                    # Keep exact 1.0s (30 frames) static home tail after done for flips; 0s extra for ALREADY_UP!
                    tail_s = 0.0 if (expert.plan is not None and expert.plan.stage1_class == "ALREADY_UP") else float(args.after)
                    if tick - done_at >= int(round(tail_s / DT)):
                        n_total = tick + 1

            sim.step(render=False)
            for arm in arms:
                arm.update(DT)
            tick += 1

            # 30 Hz synchronized RTX rendering (renders ONLY on capture ticks -> ~3x throughput boost!)
            is_capture_tick = (tick % 3 == 0) and not (args.hide_settle and tick <= n_settle)
            if tick == n_settle and args.hide_settle:
                for _ in range(3):
                    sim.render()
            elif is_capture_tick:
                sim.render()

            if is_capture_tick:
                cur_frames = {}
                for k, w in writers.items():
                    f = frame(k)
                    if f is not None:
                        w.append_data(f)
                        cur_frames[k] = f
                if "main" in cur_frames:
                    last_main_rgb = cur_frames["main"]

                bpos, brot, bquat, bvel = read_box()
                if not np.isfinite(bpos).all() or not np.isfinite(bquat).all():
                    raise RuntimeError(f"Non-finite box state at tick {tick}")
                t_belt_s = (tick - n_settle) * DT
                box_rec["t_belt_s"].append(round(t_belt_s, 4))
                box_rec["pos_w"].append(bpos.astype(np.float32))
                box_rec["quat_xyzw"].append(bquat.astype(np.float32))
                box_rec["qr_normal_w"].append(brot[:, 2].astype(np.float32))
                box_rec["lin_vel_w"].append(bvel.astype(np.float32))

                qs_now = np.stack([arms[i].data.joint_pos.torch[0, joint_ids[i]].cpu().numpy() for i in range(2)])
                dqs_now = np.stack([arms[i].data.joint_vel.torch[0, joint_ids[i]].cpu().numpy() for i in range(2)])
                max_joint_vel = max(max_joint_vel, float(np.max(np.abs(dqs_now[:, :6]))))
                if expert is not None or replay is not None:
                    rec["frame_tick"].append(tick)
                    rec["q"].append(qs_now.astype(np.float32))
                    prompt_now = expert.current_subgoal_prompt() if expert is not None else "replay"
                    rec["subgoal_idx"].append(get_subgoal_id(prompt_now))

                # Capture Visual Jev raw PNG triples at exact causal moments!
                if expert is not None and expert.plan is not None:
                    if "entry" not in jev_frames and expert.t_trigger_s is not None:
                        capture_jev_triple("entry", t_belt_s, brot[:, 2], cur_frames)
                    if (
                        expert.plan.stage1_class == "OCCLUDED"
                        and "reveal" not in jev_frames
                        and expert.t_reveal_s is not None
                    ):
                        capture_jev_triple("reveal", t_belt_s, brot[:, 2], cur_frames)
                    if (
                        expert.plan.stage1_class != "ALREADY_UP"
                        and "mid_neg" not in jev_frames
                        and expert.phase == "right_flip_place"
                        and (t_belt_s - expert.phase_t0) >= 0.30
                    ):
                        capture_jev_triple("mid_neg", t_belt_s, brot[:, 2], cur_frames)
                    if "verify_pos" not in jev_frames:
                        if expert.plan.stage1_class == "ALREADY_UP" and t_belt_s >= 1.80:
                            capture_jev_triple("verify_pos", t_belt_s, brot[:, 2], cur_frames)
                        elif (
                            expert.plan.stage1_class != "ALREADY_UP"
                            and expert.t_place_done_s is not None
                            and t_belt_s >= expert.t_place_done_s + 0.30
                        ):
                            capture_jev_triple("verify_pos", t_belt_s, brot[:, 2], cur_frames)

        for w in writers.values():
            w.close()

        fin_pos, fin_rot, fin_quat, fin_vel = read_box()
        fin_qr_n = fin_rot[:, 2]
        fin_qr_angle_deg = float(np.degrees(np.arccos(np.clip(fin_qr_n[2], -1.0, 1.0))))
        belt_y = float(conv["position_world_m"][1])
        belt_half_w = float(conv["belt_width_m"]) / 2.0
        expected_z = belt_top + float(box_size[2]) / 2.0
        on_belt_y = abs(float(fin_pos[1]) - belt_y) <= belt_half_w - 0.01
        on_belt_x = abs(float(fin_pos[0])) <= float(conv["length_m"]) / 2.0 - 0.15
        on_belt_z = abs(float(fin_pos[2]) - expected_z) <= 0.018
        final_on_belt = bool(on_belt_x and on_belt_y and on_belt_z)
        rel_vel = float(np.linalg.norm(fin_vel - np.array([speed, 0.0, 0.0])))
        stably_riding = bool(rel_vel < 0.08)

        # Final QR visibility / decode verification on verify_pos or final main frame
        fin_proj = project_qr_face_main_cam(
            last_main_rgb, fin_pos, fin_rot, box_size, cam_w2c, fx, fy, cx, cy,
            label_scale=float(box_meta.get("label_scale", 0.66)),
        )
        qr_decoded_final = verify_final_qr_in_image(last_main_rgb, fin_proj)

        flip_start_s = None
        flip_done_s = None
        if expert is not None:
            for ev in expert.log:
                if ev.get("phase") in ("left_pick_swoop", "already_up_pass", "left_approach") and flip_start_s is None:
                    flip_start_s = float(ev["t_s"])
                if ev.get("phase") == "done" and flip_done_s is None:
                    flip_done_s = float(ev["t_s"])
        flip_duration_s = (
            round(flip_done_s - flip_start_s, 3)
            if (flip_start_s is not None and flip_done_s is not None)
            else None
        )

        success = bool(
            (expert is None or expert.phase == "done")
            and fin_qr_angle_deg < 3.0
            and final_on_belt
            and stably_riding
            and sum(ik_fail.values()) == 0
        )

        np.savez_compressed(
            out / "box_track.npz",
            t_belt_s=np.asarray(box_rec["t_belt_s"], dtype=np.float32),
            pos_w=np.asarray(box_rec["pos_w"], dtype=np.float32),
            quat_xyzw=np.asarray(box_rec["quat_xyzw"], dtype=np.float32),
            qr_normal_w=np.asarray(box_rec["qr_normal_w"], dtype=np.float32),
            lin_vel_w=np.asarray(box_rec["lin_vel_w"], dtype=np.float32),
            box_size_xyz_m=box_size.astype(np.float32),
        )
        if expert is not None or replay is not None:
            np.savez_compressed(
                out / "joints.npz",
                frame_tick=np.asarray(rec["frame_tick"], dtype=np.int64),
                q=np.asarray(rec["q"], dtype=np.float32),
                cmd_tick=np.asarray(rec["cmd_tick"], dtype=np.int64),
                q_cmd=np.asarray(rec["q_cmd"], dtype=np.float32),
                width_cmd=np.asarray(rec["width_cmd"], dtype=np.float32),
                subgoal_idx=np.asarray(rec["subgoal_idx"], dtype=np.int32),
                subgoal_vocab=np.array(subgoal_vocab),
                dt_s=DT,
                settle_steps=n_settle,
                arms=np.array(["Left", "Right"]),
                joint_names=np.array(ARM_JOINTS + AG_JOINTS),
            )
        if expert is not None:
            write_json(out / "trace.json", trace)

        wall_s = time.time() - t_wall0
        pl = expert.plan if expert is not None else None
        report = {
            "task": "ur3_conveyor_box_flip",
            "schema_version": 2,
            "mode": ep_mode if replay is None else "replay",
            "success": success,
            "box_id": box_meta["box_id"],
            "box_display_name": box_meta["display_name"],
            "box_split": box_meta["split"],
            "box_size_xyz_m": box_meta["size_xyz_m"],
            "box_mass_kg": box_meta["mass_kg"],
            "seed": ep_seed,
            "qr_init_requested": ep_qr_init,
            "qr_init_face": face_name,
            "initial_yaw_deg": round(yaw_deg, 2),
            "initial_pos_w": np.round(pos_init, 4).tolist(),
            "initial_qr_normal_w": np.round(R_init[:, 2], 4).tolist(),
            "entry_main_cam_proj": entry_proj_info,
            "stage1_class": pl.stage1_class if pl else None,
            "stage1_decision": pl.stage1_decision if pl else None,
            "stage2_decision": pl.stage2_decision if pl else None,
            "flip_type": pl.flip_type if pl else None,
            "handoff_mode": pl.handoff_mode if pl else None,
            "t_trigger_s": expert.t_trigger_s if expert else None,
            "t_reveal_s": expert.t_reveal_s if expert else None,
            "t_place_done_s": expert.t_place_done_s if expert else None,
            "flip_start_s": flip_start_s,
            "flip_done_s": flip_done_s,
            "flip_duration_s": flip_duration_s,
            "final_phase": expert.phase if expert is not None else ep_mode,
            "final_pos_w": np.round(fin_pos, 4).tolist(),
            "final_quat_xyzw": np.round(fin_quat, 5).tolist(),
            "final_qr_normal_w": np.round(fin_qr_n, 4).tolist(),
            "final_qr_up_angle_deg": round(fin_qr_angle_deg, 2),
            "final_on_belt": final_on_belt,
            "final_on_belt_detail": {
                "x_ok": on_belt_x,
                "y_ok": on_belt_y,
                "z_ok": on_belt_z,
                "expected_z_m": round(expected_z, 4),
                "actual_z_m": round(float(fin_pos[2]), 4),
                "rel_vel_m_s": round(rel_vel, 4),
                "stably_riding": stably_riding,
            },
            "final_main_cam_proj": fin_proj,
            "qr_decoded_final": qr_decoded_final,
            "recorded_frames": len(box_rec["t_belt_s"]),
            "ik_failures": ik_fail,
            "ik_failures_by_phase": ik_fail_phase,
            "max_arm_joint_vel_rad_s": round(max_joint_vel, 3),
            "belt_speed_m_s": speed,
            "belt_top_world_z_m": belt_top,
            "gravity_m_s2": float(args.gravity),
            "after_s": float(args.after),
            "wall_s": round(wall_s, 1),
            "steps_per_s": round(tick / max(wall_s, 1e-6), 1),
            "jev_frames": jev_frames,
            "expert_log": expert.log if expert is not None else [],
            "plan_meta": pl.meta if pl else None,
            "runtime_provenance": {
                "environment_source_sha256": ENV_SOURCE_SHA256,
                "python": sys.version.split()[0],
                "torch": str(torch.__version__),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
        }
        write_json(out / "report.json", report)
        print(
            f"[{job_idx + 1}/{len(jobs)}] BOX_FLIP_RESULT "
            + json.dumps({
                "ep": out.name, "ok": success, "box": box_meta["box_id"], "s1": report["stage1_decision"],
                "s2": report["stage2_decision"], "dur": flip_duration_s, "ang": round(fin_qr_angle_deg, 2),
                "ik": sum(ik_fail.values()), "frames": len(box_rec["t_belt_s"]), "wall_s": round(wall_s, 1),
                "qr_dec": bool(qr_decoded_final),
            }, ensure_ascii=False),
            flush=True,
        )


if __name__ == "__main__":
    args = parse_args()
    try:
        with launch_simulation(cfg=PhysicsCfg(), launcher_args=args) as physics_cfg:
            main(args, physics_cfg)
    except Exception as exc:
        err_dir = args.out if args.out is not None else (args.batch_manifest.parent if args.batch_manifest else Path("."))
        err_dir.mkdir(parents=True, exist_ok=True)
        write_json(err_dir / "error.json", {"error": repr(exc), "traceback": traceback.format_exc()})
        raise
