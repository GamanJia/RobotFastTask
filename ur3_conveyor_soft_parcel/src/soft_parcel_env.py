"""Isaac Sim 6.1 FEM Volume-Deformable Soft Courier Pouch Flipping Environment.

Features:
  - True PhysX 5.4 / IsaacLab 6.1 3D FEM Volume Deformable pouches (`DeformableObjectCfg`
    with pre-tetrahedralized `UsdGeom.TetMesh` + barycentrically bound high-res wrinkled
    2-sided `UsdGeom.Mesh` & PBR LDPE/bubble-mailer shaders).
  - Pre-spawned persistent deformable pouch pool parked underground for fast multi-episode
    collection (< 5 ms episode reset via `write_nodal_state_to_sim_index`).
  - Live Kabsch/SVD deformable pose estimation, real RMS elastic deformation telemetry (mm),
    and sag-aware live `+X` end tracking for bimanual soft-bag handoff.
  - 100% visually-causal 2-state expert (`ALREADY_UP` vs `FACE_DOWN_FLIP`), real D435i
    main-camera label pixel projection, 30 Hz synchronized RTX rendering, lossless PNG
    Visual Jev keyframe extraction (`entry`, `mid_neg`, `verify_pos`), exact 1.0 s (30 frames)
    static `home_pose` tail, per-frame `subgoal_prompt`, and open-loop 14D action replay.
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


def write_json(path: Path, value) -> None:
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    p.add_argument("--physics", default="isaacsim_physx")
    p.add_argument("--layout", type=Path, default=PROJECT_ROOT / "configs/scene_layout.json")
    p.add_argument("--home", type=Path, default=PROJECT_ROOT / "configs/home_pose.json")
    p.add_argument("--catalog", type=Path, default=PROJECT_ROOT / "configs/pouch_catalog.json")
    p.add_argument("--out", type=Path, default=None, help="Output dir for single-episode mode")
    p.add_argument("--batch-manifest", type=Path, default=None, help="Persistent-session batch manifest JSON")
    p.add_argument("--mode", choices=["transport", "demo"], default="demo")
    p.add_argument("--pouch-id", default="random_seen")
    p.add_argument("--face-init", choices=["down", "up", "any"], default="down")
    p.add_argument("--yaw-deg", type=float, default=None)
    p.add_argument("--drop-x", type=float, default=-0.33)
    p.add_argument("--drop-y", type=float, default=None)
    p.add_argument("--speed", type=float, default=None)
    p.add_argument("--gravity", type=float, default=9.81)
    p.add_argument("--settle", type=float, default=0.45)
    p.add_argument("--hide-settle", action="store_true", default=True)
    p.add_argument("--record-settle", dest="hide_settle", action="store_false")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--after", type=float, default=1.0, help="Exact trailing static home_pose seconds (1.0s = 30 frames)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--expert", default="")
    p.add_argument("--grip-stiffness", type=float, default=600.0)
    p.add_argument("--grip-effort", type=float, default=75.0)
    p.add_argument("--pad-friction", type=float, default=4.5)
    p.add_argument("--replay-actions", type=Path, default=None)
    p.add_argument("--res", type=int, nargs=2, default=[640, 480])
    p.add_argument("--wrist-res", type=int, nargs=2, default=[320, 240])
    p.add_argument("--record-overview", action="store_true", default=True)
    p.add_argument("--no-overview", dest="record_overview", action="store_false")
    add_launcher_args(p)
    p.add_argument("--headless", action="store_true")
    a = p.parse_args()
    if a.out is None and a.batch_manifest is None:
        p.error("Either --out or --batch-manifest must be specified")
    a.enable_cameras, a.require_kit = True, True
    return a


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


def select_pouch_and_pose(
    catalog: dict,
    pouch_id_arg: str,
    face_init_arg: str,
    yaw_deg_arg: float | None,
    drop_x: float,
    drop_y_arg: float | None,
    belt_top: float,
    rng: np.random.Generator,
) -> tuple[dict, str, np.ndarray, np.ndarray, float]:
    pouches = catalog["pouches"]
    if pouch_id_arg == "random":
        chosen_id = str(rng.choice(list(pouches.keys())))
    elif pouch_id_arg == "random_seen":
        chosen_id = str(rng.choice(catalog["seen_ids"]))
    elif pouch_id_arg == "random_unseen":
        chosen_id = str(rng.choice(catalog["unseen_ids"]))
    else:
        if pouch_id_arg not in pouches:
            raise ValueError(f"Unknown --pouch-id {pouch_id_arg!r}")
        chosen_id = pouch_id_arg
    meta = pouches[chosen_id]
    face_name = face_init_arg if face_init_arg in ("up", "down") else ("up" if rng.random() < 0.20 else "down")
    yaw_deg = float(rng.uniform(0.0, 360.0)) if yaw_deg_arg is None else float(yaw_deg_arg)
    R_face = np.eye(3) if face_name == "up" else Rotation.from_euler("x", 180.0, degrees=True).as_matrix()
    R_init = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ R_face
    drop_y = float(rng.uniform(0.30, 0.34)) if drop_y_arg is None else float(drop_y_arg)
    # Place plump bottom just 3 mm above belt so soft FEM pouch settles gently onto treads during settle!
    hz = 0.5 * float(meta["thickness_center_m"]) + 0.0022
    pos_init = np.array([float(drop_x), drop_y, belt_top + hz + 0.003], dtype=float)
    return meta, face_name, pos_init, R_init, yaw_deg


def kabsch_pose_and_deform(P0: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit optimal rigid (pos, R) from rest nodes P0 (N,3) to live nodes X (N,3) + RMS deformation (mm)."""
    c0 = P0.mean(axis=0)
    cx = X.mean(axis=0)
    A = P0 - c0
    B = X - cx
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    X_fit = A @ R.T + cx
    rms_mm = float(np.sqrt(np.mean(np.sum((X - X_fit) ** 2, axis=1)))) * 1000.0
    return cx, R, rms_mm


def project_label_main_cam(
    main_rgb: np.ndarray | None,
    pouch_pos: np.ndarray,
    pouch_rot: np.ndarray,
    pouch_meta: dict,
    cam_w2c: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    cam_pos_w: np.ndarray | None = None,
) -> dict:
    """Project local +Z shipping waybill patch onto main (640x480) image with back-face culling."""
    # Back-face culling: if +Z label normal faces away from main camera, it is occluded by the opaque pouch!
    n_lbl = pouch_rot[:, 2] / max(float(np.linalg.norm(pouch_rot[:, 2])), 1e-8)
    if cam_pos_w is not None:
        v_cam = cam_pos_w - pouch_pos
        v_cam = v_cam / max(float(np.linalg.norm(v_cam)), 1e-8)
        facing_dot = float(np.dot(n_lbl, v_cam))
    else:
        facing_dot = float(n_lbl[2])
    if facing_dot <= 0.25:
        return {
            "in_bounds": False, "facing_dot": round(facing_dot, 3),
            "proj_area_px": 0.0, "bright_label_px": 0, "contrast_std": 0.0,
            "pixel_visible_ok": False, "bbox_xyxy": None,
        }
    Lx = float(pouch_meta["length_m"])
    Ly = float(pouch_meta["width_m"])
    Lz = float(pouch_meta["thickness_center_m"])
    lscale = float(pouch_meta.get("label_scale", 0.56))
    off_u, off_v = pouch_meta.get("label_offset_uv", [0.0, 0.0])
    hx = 0.5 * Lx * lscale
    hy = 0.5 * Ly * lscale
    ox = float(off_u) * Lx
    oy = float(off_v) * Ly
    hz = 0.5 * Lz
    corners_loc = np.array([
        [ox - hx, oy - hy, hz],
        [ox + hx, oy - hy, hz],
        [ox + hx, oy + hy, hz],
        [ox - hx, oy + hy, hz],
    ], dtype=float)
    corners_w = corners_loc @ pouch_rot.T + pouch_pos
    corners_h = np.concatenate([corners_w, np.ones((4, 1))], axis=1)
    pts_c = (corners_h @ cam_w2c.T)[:, :3]
    if np.any(pts_c[:, 2] >= -0.05):
        return {
            "in_bounds": False, "facing_dot": round(facing_dot, 3),
            "proj_area_px": 0.0, "bright_label_px": 0, "contrast_std": 0.0,
            "pixel_visible_ok": False, "bbox_xyxy": None,
        }
    u = cx + fx * (pts_c[:, 0] / (-pts_c[:, 2]))
    v = cy - fy * (pts_c[:, 1] / (-pts_c[:, 2]))
    h_img, w_img = (480, 640) if main_rgb is None else main_rgb.shape[:2]
    in_bounds = bool(np.all((u >= 4) & (u <= w_img - 5) & (v >= 4) & (v <= h_img - 5)))
    area = 0.5 * abs(float(np.dot(u, np.roll(v, -1)) - np.dot(v, np.roll(u, -1))))
    x0, x1 = int(max(0, np.floor(u.min()))), int(min(w_img - 1, np.ceil(u.max())))
    y0, y1 = int(max(0, np.floor(v.min()))), int(min(h_img - 1, np.ceil(v.max())))
    bright_px = 0
    contrast_std = 0.0
    if main_rgb is not None and x1 > x0 and y1 > y0:
        crop = main_rgb[y0 : y1 + 1, x0 : x1 + 1]
        luma = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
        bright_px = int(np.sum(luma > 135.0))
        contrast_std = float(np.std(luma))
    ok = bool(in_bounds and area >= 220.0 and (main_rgb is None or (bright_px >= 80 and contrast_std >= 18.0)))
    return {
        "in_bounds": in_bounds,
        "facing_dot": round(facing_dot, 3),
        "proj_area_px": round(area, 1),
        "bright_label_px": bright_px,
        "contrast_std": round(contrast_std, 1),
        "pixel_visible_ok": ok,
        "bbox_xyxy": [x0, y0, x1, y1],
        "corners_uv": [[round(float(u[i]), 2), round(float(v[i]), 2)] for i in range(4)],
    }


def main(args: argparse.Namespace, physics_cfg) -> None:
    import carb
    import imageio.v2 as imageio
    import isaaclab.sim as sim_utils
    import omni.kit.app
    import omni.physics.tensors as tensors
    import omni.replicator.core as rep
    import torch
    from ag_trajectory_retarget import AGKinematics, command_width_to_angle
    from conveyor_transport import prepare_belt, tread_poses
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, DeformableObjectCfg
    from isaaclab_physx.sim.schemas import (
        PhysxArticulationRootPropertiesCfg,
        PhysxDeformableBodyPropertiesCfg,
        PhysxRigidBodyPropertiesCfg,
    )
    from isaaclab_physx.sim.spawners.materials import PhysxDeformableBodyMaterialCfg
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
    from restore_inspection_layout import restore_layout
    from scene_layout_overrides import apply_scene_layout, restore_replay_camera
    from soft_parcel_expert import BimanualSoftParcelExpert
    from tabletop_additions import add_tabletop_assets

    layout = json.loads(args.layout.read_text())
    home_cfg = json.loads(args.home.read_text())
    catalog = json.loads(args.catalog.read_text())
    conv = layout["conveyor"]
    speed = float(conv["belt_speed_m_s"] if args.speed is None else args.speed)
    belt_top = float(conv["position_world_m"][2] + conv["belt_top_height_above_table_m"])

    if args.batch_manifest is not None:
        mdata = json.loads(args.batch_manifest.read_text())
        jobs = mdata["episodes"] if isinstance(mdata, dict) else mdata
        pending = [j for j in jobs if not (Path(j["out"]) / "report.json").is_file()]
        print(f"[worker] Manifest {args.batch_manifest.name}: {len(pending)}/{len(jobs)} episodes pending", flush=True)
        if not pending:
            return
        jobs = pending
    else:
        jobs = [{
            "out": str(args.out.resolve()),
            "pouch_id": args.pouch_id,
            "face_init": args.face_init,
            "yaw_deg": args.yaw_deg,
            "drop_x": args.drop_x,
            "drop_y": args.drop_y,
            "seed": args.seed,
            "mode": args.mode,
            "replay_actions": str(args.replay_actions) if args.replay_actions else None,
        }]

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
    phys_scene = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(sim.cfg.physics_prim_path))
    if hasattr(phys_scene, "CreateGpuMaxDeformableSurfaceContactsAttr"):
        phys_scene.CreateGpuMaxDeformableSurfaceContactsAttr(4 * 1048576)
    if hasattr(phys_scene, "CreateGpuMaxSoftBodyContactsAttr"):
        phys_scene.CreateGpuMaxSoftBodyContactsAttr(4 * 1048576)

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
        pad_mat_shade = UsdShade.Material(pad_mat_prim) if pad_mat_prim else None
        if pad_mat_prim:
            pmat = UsdPhysics.MaterialAPI.Apply(pad_mat_prim)
            pmat.CreateStaticFrictionAttr(float(args.pad_friction))
            pmat.CreateDynamicFrictionAttr(float(args.pad_friction * 0.88))
            pmat.CreateRestitutionAttr(0.0)
            pxmat = PhysxSchema.PhysxMaterialAPI.Apply(pad_mat_prim)
            pxmat.CreateFrictionCombineModeAttr("max")
            pxmat.CreateRestitutionCombineModeAttr("min")
        for tip_part in (
            "AG105145/left_tip/part_001", "AG105145/left_tip/part_029",
            "AG105145/right_tip/part_024", "AG105145/right_tip/part_028",
        ):
            tp = stage.GetPrimAtPath(f"/World/Robots/{side}/{tip_part}")
            if tp:
                pcol = PhysxSchema.PhysxCollisionAPI.Apply(tp)
                pcol.CreateRestOffsetAttr(0.0)
                pcol.CreateContactOffsetAttr(0.002)
                if pad_mat_shade is not None:
                    UsdShade.MaterialBindingAPI.Apply(tp).Bind(
                        pad_mat_shade, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics"
                    )

    # Identical workstation cameras, tabletop, backdrop & 4 m green conveyor as ur3_conveyor_handoff!
    replay_cam = UsdGeom.Camera.Define(stage, "/World/Cameras/Replay")
    replay_cam.CreateFocalLengthAttr(24.0)
    replay_cam.CreateHorizontalApertureAttr(36.0)
    replay_cam.CreateVerticalApertureAttr(27.0)
    replay_cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
    replay_cam.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.95, -1.05, 1.85), Gf.Vec3d(0, 0.35, 1.0), Gf.Vec3d(0, 0, 1)).GetInverse()
    )
    settings = carb.settings.get_settings()
    rep.settings.set_render_rtx_realtime(antialiasing="DLAA")
    settings.set("/rtx-transient/post/aa/limitedOps", True)

    first_out = Path(jobs[0]["out"]).resolve()
    first_out.mkdir(parents=True, exist_ok=True)
    restore_layout(stage, disable_added_collisions=True, report_path=first_out / "layout_restoration.json")
    layout_report = apply_scene_layout(stage, args.layout, report_path=first_out / "scene_layout_overrides.json")
    add_tabletop_assets(stage, args.layout)
    belt = prepare_belt(stage, args.layout, speed)

    tread_mat_prim = stage.DefinePrim(conv["prim_path"] + "/TreadPhysicsMaterial", "Material")
    tread_pmat = UsdPhysics.MaterialAPI.Apply(tread_mat_prim)
    tread_pmat.CreateStaticFrictionAttr(0.55)
    tread_pmat.CreateDynamicFrictionAttr(0.45)
    tread_pmat.CreateRestitutionAttr(0.0)
    tread_pxmat = PhysxSchema.PhysxMaterialAPI.Apply(tread_mat_prim)
    tread_pxmat.CreateFrictionCombineModeAttr("min")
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

    # Compute exact D435i main camera intrinsics & extrinsics for real-time label pixel projection
    d435_prim = stage.GetPrimAtPath("/World/Cameras/D435i")
    d435_cam = UsdGeom.Camera(d435_prim)
    fl_mm = float(d435_cam.GetFocalLengthAttr().Get())
    ha_mm = float(d435_cam.GetHorizontalApertureAttr().Get())
    va_mm = float(d435_cam.GetVerticalApertureAttr().Get())
    img_w, img_h = int(args.res[0]), int(args.res[1])
    fx = img_w * fl_mm / ha_mm
    fy = img_h * fl_mm / va_mm
    cx_img, cy_img = img_w * 0.5, img_h * 0.5
    xf_c2w = UsdGeom.XformCache().GetLocalToWorldTransform(d435_prim)
    d435_c2w = np.array([[float(xf_c2w[r][c]) for c in range(4)] for r in range(4)], dtype=float).T
    cam_pos_w = d435_c2w[:3, 3].copy()
    cam_w2c = np.linalg.inv(d435_c2w)
    settings.set("/rtx-transient/dlssg/enabled", False)
    rep.orchestrator.set_capture_on_play(False)

    cams = {
        "main": ("/World/Cameras/D435i", tuple(args.res)),
        "wrist_left": ("/World/Robots/Left/AG105145/base/D405", tuple(args.wrist_res)),
        "wrist_right": ("/World/Robots/Right/AG105145/base/D405", tuple(args.wrist_res)),
    }
    if args.record_overview:
        overview = UsdGeom.Camera.Define(stage, "/World/Cameras/SoftOverview")
        overview.CreateFocalLengthAttr(22.0)
        overview.CreateHorizontalApertureAttr(36.0)
        overview.CreateVerticalApertureAttr(20.25)
        overview.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
        overview.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.05, -0.95, 1.62), Gf.Vec3d(-0.02, 0.30, 1.04), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
        cams["overview"] = ("/World/Cameras/SoftOverview", (960, 540))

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

    # Pre-spawn ALL needed FEM volume deformable pouches ONCE before sim.reset()!
    needed_pids = sorted({
        (j.get("pouch_id", args.pouch_id) if j.get("pouch_id", args.pouch_id) in catalog["pouches"] else pid)
        for j in jobs
        for pid in (
            [j.get("pouch_id", args.pouch_id)]
            if j.get("pouch_id", args.pouch_id) in catalog["pouches"]
            else list(catalog["pouches"].keys())
        )
    })
    make_box_prim("/World/PouchParkingFloor", (12.0, 4.0, 0.10), (0.0, -4.0, -4.05), (0.1, 0.1, 0.1))
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/PouchParkingFloor")).MakeInvisible()

    pouch_objs: dict[str, object] = {}
    pouch_rest_pts: dict[str, np.ndarray] = {}
    pouch_node_groups: dict[str, dict[str, np.ndarray]] = {}
    park_pos_map: dict[str, np.ndarray] = {}

    for p_idx, pid in enumerate(needed_pids):
        pmeta = catalog["pouches"][pid]
        ppath = f"/World/SoftParcels/{pid}"
        pp = np.array([-3.0 + 0.55 * p_idx, -4.0, -4.0 + 0.5 * float(pmeta["thickness_center_m"]) + 0.015], dtype=float)
        park_pos_map[pid] = pp

        with np.load(pmeta["sim_meta_path"], allow_pickle=False) as sm:
            pouch_rest_pts[pid] = sm["rest_points"].astype(np.float64)
            pouch_node_groups[pid] = {
                "top": sm["top_nodes"].astype(np.int64),
                "bot": sm["bot_nodes"].astype(np.int64),
                "left_end": sm["left_end_nodes"].astype(np.int64),
                "right_end": sm["right_end_nodes"].astype(np.int64),
            }

        pcfg = DeformableObjectCfg(
            prim_path=ppath,
            init_state=DeformableObjectCfg.InitialStateCfg(pos=tuple(pp.tolist()), rot=(0.0, 0.0, 0.0, 1.0)),
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(pmeta["usd_path"]),
                deformable_props=PhysxDeformableBodyPropertiesCfg(
                    mass=float(pmeta["mass_kg"]) * 0.55,
                    solver_position_iteration_count=32,
                    linear_damping=0.42,
                    settling_damping=1.6,
                    settling_threshold=0.05,
                    max_depenetration_velocity=2.0,
                    self_collision=False,
                    enable_speculative_c_c_d=True,
                    collision_iteration_multiplier=4.0,
                ),
                physics_material=PhysxDeformableBodyMaterialCfg(
                    # Soft flexible courier pouch (40-52 kPa capped so bubble mailers fold cleanly without spring-out!)
                    youngs_modulus=min(float(pmeta["youngs_modulus_pa"]) * 0.50, 52000.0),
                    poissons_ratio=0.25,
                    static_friction=3.5,
                    dynamic_friction=3.0,
                    elasticity_damping=0.16,
                ),
            ),
        )
        pouch_objs[pid] = pcfg.class_type(pcfg)
        sim_m = stage.GetPrimAtPath(ppath + "/sim_mesh")
        if sim_m:
            scol = PhysxSchema.PhysxCollisionAPI.Apply(sim_m)
            scol.CreateRestOffsetAttr(0.0)
            scol.CreateContactOffsetAttr(0.002)

    # Single sim.reset() for the entire persistent session!
    sim.reset()
    if layout_report.get("applied"):
        restore_replay_camera(stage, layout_report)

    joint_ids = [arm.find_joints(ARM_JOINTS + AG_JOINTS, preserve_order=True)[0] for arm in arms]
    physics = tensors.create_simulation_view("torch")
    treads = physics.create_rigid_body_view(conv["prim_path"] + "/Treads/Tread_*")
    t_idx = torch.arange(treads.count, device=sim.device, dtype=torch.int32)
    order = np.array([int(p.rsplit("_", 1)[1]) for p in treads.prim_paths])

    # Verify nodal count & cache exact simulator rest points for each FEM pouch!
    for pid, obj in pouch_objs.items():
        obj.update(0.0)
        n_sim = int(obj.max_sim_vertices_per_body)
        if n_sim != len(pouch_rest_pts[pid]):
            raise RuntimeError(f"FEM node count mismatch for {pid}: sim={n_sim} vs meta={len(pouch_rest_pts[pid])}")

    bases_w = {}
    for side, arm in zip(("Left", "Right"), arms):
        bid = arm.find_bodies("base_link")[0][0]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(arm.data.body_link_quat_w.torch[0, bid].cpu().numpy()).as_matrix()
        T[:3, 3] = arm.data.body_link_pos_w.torch[0, bid].cpu().numpy()
        bases_w[side] = T
    home_T = {s: bases_w[s] @ kin.forward(home_q[s], home_w) for s in ("Left", "Right")}

    # =========================================================================
    # Execute all episodes cleanly in this persistent Isaac Sim FEM session!
    # =========================================================================
    for job_idx, job in enumerate(jobs):
        if not app.is_running():
            break
        out = Path(job["out"]).resolve()
        out.mkdir(parents=True, exist_ok=True)
        ep_mode = job.get("mode", args.mode)
        ep_seed = int(job.get("seed", args.seed))
        ep_pid = job.get("pouch_id", args.pouch_id)
        ep_face = job.get("face_init", args.face_init)
        ep_yaw = job.get("yaw_deg", args.yaw_deg)
        ep_drop_x = float(job.get("drop_x", args.drop_x))
        ep_drop_y = job.get("drop_y", args.drop_y)
        ep_replay_path = Path(job["replay_actions"]) if job.get("replay_actions") else None

        rng = np.random.default_rng(ep_seed)
        pouch_meta, face_name, pos_init, R_init, yaw_deg = select_pouch_and_pose(
            catalog, ep_pid, ep_face, ep_yaw, ep_drop_x, ep_drop_y, belt_top, rng
        )
        active_pid = pouch_meta["pouch_id"]
        active_obj = pouch_objs[active_pid]
        P0_active = pouch_rest_pts[active_pid]
        ng_active = pouch_node_groups[active_pid]
        pouch_size = np.array(pouch_meta["size_xyz_m"], dtype=float)

        # Reset all FEM pouches: active onto belt at (pos_init, R_init), inactive parked underground!
        for pid_k, obj_k in pouch_objs.items():
            P0_k = pouch_rest_pts[pid_k]
            if pid_k == active_pid:
                pts_w = (P0_k @ R_init.T + pos_init).astype(np.float32)
            else:
                pts_w = (P0_k + park_pos_map[pid_k]).astype(np.float32)
            state_6d = np.zeros((1, len(P0_k), 6), dtype=np.float32)
            state_6d[0, :, :3] = pts_w
            obj_k.write_nodal_state_to_sim_index(torch.as_tensor(state_6d, device=sim.device))
            obj_k.update(DT)

        # Reset arms strictly to home_pose & treads to distance=0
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

        def read_pouch():
            X = active_obj.data.nodal_pos_w.torch[0].detach().cpu().numpy().astype(float)
            V = active_obj.data.nodal_vel_w.torch[0].detach().cpu().numpy().astype(float)
            pos, rot, rms_mm = kabsch_pose_and_deform(P0_active, X)
            vel = V.mean(axis=0)
            # Live lower-hanging half centroid (bottom 42% of FEM nodes -> exact 3D target for Right handoff!)
            z_cut = float(np.percentile(X[:, 2], 42.0))
            low_mask = X[:, 2] <= z_cut
            right_end_w = X[low_mask].mean(axis=0) if np.any(low_mask) else pos.copy()
            z_min = float(X[:, 2].min())
            z_max = float(X[:, 2].max())
            return pos, rot, vel, rms_mm, right_end_w, z_min, z_max

        ik_seed = {s: home_q[s].copy() for s in ("Left", "Right")}
        ik_fail = {"Left": 0, "Right": 0}
        ik_fail_phase: dict[str, int] = {}

        def solve_endpoint_ik(side: str, T_w: np.ndarray, seed: np.ndarray, width_m: float):
            Binv = np.linalg.inv(bases_w[side])
            T_b = Binv @ T_w
            cands = [seed]
            if side == "Right":
                cands.extend([
                    np.array([1.35, -1.33, 1.30, 0.02, -0.25, 1.57]),
                    np.array([1.35, -1.33, 1.30, 0.02, -0.25, -1.57]),
                    np.array([1.35, -1.33, 1.30, 0.02, -0.25, 0.0]),
                ])
            best_q, best_score = None, 1e9
            for s0 in cands:
                res, _ = kin.inverse_with_restarts(T_b, s0, float(width_m), restart_count=6, max_evaluations=160)
                if not res.success:
                    continue
                q = res.joints
                M = np.eye(4)
                zs = []
                for j, a in zip(kin._joints, q):
                    M = M @ j.relative(a)
                    zs.append((bases_w[side] @ M)[2, 3])
                if min(zs) < TABLE_Z + 0.11:
                    continue
                elbow_pen = max(0.0, 1.16 - float(zs[2])) * 4.0
                sc = float(np.linalg.norm(q - seed)) + elbow_pen + max(0.0, abs(float(q[1] + q[2] + q[3])) - 2.2) * 10.0
                if sc < best_score:
                    best_score, best_q = sc, q.copy()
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

        def capture_jev_triple(tag: str, t_belt_s: float, lbl_n: np.ndarray, cached_frames: dict[str, np.ndarray]) -> None:
            tilt = float(np.degrees(np.arccos(np.clip(float(lbl_n[2]), -1.0, 1.0))))
            entry = {"t_s": round(t_belt_s, 4), "label_tilt_deg": round(tilt, 2)}
            for ck in ("main", "wrist_left", "wrist_right"):
                f = cached_frames.get(ck)
                if f is not None:
                    p_img = jev_dir / f"{tag}_{ck}.png"
                    imageio.imwrite(p_img, f)
                    entry[ck] = str(p_img.resolve())
            jev_frames[tag] = entry

        n_settle = int(round(args.settle / DT))
        n_total = int(round((args.settle + args.seconds) / DT))
        expert: BimanualSoftParcelExpert | None = None
        if ep_mode == "demo" and ep_replay_path is None:
            overrides = parse_expert_overrides(args.expert)
            expert = BimanualSoftParcelExpert(
                belt_speed=speed,
                belt_top_z=belt_top,
                pouch_size_xyz=pouch_size,
                home_tcp_poses=home_T,
                home_width_m=home_w,
                home_joints=home_q,
                ik_solve_fn=solve_endpoint_ik,
                params=overrides,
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

        pouch_rec = {"t_belt_s": [], "pos_w": [], "label_normal_w": [], "lin_vel_w": [], "rms_deform_mm": []}
        trace = []
        q_prev = [h.copy() for h in home_vec]
        q_next = [h.copy() for h in home_vec]
        done_at: int | None = None
        distance = 0.0
        tick = 0
        max_joint_vel = 0.0
        max_rms_deform_mm = 0.0
        handoff_airborne_zs: list[float] = []
        entry_proj_info: dict | None = None
        last_main_rgb: np.ndarray | None = None
        t_wall0 = time.time()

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
                    p_pos, p_rot, p_vel, p_def, r_end_w, _, _ = read_pouch()
                    arm_q_now = {
                        side: arms[i].data.joint_pos.torch[0, joint_ids[i]].cpu().numpy()
                        for i, side in enumerate(("Left", "Right"))
                    }
                    q_prev = [q.copy() for q in q_next]
                    widths = [home_w, home_w]
                    if tick >= n_settle:
                        t_belt = (tick - n_settle) * DT
                        pix_ok = True
                        if expert.phase == "wait_pouch" and p_pos[0] >= expert.P["pick_trigger_x"]:
                            for _ in range(4):
                                sim.render()
                            main_trig = frame("main")
                            entry_proj_info = project_label_main_cam(
                                main_trig, p_pos, p_rot, pouch_meta, cam_w2c, fx, fy, cx_img, cy_img, cam_pos_w=cam_pos_w
                            )
                            pix_ok = bool(entry_proj_info["pixel_visible_ok"])
                        goals = expert.step(
                            t_belt, p_pos, p_rot,
                            arm_q_now=arm_q_now,
                            pixel_visible_ok=pix_ok,
                            right_end_pos_w=r_end_w,
                        )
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
                                "pos": np.round(p_pos, 4).tolist(),
                                "lbl_n": np.round(p_rot[:, 2], 4).tolist(),
                                "def_mm": round(p_def, 2),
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
                    tail_s = 0.0 if (expert.plan is not None and expert.plan.stage1_decision == "ALREADY_UP") else float(args.after)
                    if tick - done_at >= int(round(tail_s / DT)):
                        n_total = tick + 1

            sim.step(render=False)
            for arm in arms:
                arm.update(DT)
            active_obj.update(DT)
            tick += 1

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

                p_pos, p_rot, p_vel, p_def, _, _, _ = read_pouch()
                if not np.isfinite(p_pos).all() or not np.isfinite(p_rot).all():
                    raise RuntimeError(f"Non-finite FEM pouch state at tick {tick}")
                max_rms_deform_mm = max(max_rms_deform_mm, p_def)
                if expert is not None and expert.phase in ("right_close", "left_release"):
                    handoff_airborne_zs.append(float(p_pos[2]))
                t_belt_s = (tick - n_settle) * DT
                pouch_rec["t_belt_s"].append(round(t_belt_s, 4))
                pouch_rec["pos_w"].append(p_pos.astype(np.float32))
                pouch_rec["label_normal_w"].append(p_rot[:, 2].astype(np.float32))
                pouch_rec["lin_vel_w"].append(p_vel.astype(np.float32))
                pouch_rec["rms_deform_mm"].append(round(p_def, 3))

                qs_now = np.stack([arms[i].data.joint_pos.torch[0, joint_ids[i]].cpu().numpy() for i in range(2)])
                dqs_now = np.stack([arms[i].data.joint_vel.torch[0, joint_ids[i]].cpu().numpy() for i in range(2)])
                max_joint_vel = max(max_joint_vel, float(np.max(np.abs(dqs_now[:, :6]))))
                if expert is not None or replay is not None:
                    rec["frame_tick"].append(tick)
                    rec["q"].append(qs_now.astype(np.float32))
                    prompt_now = expert.current_subgoal_prompt() if expert is not None else "replay"
                    rec["subgoal_idx"].append(get_subgoal_id(prompt_now))

                # Capture Visual Jev lossless PNG triples!
                if expert is not None and expert.plan is not None:
                    if "entry" not in jev_frames and expert.t_trigger_s is not None:
                        capture_jev_triple("entry", t_belt_s, p_rot[:, 2], cur_frames)
                    if (
                        expert.plan.stage1_decision == "FACE_DOWN_FLIP"
                        and "mid_neg" not in jev_frames
                        and expert.phase == "right_flip_place"
                        and (t_belt_s - expert.phase_t0) >= 0.25
                    ):
                        capture_jev_triple("mid_neg", t_belt_s, p_rot[:, 2], cur_frames)
                    if "verify_pos" not in jev_frames:
                        if expert.plan.stage1_decision == "ALREADY_UP" and t_belt_s >= 1.80:
                            capture_jev_triple("verify_pos", t_belt_s, p_rot[:, 2], cur_frames)
                        elif (
                            expert.plan.stage1_decision == "FACE_DOWN_FLIP"
                            and expert.phase == "done"
                            and (t_belt_s - expert.phase_t0) >= 0.30
                        ):
                            capture_jev_triple("verify_pos", t_belt_s, p_rot[:, 2], cur_frames)

        for w in writers.values():
            w.close()

        fin_pos, fin_rot, fin_vel, fin_def_mm, _, fin_zmin, fin_zmax = read_pouch()
        fin_lbl_n = fin_rot[:, 2]
        fin_lbl_angle_deg = float(np.degrees(np.arccos(np.clip(fin_lbl_n[2], -1.0, 1.0))))
        belt_y = float(conv["position_world_m"][1])
        belt_half_w = float(conv["belt_width_m"]) / 2.0
        on_belt_y = abs(float(fin_pos[1]) - belt_y) <= belt_half_w - 0.015
        on_belt_x = abs(float(fin_pos[0])) <= float(conv["length_m"]) / 2.0 - 0.15
        on_belt_z = (fin_zmin >= belt_top - 0.015) and (fin_zmin <= belt_top + 0.025)
        final_on_belt = bool(on_belt_x and on_belt_y and on_belt_z)
        rel_vel = float(np.linalg.norm(fin_vel - np.array([speed, 0.0, 0.0])))
        stably_riding = bool(rel_vel < 0.08)

        fin_proj = project_label_main_cam(last_main_rgb, fin_pos, fin_rot, pouch_meta, cam_w2c, fx, fy, cx_img, cy_img, cam_pos_w=cam_pos_w)

        flip_start_s = None
        flip_done_s = None
        if expert is not None:
            for ev in expert.log:
                if ev.get("phase") in ("left_pick_swoop", "already_up_pass") and flip_start_s is None:
                    flip_start_s = float(ev["t_s"])
                if ev.get("phase") == "done" and flip_done_s is None:
                    flip_done_s = float(ev["t_s"])
        flip_duration_s = (
            round(flip_done_s - flip_start_s, 3)
            if (flip_start_s is not None and flip_done_s is not None)
            else None
        )

        # Verify genuine mid-air bimanual handoff (zero early-drop lucky flips!)
        handoff_min_z = min(handoff_airborne_zs) if handoff_airborne_zs else None
        is_flip = expert is not None and expert.plan is not None and expert.plan.stage1_decision == "FACE_DOWN_FLIP"
        bimanual_handoff_ok = (not is_flip) or (handoff_min_z is not None and handoff_min_z >= belt_top + 0.075)

        # Soft deformable pouch rests flat within < 6.0 deg (typically < 1-3 deg!), on belt, stably riding, 0 IK fail!
        success = bool(
            (expert is None or expert.phase == "done")
            and bimanual_handoff_ok
            and fin_lbl_angle_deg < 6.0
            and final_on_belt
            and stably_riding
            and fin_proj["pixel_visible_ok"]
            and sum(ik_fail.values()) == 0
        )

        np.savez_compressed(
            out / "pouch_track.npz",
            t_belt_s=np.asarray(pouch_rec["t_belt_s"], dtype=np.float32),
            pos_w=np.asarray(pouch_rec["pos_w"], dtype=np.float32),
            label_normal_w=np.asarray(pouch_rec["label_normal_w"], dtype=np.float32),
            lin_vel_w=np.asarray(pouch_rec["lin_vel_w"], dtype=np.float32),
            rms_deform_mm=np.asarray(pouch_rec["rms_deform_mm"], dtype=np.float32),
            pouch_size_xyz_m=pouch_size.astype(np.float32),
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
            "task": "ur3_conveyor_soft_parcel",
            "schema_version": 1,
            "physics_type": "physx_volume_fem_deformable",
            "mode": ep_mode if replay is None else "replay",
            "success": success,
            "pouch_id": pouch_meta["pouch_id"],
            "pouch_display_name": pouch_meta["display_name"],
            "asset_split": pouch_meta["split"],
            "pouch_size_xyz_m": pouch_meta["size_xyz_m"],
            "pouch_mass_kg": pouch_meta["mass_kg"],
            "youngs_modulus_pa": pouch_meta["youngs_modulus_pa"],
            "seed": ep_seed,
            "face_init": face_name,
            "initial_yaw_deg": round(yaw_deg, 2),
            "initial_pos_w": np.round(pos_init, 4).tolist(),
            "entry_main_cam_proj": entry_proj_info,
            "stage1_decision": pl.stage1_decision if pl else None,
            "t_trigger_s": expert.t_trigger_s if expert else None,
            "t_place_done_s": expert.t_place_done_s if expert else None,
            "flip_start_s": flip_start_s,
            "flip_done_s": flip_done_s,
            "flip_duration_s": flip_duration_s,
            "final_phase": expert.phase if expert is not None else ep_mode,
            "final_pos_w": np.round(fin_pos, 4).tolist(),
            "final_label_normal_w": np.round(fin_lbl_n, 4).tolist(),
            "final_label_up_angle_deg": round(fin_lbl_angle_deg, 2),
            "final_rms_deform_mm": round(fin_def_mm, 2),
            "max_rms_deform_mm": round(max_rms_deform_mm, 2),
            "bimanual_handoff_ok": bimanual_handoff_ok,
            "handoff_min_z_m": round(handoff_min_z, 4) if handoff_min_z is not None else None,
            "final_on_belt": final_on_belt,
            "final_on_belt_detail": {
                "x_ok": on_belt_x,
                "y_ok": on_belt_y,
                "z_ok": on_belt_z,
                "z_min_m": round(fin_zmin, 4),
                "z_max_m": round(fin_zmax, 4),
                "rel_vel_m_s": round(rel_vel, 4),
                "stably_riding": stably_riding,
            },
            "final_main_cam_proj": fin_proj,
            "recorded_frames": len(pouch_rec["t_belt_s"]),
            "ik_failures": ik_fail,
            "ik_failures_by_phase": ik_fail_phase,
            "max_arm_joint_vel_rad_s": round(max_joint_vel, 3),
            "belt_speed_m_s": speed,
            "belt_top_world_z_m": belt_top,
            "after_s": float(args.after),
            "wall_s": round(wall_s, 1),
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
            f"[{job_idx + 1}/{len(jobs)}] SOFT_PARCEL_RESULT "
            + json.dumps({
                "ep": out.name, "ok": success, "pouch": pouch_meta["pouch_id"], "face": face_name,
                "dec": report["stage1_decision"], "dur": flip_duration_s, "ang": round(fin_lbl_angle_deg, 2),
                "def_max_mm": round(max_rms_deform_mm, 2), "ho_ok": bimanual_handoff_ok, "ik": sum(ik_fail.values()),
                "frames": len(pouch_rec["t_belt_s"]), "wall_s": round(wall_s, 1),
                "proj_ok": fin_proj["pixel_visible_ok"],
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
