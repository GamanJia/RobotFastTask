"""P0 Visual Jev EMPTY-BELT renderer & cross-task camera alignment verifier.

Renders 80 pure empty conveyor belt scenes (40 at clothes home_pose gripper_width=0.07m,
40 at parcel home_pose gripper_width=0.14m) with random DomeLight intensity/color
micro-perturbations and moving belt tread offsets, saving main (640x480) + wrist_left/right
(320x240) PNGs + `empty_belt_annotations.jsonl` for Visual Jev Q1: EMPTY classification.

Also compares `/World/Cameras/D435i` intrinsics/extrinsics against `ur3_conveyor_handoff`
(clothes) and writes `camera_alignment_report.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    p.add_argument("--physics", default="isaacsim_physx")
    p.add_argument("--layout", type=Path, default=PROJECT_ROOT / "configs/scene_layout.json")
    p.add_argument("--home", type=Path, default=PROJECT_ROOT / "configs/home_pose.json")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "jev_dataset/empty_belt")
    p.add_argument("--count-per-mode", type=int, default=40, help="Frames per home_pose gripper width (0.07m & 0.14m)")
    p.add_argument("--seed", type=int, default=777)
    add_launcher_args(p)
    p.add_argument("--headless", action="store_true")
    a = p.parse_args()
    a.enable_cameras, a.require_kit = True, True
    return a


def main(args: argparse.Namespace, physics_cfg) -> None:
    import carb
    import imageio.v2 as imageio
    import isaaclab.sim as sim_utils
    import omni.physics.tensors as tensors
    import omni.replicator.core as rep
    import torch
    from ag_trajectory_retarget import command_width_to_angle
    from conveyor_transport import prepare_belt, tread_poses
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationRootPropertiesCfg, PhysxRigidBodyPropertiesCfg
    from pxr import Gf, UsdGeom, UsdLux
    from restore_inspection_layout import restore_layout
    from scene_layout_overrides import apply_scene_layout
    from tabletop_additions import add_tabletop_assets

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    layout = json.loads(args.layout.read_text())
    home_cfg = json.loads(args.home.read_text())
    conv = layout["conveyor"]

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=DT, device=args.device, physics=physics_cfg, render_interval=1, gravity=(0.0, 0.0, -9.81))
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
    light_cfg = sim_utils.DomeLightCfg(intensity=1350, color=(0.82, 0.82, 0.82))
    light_cfg.func("/World/Light", light_cfg)
    dome_light = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Light"))
    UsdGeom.Xform.Define(stage, "/World/Garment")

    arms = []
    for side in ("Left", "Right"):
        ang = command_width_to_angle(0.14)
        hv = np.array([*home_cfg["joints_rad"][side], ang, -ang, -ang, ang], dtype=np.float32)
        cfg = ArticulationCfg(
            prim_path=f"/World/Robots/{side}",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(RT / "assets/ur3_ag105145.usdc"),
                rigid_props=PhysxRigidBodyPropertiesCfg(disable_gravity=False),
                articulation_props=PhysxArticulationRootPropertiesCfg(enabled_self_collisions=True, fix_root_link=True),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=BASES[side], rot=(0.0, 0.0, 0.0, 1.0),
                joint_pos=dict(zip(ARM_JOINTS + AG_JOINTS, hv)),
                joint_vel={n: 0.0 for n in ARM_JOINTS + AG_JOINTS},
            ),
            actuators={
                "arm": ImplicitActuatorCfg(joint_names_expr=ARM_JOINTS, stiffness=2000.0, damping=100.0),
                "gripper": ImplicitActuatorCfg(joint_names_expr=AG_JOINTS, stiffness=200.0, damping=10.0),
            },
        )
        arms.append(cfg.class_type(cfg))
        make_box_prim(f"/World/MountPlates/{side}", (0.23, 0.23, 0.012), (BASES[side][0], 0.02, 0.926), (0.15, 0.17, 0.19))

    spectator = UsdGeom.Camera.Define(stage, "/World/Cameras/Replay")
    spectator.CreateFocalLengthAttr(24.0)
    spectator.CreateHorizontalApertureAttr(36.0)
    spectator.CreateVerticalApertureAttr(27.0)
    spectator.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
    spectator.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(Gf.Vec3d(0.95, -1.05, 1.85), Gf.Vec3d(0, 0.35, 1.0), Gf.Vec3d(0, 0, 1)).GetInverse()
    )
    restore_layout(stage, disable_added_collisions=True)
    layout_report = apply_scene_layout(stage, args.layout, report_path=out / "scene_layout_overrides.json")
    add_tabletop_assets(stage, args.layout)
    belt = prepare_belt(stage, args.layout, float(conv["belt_speed_m_s"]))

    # Record exact USD D435i intrinsics & extrinsics and compare with ur3_conveyor_handoff
    d435_prim = stage.GetPrimAtPath("/World/Cameras/D435i")
    cam = UsdGeom.Camera(d435_prim)
    xf_d435 = UsdGeom.XformCache().GetLocalToWorldTransform(d435_prim)
    cloth_override_path = next(
        (WORKSPACE_ROOT / "20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/data/raw/top_mixed_400_20261123").rglob("scene_layout_overrides.json"),
        None,
    )
    cloth_cam = json.loads(cloth_override_path.read_text())["main_camera"] if cloth_override_path else None
    box_cam = layout_report["main_camera"]
    align_report = {
        "d435i_prim_path": "/World/Cameras/D435i",
        "focal_length_mm": float(cam.GetFocalLengthAttr().Get()),
        "horizontal_aperture_mm": float(cam.GetHorizontalApertureAttr().Get()),
        "vertical_aperture_mm": float(cam.GetVerticalApertureAttr().Get()),
        "world_matrix_4x4": [[float(xf_d435[r][c]) for c in range(4)] for r in range(4)],
        "box_scene_main_camera": box_cam,
        "clothes_scene_main_camera": cloth_cam,
        "exact_match_with_clothes_scene": bool(cloth_cam is not None and cloth_cam == box_cam),
        "conveyor_position_world_m": conv["position_world_m"],
        "conveyor_belt_top_z_m": float(conv["position_world_m"][2] + conv["belt_top_height_above_table_m"]),
    }
    (out.parent / "camera_alignment_report.json").write_text(json.dumps(align_report, indent=2) + "\n")

    settings = carb.settings.get_settings()
    rep.settings.set_render_rtx_realtime(antialiasing="DLAA")
    settings.set("/rtx-transient/post/aa/limitedOps", True)
    settings.set("/rtx-transient/dlssg/enabled", False)
    rep.orchestrator.set_capture_on_play(False)

    cams = {
        "main": ("/World/Cameras/D435i", (640, 480)),
        "wrist_left": ("/World/Robots/Left/AG105145/base/D405", (320, 240)),
        "wrist_right": ("/World/Robots/Right/AG105145/base/D405", (320, 240)),
    }
    annot = {}
    for k, (path, res) in cams.items():
        prod = rep.create.render_product(path, res)
        a = rep.AnnotatorRegistry.get_annotator("rgb")
        a.attach(prod)
        annot[k] = a

    sim.reset()
    joint_ids = [arm.find_joints(ARM_JOINTS + AG_JOINTS, preserve_order=True)[0] for arm in arms]
    physics = tensors.create_simulation_view("torch")
    treads = physics.create_rigid_body_view(conv["prim_path"] + "/Treads/Tread_*")
    t_idx = torch.arange(treads.count, device=sim.device, dtype=torch.int32)
    order = np.array([int(p.rsplit("_", 1)[1]) for p in treads.prim_paths])

    rng = np.random.default_rng(args.seed)
    records = []
    sample_idx = 0
    for mode_name, grip_w in (("clothes_home_0p07m", 0.07), ("parcel_home_0p14m", 0.14)):
        ang = command_width_to_angle(grip_w)
        for k in range(args.count_per_mode):
            # Subtle lighting + belt tread phase randomization for robust Visual Jev EMPTY training
            intensity = float(rng.uniform(1120.0, 1580.0))
            tint = rng.uniform(0.76, 0.88, size=3)
            dome_light.GetIntensityAttr().Set(intensity)
            dome_light.GetColorAttr().Set(Gf.Vec3f(float(tint[0]), float(tint[1]), float(tint[2])))

            for idx, (side, arm) in enumerate(zip(("Left", "Right"), arms)):
                q_home = np.array([*home_cfg["joints_rad"][side], ang, -ang, -ang, ang], dtype=np.float32)
                # Tiny +-0.015 rad home jitter to cover real servo settling spread
                q_home[:6] += rng.uniform(-0.015, 0.015, size=6).astype(np.float32)
                q = arm.data.joint_pos.torch.clone()
                q[0, joint_ids[idx]] = torch.as_tensor(q_home, device=sim.device)
                arm.write_joint_position_to_sim_index(position=q)
                arm.actuators.target_command.set_position_index(
                    value=torch.as_tensor(q_home, device=sim.device).reshape(1, 10), joint_ids=joint_ids[idx]
                )
                arm.write_data_to_sim()

            dist = float(rng.uniform(0.60, 2.20))
            pose = tread_poses(belt, dist)[order]
            treads.set_transforms(torch.as_tensor(pose, device=sim.device), t_idx)
            sim.step(render=False)
            for _ in range(4):
                sim.render()

            stem = f"empty_{sample_idx:04d}_{mode_name}"
            img_paths = {}
            for ck in cams:
                arr = np.ascontiguousarray(np.asarray(annot[ck].get_data())[:, :, :3], dtype=np.uint8)
                p_img = out / f"{stem}_{ck}.png"
                imageio.imwrite(p_img, arr)
                img_paths[ck] = str(p_img.resolve())

            records.append({
                "sample_id": stem,
                "phase": "entry",
                "object_type": "EMPTY",
                "stage1_decision": "EMPTY_BELT",
                "subgoal_prompt": "The conveyor belt is empty; hold arms at home and wait for the next item",
                "home_mode": mode_name,
                "gripper_width_m": grip_w,
                "light_intensity": round(intensity, 1),
                "images": img_paths,
            })
            sample_idx += 1

    ann_path = out / "empty_belt_annotations.jsonl"
    ann_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
    print(f"Rendered {len(records)} empty_belt samples -> {ann_path}", flush=True)
    print(f"Camera alignment exact match with clothes scene: {align_report['exact_match_with_clothes_scene']}", flush=True)


if __name__ == "__main__":
    a = parse_args()
    with launch_simulation(cfg=PhysicsCfg(), launcher_args=a) as pcfg:
        main(a, pcfg)
