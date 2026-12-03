#!/usr/bin/env python3
"""Persistent-session Isaac Sim FEM closed-loop evaluator for `Visual Jev + Soft Parcel ImageWAM + UR3-CAS`.

100% read-only against Data Generation AI's `/data1/zw/robotics/llj/ur3_conveyor_soft_parcel/`:
reuses the EXACT FEM deformable scene, cameras, pouch catalog, home_pose, physics, and shipping-label
flip scoring metrics from `soft_parcel_env.py` without modifying a single file in that repository.

Real-robot visually-causal 3-layer execution:
  1. Entry (`t_belt = 0.033s`): Queries 3-Task `Visual Jev` (`Q1_route`, `Q2_soft_parcel_stage1`, `Q3_soft_parcel_qr_up`).
     - `ALREADY_UP` -> direct pass-through (holds `home_pose`, stops at `t = 1.85s`).
     - `FACE_DOWN_FLIP` -> routes `Soft Parcel ImageWAM` with `SOFT_PARCEL_FACE_DOWN_FLIP`.
  2. Post-Placement Early-Stop: Once both grippers reopen and arms return near `home_pose`,
     triggers `Visual Jev` (`Q3_soft_parcel_qr_up`) -> smooth retract & 0.45s steady belt ride -> stop timer.
  3. Underlying 90 Hz Servo + Hard Safety Guard: `UR3-CAS` raised-cosine seam blending on 12/14 dims,
     and 90 Hz 3D-FK belt clearance check (`>= 7.5 mm` above `belt_top`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import sys
import time
import traceback

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path("/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff")
SOFT_ROOT = Path("/data1/zw/robotics/llj/ur3_conveyor_soft_parcel")
RT = ROOT / "code/UR3_Conveyor_Scene/runtime"
for p in (str(RT), str(SOFT_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab.physics import PhysicsCfg  # noqa: E402
import soft_parcel_env as spe  # noqa: E402

ARM_IDX = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int64)

STAGE1_TO_SUBGOAL = {
    "ALREADY_UP": "SOFT_PARCEL_ALREADY_UP",
    "FACE_DOWN_FLIP": "SOFT_PARCEL_FACE_DOWN_FLIP",
}


def width_from_angle(a: float) -> float:
    return float(np.clip(0.145 - 2.0 * (0.064 * (1.0 - np.cos(a)) + 0.0582 * np.sin(a)), 0.0, 0.145))


@dataclass
class PendingChunk:
    observed: int
    arrival: int
    actions: np.ndarray


class SoftParcelUR3CAS:
    """Conveyor-aware raised-cosine seam blending + phase-locked continuous grippers."""

    def __init__(self, execute_steps: int = 8, seam_frames: int = 3, async_delay: int = 0, smooth_all_dims: bool = True):
        self.execute_steps = max(1, int(execute_steps))
        self.seam_frames = max(0, int(seam_frames))
        self.async_delay = max(0, int(async_delay))
        self.smooth_all_dims = bool(smooth_all_dims)
        self.pending: PendingChunk | None = None
        self.active: PendingChunk | None = None
        self.commands: np.ndarray | None = None
        self.adopt_frame: int = -1
        self.next_query_frame: int = 0
        self.request_count: int = 0

    def reset(self) -> None:
        self.pending = None
        self.active = None
        self.commands = None
        self.adopt_frame = -1
        self.next_query_frame = 0
        self.request_count = 0

    def _cosine_weights(self, length: int) -> np.ndarray:
        if length <= 1:
            return np.zeros((length, 1), dtype=np.float32)
        t = np.linspace(0.0, np.pi, length, dtype=np.float32)
        w = 0.5 * (1.0 + np.cos(t))
        w[0] = 1.0
        w[-1] = 0.0
        return w[:, None]

    def _adopt(self, frame: int) -> bool:
        if self.pending is None or self.pending.arrival != frame:
            return False
        cand, self.pending = self.pending, None
        skip = frame - cand.observed
        if skip >= len(cand.actions):
            return False
        new = cand.actions[skip:].copy()
        if self.active is not None and self.commands is not None and self.seam_frames > 0:
            offset = frame - self.adopt_frame
            old = self.commands[offset:]
            if len(old) == 0:
                old = self.commands[-1:]
            overlap = min(len(new), self.seam_frames)
            if overlap > 0:
                if len(old) < overlap:
                    old = np.concatenate((old, np.repeat(old[-1:], overlap - len(old), axis=0)), axis=0)
                w = self._cosine_weights(overlap)
                if self.smooth_all_dims:
                    new[:overlap] = w * old[:overlap] + (1.0 - w) * new[:overlap]
                else:
                    new[:overlap, ARM_IDX] = w * old[:overlap, ARM_IDX] + (1.0 - w) * new[:overlap, ARM_IDX]
        self.active = cand
        self.commands = new
        self.adopt_frame = frame
        self.next_query_frame = frame + self.execute_steps
        return True

    def step(self, frame: int, query_fn, fallback: np.ndarray) -> tuple[np.ndarray, bool]:
        queried = False
        self._adopt(frame)
        if frame >= self.next_query_frame and self.pending is None:
            actions = np.asarray(query_fn(), dtype=np.float32)
            assert actions.ndim == 2 and actions.shape[1] == 14 and len(actions) >= 8, f"Bad chunk: {actions.shape}"
            delay = 0 if (self.async_delay == 0 or self.active is None) else self.async_delay
            self.pending = PendingChunk(frame, frame + delay, actions.copy())
            self.request_count += 1
            queried = True
            self._adopt(frame)
        offset = frame - self.adopt_frame
        if self.commands is not None and 0 <= offset < len(self.commands):
            return self.commands[offset].copy(), queried
        return fallback.copy(), queried


def make_quad_frame(frames: dict[str, np.ndarray], hud_lines: list[str]) -> np.ndarray:
    def _fit(img: np.ndarray | None, w: int, h: int, label: str) -> np.ndarray:
        out = np.zeros((h, w, 3), dtype=np.uint8) if img is None else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(out, (0, 0), (w, 24), (15, 18, 24), -1)
        cv2.putText(out, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 242, 250), 1, cv2.LINE_AA)
        return out

    ov = _fit(frames.get("overview"), 640, 360, "Overview")
    mn = _fit(frames.get("main"), 640, 360, "Main D435i (640x480)")
    wl = _fit(frames.get("wrist_left"), 640, 360, "Wrist Left D405")
    wr = _fit(frames.get("wrist_right"), 640, 360, "Wrist Right D405")
    quad = np.concatenate([np.concatenate([ov, mn], axis=1), np.concatenate([wl, wr], axis=1)], axis=0)
    bar_h = 22 * len(hud_lines) + 10
    cv2.rectangle(quad, (8, 720 - bar_h - 8), (1272, 712), (12, 16, 22), -1)
    for i, line in enumerate(hud_lines):
        cv2.putText(
            quad, line, (18, 720 - bar_h + 14 + 22 * i),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 245, 165) if i == 0 else (230, 236, 242), 1, cv2.LINE_AA,
        )
    return quad


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    p.add_argument("--physics", default="isaacsim_physx")
    p.add_argument("--layout", type=Path, default=SOFT_ROOT / "configs/scene_layout.json")
    p.add_argument("--home", type=Path, default=SOFT_ROOT / "configs/home_pose.json")
    p.add_argument("--catalog", type=Path, default=SOFT_ROOT / "configs/pouch_catalog.json")
    p.add_argument("--panel-dir", required=True, type=Path, help="e.g. dev_seen_20 or blind_unseen_16")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--policy-socket", required=True, type=Path)
    p.add_argument("--task-id", type=str, default="soft_parcel_flip")
    p.add_argument("--jev-socket", type=Path, default=None)
    p.add_argument("--oracle-jev", action="store_true")
    p.add_argument("--exec-steps", type=int, default=8)
    p.add_argument("--seam-frames", type=int, default=3)
    p.add_argument("--async-delay", type=int, default=0)
    p.add_argument("--smooth-all-dims", action="store_true")
    p.add_argument("--max-seconds", type=float, default=9.5)
    p.add_argument("--speed", type=float, default=0.05)
    p.add_argument("--gravity", type=float, default=9.81)
    p.add_argument("--settle", type=float, default=0.45)
    p.add_argument("--grip-stiffness", type=float, default=420.0)
    p.add_argument("--grip-effort", type=float, default=55.0)
    p.add_argument("--pad-friction", type=float, default=3.5)
    p.add_argument("--res", type=int, nargs=2, default=[640, 480])
    p.add_argument("--wrist-res", type=int, nargs=2, default=[320, 240])
    p.add_argument("--record-quad", action="store_true", default=True)
    p.add_argument("--no-quad", dest="record_quad", action="store_false")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--noise-seed", type=int, default=20261201)
    p.add_argument("--belt-guard-mm", type=float, default=7.5)
    add_launcher_args(p)
    p.add_argument("--headless", action="store_true")
    a = p.parse_args()
    a.enable_cameras, a.require_kit = True, True
    if (not a.oracle_jev) and a.jev_socket is None:
        p.error("Must pass --jev-socket or --oracle-jev")
    return a


def load_panel_jobs(panel_dir: Path, out_dir: Path, max_episodes: int | None) -> list[dict]:
    jobs = []
    for ep in sorted(panel_dir.iterdir()):
        rp = ep / "report.json"
        if not rp.is_file():
            continue
        r = json.loads(rp.read_text(encoding="utf-8"))
        jobs.append({
            "ep_name": ep.name,
            "out": str((out_dir / "episodes" / ep.name).resolve()),
            "pouch_id": str(r["pouch_id"]),
            "asset_split": str(r.get("asset_split", "seen")),
            "face_init": str(r["face_init"]),
            "yaw_deg": float(r["initial_yaw_deg"]),
            "drop_x": float(r["initial_pos_w"][0]),
            "drop_y": float(r["initial_pos_w"][1]),
            "seed": int(r["seed"]),
            "gt_stage1": str(r.get("stage1_decision") or ("ALREADY_UP" if r["face_init"] == "up" else "FACE_DOWN_FLIP")),
            "expert_ok": bool(r.get("success", False)),
        })
    if max_episodes is not None:
        jobs = jobs[: int(max_episodes)]
    assert jobs, f"No episodes found in {panel_dir}"
    return jobs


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
    from tabletop_additions import add_tabletop_assets

    args.out_dir.mkdir(parents=True, exist_ok=True)
    layout = json.loads(args.layout.read_text())
    home_cfg = json.loads(args.home.read_text())
    catalog = json.loads(args.catalog.read_text())
    conv = layout["conveyor"]
    speed = float(args.speed)
    belt_top = float(conv["position_world_m"][2] + conv["belt_top_height_above_table_m"])

    jobs = load_panel_jobs(args.panel_dir, args.out_dir, args.max_episodes)
    print(f"[soft-parcel-eval] Loaded {len(jobs)} FEM panel jobs from {args.panel_dir} (oracle_jev={args.oracle_jev})", flush=True)

    policy_conn = Client(str(args.policy_socket), family="AF_UNIX", authkey=b"ur3-local-policy")
    jev_conn = Client(str(args.jev_socket), family="AF_UNIX", authkey=b"ur3-visual-jev") if args.jev_socket else None

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=spe.DT,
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
    sim_utils.DomeLightCfg(intensity=1350, color=(0.82, 0.82, 0.82)).func("/World/Light", sim_utils.DomeLightCfg(intensity=1350, color=(0.82, 0.82, 0.82)))
    UsdGeom.Xform.Define(stage, "/World/Garment")

    home_w = float(home_cfg.get("gripper_width_m", 0.14))
    home_q = {s: np.array(home_cfg["joints_rad"][s], dtype=float) for s in ("Left", "Right")}
    home_vec = []
    for side in ("Left", "Right"):
        ang = command_width_to_angle(home_w)
        home_vec.append(np.array([*home_cfg["joints_rad"][side], ang, -ang, -ang, ang], dtype=np.float32))
    home_action_14 = np.array([*home_q["Left"], home_w, *home_q["Right"], home_w], dtype=np.float32)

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
                pos=spe.BASES[side],
                rot=(0.0, 0.0, 0.0, 1.0),
                joint_pos=dict(zip(spe.ARM_JOINTS + spe.AG_JOINTS, home_vec[idx])),
                joint_vel={n: 0.0 for n in spe.ARM_JOINTS + spe.AG_JOINTS},
            ),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=spe.ARM_JOINTS,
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
        make_box_prim(f"/World/MountPlates/{side}", (0.23, 0.23, 0.012), (spe.BASES[side][0], 0.02, 0.926), (0.15, 0.17, 0.19))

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

    restore_layout(stage, disable_added_collisions=True, report_path=args.out_dir / "layout_restoration.json")
    layout_report = apply_scene_layout(stage, args.layout, report_path=args.out_dir / "scene_layout_overrides.json")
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

    d435_prim = stage.GetPrimAtPath("/World/Cameras/D435i")
    d435_cam = UsdGeom.Camera(d435_prim)
    fl_mm = float(d435_cam.GetFocalLengthAttr().Get())
    ha_mm = float(d435_cam.GetHorizontalApertureAttr().Get())
    va_mm = float(d435_cam.GetVerticalApertureAttr().Get())
    img_w, img_h = int(args.res[0]), int(args.res[1])
    fx, fy = img_w * fl_mm / ha_mm, img_h * fl_mm / va_mm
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
    if args.record_quad:
        overview = UsdGeom.Camera.Define(stage, "/World/Cameras/SoftOverview")
        overview.CreateFocalLengthAttr(22.0)
        overview.CreateHorizontalApertureAttr(36.0)
        overview.CreateVerticalApertureAttr(20.25)
        overview.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
        overview.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.05, -0.95, 1.62), Gf.Vec3d(-0.02, 0.30, 1.04), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
        cams["overview"] = ("/World/Cameras/SoftOverview", (640, 360))

    annot = {}
    for key, (path, res) in cams.items():
        product = rep.create.render_product(path, res)
        a = rep.AnnotatorRegistry.get_annotator("rgb")
        a.attach(product)
        annot[key] = a

    def get_frame(key: str):
        v = np.asarray(annot[key].get_data())
        return np.ascontiguousarray(v[:, :, :3], dtype=np.uint8) if v.ndim == 3 and v.shape[0] > 0 else None

    kin = AGKinematics()
    app = omni.kit.app.get_app()

    # Pre-spawn ALL needed FEM pouches ONCE before sim.reset()
    needed_pids = sorted({j["pouch_id"] for j in jobs})
    make_box_prim("/World/PouchParkingFloor", (12.0, 4.0, 0.10), (0.0, -4.0, -4.05), (0.1, 0.1, 0.1))
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/PouchParkingFloor")).MakeInvisible()

    pouch_objs: dict[str, object] = {}
    pouch_rest_pts: dict[str, np.ndarray] = {}
    park_pos_map: dict[str, np.ndarray] = {}
    for p_idx, pid in enumerate(needed_pids):
        pmeta = catalog["pouches"][pid]
        ppath = f"/World/SoftParcels/{pid}"
        pp = np.array([-3.0 + 0.55 * p_idx, -4.0, -4.0 + 0.5 * float(pmeta["thickness_center_m"]) + 0.015], dtype=float)
        park_pos_map[pid] = pp
        with np.load(pmeta["sim_meta_path"], allow_pickle=False) as sm:
            pouch_rest_pts[pid] = sm["rest_points"].astype(np.float64)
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

    sim.reset()
    if layout_report.get("applied"):
        restore_replay_camera(stage, layout_report)
    for _obj in pouch_objs.values():
        _obj.update(0.0)

    joint_ids = [arm.find_joints(spe.ARM_JOINTS + spe.AG_JOINTS, preserve_order=True)[0] for arm in arms]
    physics = tensors.create_simulation_view("torch")
    treads = physics.create_rigid_body_view(conv["prim_path"] + "/Treads/Tread_*")
    t_idx = torch.arange(treads.count, device=sim.device, dtype=torch.int32)
    order = np.array([int(p.rsplit("_", 1)[1]) for p in treads.prim_paths])

    bases_w = {}
    for side, arm in zip(("Left", "Right"), arms):
        bid = arm.find_bodies("base_link")[0][0]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(arm.data.body_link_quat_w.torch[0, bid].cpu().numpy()).as_matrix()
        T[:3, 3] = arm.data.body_link_pos_w.torch[0, bid].cpu().numpy()
        bases_w[side] = T

    def fk_min_belt_clearance_mm(q_left10: np.ndarray, q_right10: np.ndarray) -> float:
        min_clr_m = 9.9
        for side, q10 in (("Left", q_left10), ("Right", q_right10)):
            w = width_from_angle(float(q10[6]))
            T_tcp = bases_w[side] @ kin.forward(q10[:6].astype(float), w)
            min_clr_m = min(min_clr_m, float(T_tcp[2, 3]) - belt_top)
        return min_clr_m * 1000.0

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

    def action14_to_q10(act14: np.ndarray) -> list[np.ndarray]:
        out_q = []
        for i in range(2):
            one = act14[i * 7 : (i + 1) * 7]
            w = float(np.clip(one[6], 0.0, 0.145))
            ang = command_width_to_angle(w)
            out_q.append(np.array([*one[:6], ang, -ang, -ang, ang], dtype=np.float32))
        return out_q

    def read_state14() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        qL = arms[0].data.joint_pos.torch[0, joint_ids[0]].detach().cpu().numpy().astype(np.float32)
        qR = arms[1].data.joint_pos.torch[0, joint_ids[1]].detach().cpu().numpy().astype(np.float32)
        st14 = np.array(
            [*qL[:6], width_from_angle(float(qL[6])), *qR[:6], width_from_angle(float(qR[6]))],
            dtype=np.float32,
        )
        return st14, qL, qR

    def query_jev(rgb: np.ndarray, questions: list[str], job: dict) -> tuple[dict, float]:
        if args.oracle_jev or jev_conn is None:
            res = {}
            for qk in questions:
                if qk == "Q1_route":
                    ans = "SOFT_PARCEL"
                elif qk == "Q2_soft_parcel_stage1":
                    ans = str(job["gt_stage1"])
                elif qk == "Q3_soft_parcel_qr_up":
                    ans = "YES" if job["gt_stage1"] == "ALREADY_UP" else "NO"
                else:
                    ans = "SOFT_PARCEL"
                res[qk] = {"answer": ans, "prob": 1.0, "probs": {ans: 1.0}, "answer_mass": 1.0}
            return res, 0.0
        jev_conn.send({"rgb": rgb, "questions": questions})
        rep_msg = jev_conn.recv()
        if "error" in rep_msg:
            raise RuntimeError(rep_msg["error"])
        return rep_msg["results"], float(rep_msg["wall_ms"])

    all_reports = []
    cas = SoftParcelUR3CAS(
        execute_steps=args.exec_steps,
        seam_frames=args.seam_frames,
        async_delay=args.async_delay,
        smooth_all_dims=args.smooth_all_dims,
    )

    for job_idx, job in enumerate(jobs):
        if not app.is_running():
            break
        out = Path(job["out"])
        out.mkdir(parents=True, exist_ok=True)
        cas.reset()

        rng = np.random.default_rng(int(job["seed"]))
        pouch_meta, face_name, pos_init, R_init, yaw_deg = spe.select_pouch_and_pose(
            catalog, job["pouch_id"], job["face_init"], job["yaw_deg"], job["drop_x"], job["drop_y"], belt_top, rng
        )
        active_pid = pouch_meta["pouch_id"]
        active_obj = pouch_objs[active_pid]
        P0_active = pouch_rest_pts[active_pid]

        for pid_k, obj_k in pouch_objs.items():
            P0_k = pouch_rest_pts[pid_k]
            pts_w = (P0_k @ R_init.T + pos_init).astype(np.float32) if pid_k == active_pid else (P0_k + park_pos_map[pid_k]).astype(np.float32)
            state_6d = np.zeros((1, len(P0_k), 6), dtype=np.float32)
            state_6d[0, :, :3] = pts_w
            obj_k.write_nodal_state_to_sim_index(torch.as_tensor(state_6d, device=sim.device))
            obj_k.update(spe.DT)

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
            arm.update(spe.DT)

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
            pos, rot, rms_mm = spe.kabsch_pose_and_deform(P0_active, X)
            return pos, rot, V.mean(axis=0), rms_mm, float(X[:, 2].min()), float(X[:, 2].max())

        n_settle = int(round(args.settle / spe.DT))
        n_total = int(round((args.settle + args.max_seconds) / spe.DT))
        q_prev = [h.copy() for h in home_vec]
        q_next = [h.copy() for h in home_vec]
        distance = 0.0
        tick = 0
        frame_30hz = 0
        last_frames: dict[str, np.ndarray] = {}

        pred_route = None
        pred_s1 = None
        active_subgoal_id = "SOFT_PARCEL_FACE_DOWN_FLIP"
        pass_through_mode = False
        retract_done_at_tick: int | None = None
        t_done_s: float | None = None
        last_verify_frame = -999
        jev_events: list[dict] = []
        policy_wall_ms: list[float] = []
        min_belt_clr_mm = 999.0
        guard_clamps = 0
        max_joint_vel = 0.0
        max_rms_deform_mm = 0.0

        quad_writer = None
        if args.record_quad:
            quad_writer = imageio.get_writer(
                str(out / "quad.mp4"), fps=30, codec="libx264", quality=8, macro_block_size=16,
                ffmpeg_log_level="error", output_params=["-movflags", "+faststart"],
            )
        main_writer = imageio.get_writer(
            str(out / "main.mp4"), fps=30, codec="libx264", quality=8, macro_block_size=16,
            ffmpeg_log_level="error", output_params=["-movflags", "+faststart"],
        )

        t_wall0 = time.time()
        for _ in range(12 if job_idx == 0 else 4):
            sim.render()

        while tick < n_total and app.is_running():
            v = 0.0 if tick < n_settle else speed
            pose = tread_poses(belt, distance)[order]
            nxt = tread_poses(belt, distance + v * spe.DT)[order]
            vel = np.zeros((treads.count, 6), np.float32)
            vel[:, :3] = (nxt[:, :3] - pose[:, :3]) / spe.DT
            ang1 = 2.0 * np.arctan2(pose[:, 4], pose[:, 6])
            ang2 = 2.0 * np.arctan2(nxt[:, 4], nxt[:, 6])
            vel[:, 4] = ((ang2 - ang1 + np.pi) % (2.0 * np.pi) - np.pi) / spe.DT
            treads.set_transforms(torch.as_tensor(pose, device=sim.device), t_idx)
            treads.set_velocities(torch.as_tensor(vel, device=sim.device), t_idx)
            distance += v * spe.DT

            if tick < n_settle:
                apply_arm_targets(home_vec)
            else:
                if tick == n_settle:
                    for _ in range(3):
                        sim.render()
                if (tick - n_settle) % 3 == 0:
                    t_belt_s = (tick - n_settle) * spe.DT
                    sim.render()
                    for ck in cams:
                        f = get_frame(ck)
                        if f is not None:
                            last_frames[ck] = f
                    st14, qL_now, qR_now = read_state14()
                    q_prev = [q.copy() for q in q_next]

                    if frame_30hz == 0:
                        jres, jms = query_jev(
                            last_frames["main"],
                            ["Q1_route", "Q2_soft_parcel_stage1", "Q3_soft_parcel_qr_up"],
                            job,
                        )
                        pred_route = jres["Q1_route"]["answer"]
                        pred_s1 = jres["Q2_soft_parcel_stage1"]["answer"]
                        q3_yes_p = float(jres["Q3_soft_parcel_qr_up"]["probs"].get("YES", 0.0))
                        active_subgoal_id = STAGE1_TO_SUBGOAL.get(pred_s1, "SOFT_PARCEL_FACE_DOWN_FLIP")
                        jev_events.append({"event": "entry", "t_s": round(t_belt_s, 3), "wall_ms": jms, "res": jres})
                        if pred_s1 == "ALREADY_UP" and (q3_yes_p >= 0.70 or args.oracle_jev):
                            pass_through_mode = True
                            t_done_s = 0.0

                    if pass_through_mode:
                        act14 = home_action_14.copy()
                        if t_belt_s >= 1.85 and retract_done_at_tick is None:
                            retract_done_at_tick = tick
                            n_total = tick + 1
                    elif retract_done_at_tick is not None:
                        cur_act = np.array([
                            *q_prev[0][:6], width_from_angle(float(q_prev[0][6])),
                            *q_prev[1][:6], width_from_angle(float(q_prev[1][6])),
                        ], dtype=np.float32)
                        act14 = cur_act + 0.35 * (home_action_14 - cur_act)
                    else:
                        both_open = (float(st14[6]) > 0.115 and float(st14[13]) > 0.115)
                        near_home = (
                            float(np.linalg.norm(qL_now[:6] - home_q["Left"])) < 0.32
                            and float(np.linalg.norm(qR_now[:6] - home_q["Right"])) < 0.32
                        )
                        if (not args.oracle_jev) and t_belt_s >= 4.4 and both_open and near_home and (frame_30hz - last_verify_frame >= 6):
                            last_verify_frame = frame_30hz
                            jres3, jms3 = query_jev(last_frames["main"], ["Q3_soft_parcel_qr_up"], job)
                            q3_ans = jres3["Q3_soft_parcel_qr_up"]["answer"]
                            q3_p = float(jres3["Q3_soft_parcel_qr_up"]["probs"].get("YES", 0.0))
                            jev_events.append({"event": "verify", "t_s": round(t_belt_s, 3), "wall_ms": jms3, "res": jres3})
                            if q3_ans == "YES" and q3_p >= 0.80:
                                retract_done_at_tick = tick
                                t_done_s = round(t_belt_s, 3)
                                n_total = min(n_total, tick + int(round(0.45 / spe.DT)))
                        elif args.oracle_jev and t_belt_s >= 5.5 and both_open and near_home:
                            retract_done_at_tick = tick
                            t_done_s = round(t_belt_s, 3)
                            n_total = min(n_total, tick + int(round(0.45 / spe.DT)))

                        if retract_done_at_tick is not None:
                            act14 = home_action_14.copy()
                        else:
                            def _query_mot():
                                req = {
                                    "task_id": args.task_id,
                                    "subgoal_id": active_subgoal_id,
                                    "state": st14,
                                    "main": last_frames["main"],
                                    "wrist_left": last_frames["wrist_left"],
                                    "wrist_right": last_frames["wrist_right"],
                                    "_policy_noise": int(args.noise_seed) + int(job["seed"]) * 1000 + cas.request_count,
                                }
                                policy_conn.send(req)
                                resp = policy_conn.recv()
                                if "error" in resp:
                                    raise RuntimeError(resp["error"])
                                policy_wall_ms.append(float(resp.get("inference_wall_s", 0.0)) * 1000.0)
                                return resp["actions"]

                            act14, _ = cas.step(frame_30hz, _query_mot, fallback=st14)

                    cand_q = action14_to_q10(act14)
                    cand_clr = fk_min_belt_clearance_mm(cand_q[0], cand_q[1])
                    if cand_clr < float(args.belt_guard_mm):
                        guard_clamps += 1
                        for si in range(2):
                            cand_q[si][:6] = q_prev[si][:6]
                    q_next = cand_q

                    _, prot_now, _, pdef_now, _, _ = read_pouch()
                    max_rms_deform_mm = max(max_rms_deform_mm, float(pdef_now))
                    if "main" in last_frames:
                        main_writer.append_data(last_frames["main"])
                    if quad_writer is not None:
                        tilt_now = float(np.degrees(np.arccos(np.clip(float(prot_now[2, 2]), -1.0, 1.0))))
                        hud = [
                            f"{job['ep_name']} ({job['asset_split']}) | t={t_belt_s:4.2f}s | Label tilt={tilt_now:5.1f} deg | deform={pdef_now:4.1f}mm",
                            f"Jev Route={pred_route} S1={pred_s1} | Subgoal={active_subgoal_id} | min_clr={min_belt_clr_mm:4.1f}mm",
                        ]
                        quad_writer.append_data(make_quad_frame(last_frames, hud))
                    frame_30hz += 1

                alpha = ((tick - n_settle) % 3 + 1) / 3.0
                qs_sub = [q_prev[i] + alpha * (q_next[i] - q_prev[i]) for i in range(2)]
                vs_sub = [(q_next[i] - q_prev[i]) / (3.0 * spe.DT) for i in range(2)]
                apply_arm_targets(qs_sub, vs_sub)

            sim.step(render=False)
            for arm in arms:
                arm.update(spe.DT)
            active_obj.update(spe.DT)
            tick += 1

            if tick > n_settle:
                qL_m = arms[0].data.joint_pos.torch[0, joint_ids[0]].detach().cpu().numpy()
                qR_m = arms[1].data.joint_pos.torch[0, joint_ids[1]].detach().cpu().numpy()
                dqL_m = arms[0].data.joint_vel.torch[0, joint_ids[0]].detach().cpu().numpy()
                dqR_m = arms[1].data.joint_vel.torch[0, joint_ids[1]].detach().cpu().numpy()
                min_belt_clr_mm = min(min_belt_clr_mm, fk_min_belt_clearance_mm(qL_m, qR_m))
                max_joint_vel = max(max_joint_vel, float(np.max(np.abs(dqL_m[:6]))), float(np.max(np.abs(dqR_m[:6]))))

        main_writer.close()
        if quad_writer is not None:
            quad_writer.close()

        fin_pos, fin_rot, fin_vel, fin_def_mm, fin_zmin, fin_zmax = read_pouch()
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

        fin_proj = spe.project_label_main_cam(
            last_frames.get("main"), fin_pos, fin_rot, pouch_meta, cam_w2c, fx, fy, cx_img, cy_img, cam_pos_w=cam_pos_w
        )
        # Exact soft_parcel_env.py success criterion: < 6.0 deg, on belt, stably riding, label visible in main cam!
        success = bool(fin_lbl_angle_deg < 6.0 and final_on_belt and stably_riding and fin_proj["pixel_visible_ok"])
        wall_s = round(time.time() - t_wall0, 2)

        rep_ep = {
            "ep_name": job["ep_name"],
            "pouch_id": job["pouch_id"],
            "asset_split": job["asset_split"],
            "seed": job["seed"],
            "face_init": job["face_init"],
            "gt_stage1": job["gt_stage1"],
            "expert_ok": job["expert_ok"],
            "pred_route": pred_route,
            "pred_stage1": pred_s1,
            "jev_route_correct": (pred_route == "SOFT_PARCEL"),
            "jev_s1_correct": (pred_s1 == job["gt_stage1"]),
            "t_done_s": t_done_s,
            "success": success,
            "final_label_up_angle_deg": round(fin_lbl_angle_deg, 2),
            "final_rms_deform_mm": round(fin_def_mm, 2),
            "max_rms_deform_mm": round(max_rms_deform_mm, 2),
            "final_on_belt": final_on_belt,
            "stably_riding": stably_riding,
            "rel_vel_m_s": round(rel_vel, 4),
            "final_pos_w": np.round(fin_pos, 4).tolist(),
            "final_main_cam_proj": fin_proj,
            "min_belt_clearance_mm": round(min_belt_clr_mm, 2),
            "guard_clamps": guard_clamps,
            "max_joint_vel_rad_s": round(max_joint_vel, 3),
            "policy_queries": len(policy_wall_ms),
            "mean_policy_ms": round(float(np.mean(policy_wall_ms)), 2) if policy_wall_ms else 0.0,
            "jev_events": jev_events,
            "wall_s": wall_s,
        }
        (out / "report.json").write_text(json.dumps(rep_ep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        all_reports.append(rep_ep)
        print(
            f"[{job_idx + 1}/{len(jobs)}] SOFT_PARCEL_EVAL "
            + json.dumps({
                "ep": job["ep_name"], "ok": success, "ang": rep_ep["final_label_up_angle_deg"],
                "belt": final_on_belt, "proj": fin_proj["pixel_visible_ok"],
                "route": pred_route, "s1": f"{pred_s1}/{job['gt_stage1']}",
                "t_done": t_done_s, "clr_mm": rep_ep["min_belt_clearance_mm"], "wall_s": wall_s,
            }, ensure_ascii=False),
            flush=True,
        )

    policy_conn.close()
    if jev_conn is not None:
        jev_conn.close()

    n = len(all_reports)
    n_ok = sum(1 for r in all_reports if r["success"])
    by_branch = {}
    for br in sorted({str(r["gt_stage1"]) for r in all_reports}):
        sub = [r for r in all_reports if str(r["gt_stage1"]) == br]
        by_branch[br] = {"n": len(sub), "success": sum(1 for r in sub if r["success"]), "rate": round(sum(1 for r in sub if r["success"]) / len(sub), 4)}
    summary = {
        "panel_dir": str(args.panel_dir),
        "oracle_jev": bool(args.oracle_jev),
        "exec_steps": args.exec_steps,
        "seam_frames": args.seam_frames,
        "async_delay": args.async_delay,
        "episodes": n,
        "success": n_ok,
        "success_rate": round(n_ok / max(1, n), 4),
        "jev_route_acc": round(sum(1 for r in all_reports if r["jev_route_correct"]) / max(1, n), 4),
        "jev_stage1_acc": round(sum(1 for r in all_reports if r["jev_s1_correct"]) / max(1, n), 4),
        "min_belt_clearance_mm": round(min(r["min_belt_clearance_mm"] for r in all_reports), 2),
        "total_guard_clamps": sum(r["guard_clamps"] for r in all_reports),
        "by_branch": by_branch,
        "episodes_detail": all_reports,
    }
    (args.out_dir / "panel_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("SOFT_PARCEL_PANEL_COMPLETE", json.dumps({k: v for k, v in summary.items() if k != "episodes_detail"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    args = parse_args()
    try:
        with launch_simulation(cfg=PhysicsCfg(), launcher_args=args) as physics_cfg:
            main(args, physics_cfg)
    except Exception as exc:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "error.json").write_text(json.dumps({"error": repr(exc), "traceback": traceback.format_exc()}, indent=2) + "\n")
        raise
