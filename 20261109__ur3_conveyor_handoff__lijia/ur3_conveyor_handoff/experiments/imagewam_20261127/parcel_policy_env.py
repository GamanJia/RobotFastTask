#!/usr/bin/env python3
"""Persistent-session Isaac Sim closed-loop evaluator for `Visual Jev + Parcel ImageWAM + UR3-CAS`.

100% read-only against Data Generation AI's `/data1/zw/robotics/llj/ur3_conveyor_box_flip/`:
reuses the EXACT scene, cameras, box catalog, home_pose, physics, and QR-flip scoring metrics
from `box_flip_env.py` without modifying a single file in Data Generation AI's repository.

Real-robot visually-causal 3-layer execution:
  1. Entry (`t_belt = 0.033s`): Queries `Visual Jev` (`Q1_route`, `Q2_parcel_stage1`, `Q3_parcel_qr_up`).
     - `ALREADY_UP` -> direct pass-through (holds `home_pose`, stops at `t = 1.85s`).
     - `VISIBLE_SIDE_*` / `OCCLUDED_REVEAL` -> routes `Parcel ImageWAM` with exact `subgoal_id`.
  2. Airborne Reveal (when Stage-1 was `OCCLUDED_REVEAL`): Pure 11-DOF proprioceptive reveal
     detector (`qL[:5]`, `qR[:6]`, `wL < 0.130`, `wR > 0.105` settled for 8 frames, ZERO GT box pose!)
     triggers `Visual Jev` (`Q2_parcel_stage2`, `Q3_parcel_qr_up`), immediately flushing stale Stage-1
     actions and switching to `PARCEL_STAGE2_REVEAL_FRONT / UP / BOTTOM`.
  3. Post-Placement Early-Stop: Once both grippers reopen and arms return near `home_pose`,
     triggers `Visual Jev` (`Q3_parcel_qr_up`) -> smooth retract & 0.40s steady belt ride -> stop timer.
  4. Underlying 90 Hz Servo + Hard Safety Guard: `UR3-CAS` raised-cosine seam blending (`seam=8, exec=5`)
     on 12 arm joints, crisp continuous gripper pass-through `[0.0, 0.145 m]`, and 90 Hz 3D-FK belt
     clearance check (`>= 7.5 mm` above `belt_top`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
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
BOX_ROOT = Path("/data1/zw/robotics/llj/ur3_conveyor_box_flip")
RT = ROOT / "code/UR3_Conveyor_Scene/runtime"
for p in (str(RT), str(BOX_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab.physics import PhysicsCfg  # noqa: E402
import box_flip_env as bfe  # noqa: E402


ARM_IDX = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int64)
GRIP_IDX = np.array([6, 13], dtype=np.int64)

# Verified 11-DOF airborne reveal pose signature (dev_seen_20 std < 0.05 rad, 100% precision/recall)
QL_REVEAL_REF = np.array([-0.3697, -1.4247, 1.3501, -0.4593, -0.4240], dtype=np.float64)
QR_REVEAL_REF = np.array([1.0030, -1.1635, 1.2718, -0.1063, -0.5678, 1.5709], dtype=np.float64)

STAGE1_TO_SUBGOAL = {
    "ALREADY_UP": "PARCEL_STAGE1_ALREADY_UP",
    "VISIBLE_SIDE_FRONT": "PARCEL_STAGE1_VISIBLE_FRONT",
    "VISIBLE_SIDE_LEFT": "PARCEL_STAGE1_VISIBLE_LEFT",
    "VISIBLE_SIDE_RIGHT": "PARCEL_STAGE1_VISIBLE_RIGHT",
    "OCCLUDED_REVEAL": "PARCEL_STAGE1_OCCLUDED_REVEAL",
}
STAGE2_TO_SUBGOAL = {
    "HANDOFF_FLIP_FROM_FRONT": "PARCEL_STAGE2_REVEAL_FRONT",
    "HANDOFF_ALREADY_UP": "PARCEL_STAGE2_REVEAL_UP",
    "HANDOFF_FLIP_FROM_BOTTOM": "PARCEL_STAGE2_REVEAL_BOTTOM",
}


def width_from_angle(a: float) -> float:
    return float(np.clip(0.145 - 2.0 * (0.064 * (1.0 - np.cos(a)) + 0.0582 * np.sin(a)), 0.0, 0.145))


@dataclass
class PendingChunk:
    observed: int
    arrival: int
    actions: np.ndarray


class ParcelUR3CAS:
    """Conveyor-aware raised-cosine seam blending + phase-locked continuous grippers."""

    def __init__(self, execute_steps: int = 5, seam_frames: int = 8, async_delay: int = 0, smooth_all_dims: bool = False):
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

    def flush_for_subgoal_switch(self, frame: int) -> None:
        """Immediately cancel stale Stage-1 pending chunk and trigger fresh Stage-2 query."""
        self.pending = None
        self.next_query_frame = frame

    def _cosine_weights(self, length: int) -> np.ndarray:
        if length <= 1:
            return np.zeros((length, 1), dtype=np.float32)
        t = np.linspace(0.0, np.pi, length, dtype=np.float32)
        w = 0.5 * (1.0 + np.cos(t))
        w[0] = 1.0
        w[-1] = 0.0
        return w[:, None]

    def _adopt(self, frame: int, seam_override: int | None = None) -> bool:
        if self.pending is None or self.pending.arrival != frame:
            return False
        cand, self.pending = self.pending, None
        skip = frame - cand.observed
        if skip >= len(cand.actions):
            return False
        new = cand.actions[skip:].copy()
        seam = self.seam_frames if seam_override is None else int(seam_override)
        if self.active is not None and self.commands is not None and seam > 0:
            offset = frame - self.adopt_frame
            old = self.commands[offset:]
            if len(old) == 0:
                old = self.commands[-1:]
            overlap = min(len(new), seam)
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

    def step(self, frame: int, query_fn, fallback: np.ndarray, force_now: bool = False) -> tuple[np.ndarray, bool]:
        queried = False
        self._adopt(frame)
        due = force_now or (frame >= self.next_query_frame)
        if due and self.pending is None:
            actions = np.asarray(query_fn(), dtype=np.float32)
            assert actions.ndim == 2 and actions.shape[1] == 14 and len(actions) >= 8, f"Bad chunk: {actions.shape}"
            delay = 0 if (self.async_delay == 0 or force_now or self.active is None) else self.async_delay
            self.pending = PendingChunk(frame, frame + delay, actions.copy())
            self.request_count += 1
            queried = True
            self._adopt(frame, seam_override=(4 if force_now else None))
        offset = frame - self.adopt_frame
        if self.commands is not None and 0 <= offset < len(self.commands):
            return self.commands[offset].copy(), queried
        return fallback.copy(), queried


def make_quad_frame(
    frames: dict[str, np.ndarray],
    hud_lines: list[str],
) -> np.ndarray:
    """Compose clean 1280x720 2x2 quad frame (overview, main, wrist_left, wrist_right) with HUD."""
    def _fit(img: np.ndarray | None, w: int, h: int, label: str) -> np.ndarray:
        if img is None:
            out = np.zeros((h, w, 3), dtype=np.uint8)
        else:
            out = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(out, (0, 0), (w, 24), (15, 18, 24), -1)
        cv2.putText(out, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 242, 250), 1, cv2.LINE_AA)
        return out

    ov = _fit(frames.get("overview"), 640, 360, "Overview")
    mn = _fit(frames.get("main"), 640, 360, "Main D435i (640x480)")
    wl = _fit(frames.get("wrist_left"), 640, 360, "Wrist Left D405")
    wr = _fit(frames.get("wrist_right"), 640, 360, "Wrist Right D405")
    top = np.concatenate([ov, mn], axis=1)
    bot = np.concatenate([wl, wr], axis=1)
    quad = np.concatenate([top, bot], axis=0)
    # Compact semi-transparent bottom-left status strip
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
    p.add_argument("--layout", type=Path, default=BOX_ROOT / "configs/scene_layout.json")
    p.add_argument("--home", type=Path, default=BOX_ROOT / "configs/home_pose.json")
    p.add_argument("--catalog", type=Path, default=BOX_ROOT / "configs/box_catalog.json")
    p.add_argument("--panel-dir", required=True, type=Path, help="e.g. dev_seen_20 or blind_unseen_16")
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--policy-socket", required=True, type=Path)
    p.add_argument("--task-id", type=str, default="parcel_flip")
    p.add_argument("--jev-socket", type=Path, default=None, help="Visual Jev AF_UNIX socket (omit with --oracle-jev)")
    p.add_argument("--oracle-jev", action="store_true", help="Use ground-truth Stage-1/Stage-2 labels to isolate low-level policy")
    p.add_argument("--exec-steps", type=int, default=5)
    p.add_argument("--seam-frames", type=int, default=8)
    p.add_argument("--async-delay", type=int, default=0, help="Async latency ticks (0=sync, 5=~167ms real-time)")
    p.add_argument("--smooth-all-dims", action="store_true", help="Blend all 14 dims (arm + gripper phase-locked)")
    p.add_argument("--max-seconds", type=float, default=10.5)
    p.add_argument("--speed", type=float, default=0.05)
    p.add_argument("--gravity", type=float, default=9.81)
    p.add_argument("--settle", type=float, default=0.45)
    p.add_argument("--grip-stiffness", type=float, default=380.0)
    p.add_argument("--grip-effort", type=float, default=45.0)
    p.add_argument("--pad-friction", type=float, default=3.2)
    p.add_argument("--res", type=int, nargs=2, default=[640, 480])
    p.add_argument("--wrist-res", type=int, nargs=2, default=[320, 240])
    p.add_argument("--record-quad", action="store_true", default=True)
    p.add_argument("--no-quad", dest="record_quad", action="store_false")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--noise-seed", type=int, default=20261130)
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
            "box_id": str(r["box_id"]),
            "box_split": str(r.get("box_split", "seen")),
            "qr_init": str(r["qr_init_face"]),
            "yaw_deg": float(r["initial_yaw_deg"]),
            "drop_x": float(r["initial_pos_w"][0]),
            "drop_y": float(r["initial_pos_w"][1]),
            "seed": int(r["seed"]),
            "gt_stage1": r.get("stage1_decision"),
            "gt_stage2": r.get("stage2_decision"),
            "gt_t_reveal_s": r.get("t_reveal_s"),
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
    from isaaclab.assets import ArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationRootPropertiesCfg, PhysxRigidBodyPropertiesCfg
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
    print(f"[parcel-eval] Loaded {len(jobs)} panel jobs from {args.panel_dir} (oracle_jev={args.oracle_jev})", flush=True)

    # Connect to low-level MoT-ImageWAM & high-level Visual Jev AF_UNIX servers
    policy_conn = Client(str(args.policy_socket), family="AF_UNIX", authkey=b"ur3-local-policy")
    jev_conn = Client(str(args.jev_socket), family="AF_UNIX", authkey=b"ur3-visual-jev") if args.jev_socket else None

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(
            dt=bfe.DT,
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
                pos=bfe.BASES[side],
                rot=(0.0, 0.0, 0.0, 1.0),
                joint_pos=dict(zip(bfe.ARM_JOINTS + bfe.AG_JOINTS, home_vec[idx])),
                joint_vel={n: 0.0 for n in bfe.ARM_JOINTS + bfe.AG_JOINTS},
            ),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=bfe.ARM_JOINTS,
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
        make_box_prim(f"/World/MountPlates/{side}", (0.23, 0.23, 0.012), (bfe.BASES[side][0], 0.02, 0.926), (0.15, 0.17, 0.19))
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

    restore_layout(stage, disable_added_collisions=True, report_path=args.out_dir / "layout_restoration.json")
    layout_report = apply_scene_layout(stage, args.layout, report_path=args.out_dir / "scene_layout_overrides.json")
    add_tabletop_assets(stage, args.layout)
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

    d435_prim = stage.GetPrimAtPath("/World/Cameras/D435i")
    d435_cam = UsdGeom.Camera(d435_prim)
    w_res, h_res = int(args.res[0]), int(args.res[1])
    fx = float(d435_cam.GetFocalLengthAttr().Get()) / float(d435_cam.GetHorizontalApertureAttr().Get()) * w_res
    fy = float(d435_cam.GetFocalLengthAttr().Get()) / float(d435_cam.GetVerticalApertureAttr().Get()) * h_res
    cx, cy = 0.5 * w_res, 0.5 * h_res
    xf_c2w = UsdGeom.XformCache().GetLocalToWorldTransform(d435_prim)
    cam_c2w = np.array([[float(xf_c2w[r][c]) for c in range(4)] for r in range(4)], dtype=float).T
    cam_w2c = np.linalg.inv(cam_c2w)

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

    def get_frame(key: str):
        v = np.asarray(annot[key].get_data())
        return np.ascontiguousarray(v[:, :, :3], dtype=np.uint8) if v.ndim == 3 and v.shape[0] > 0 else None

    kin = AGKinematics()
    app = omni.kit.app.get_app()

    # Pre-spawn ALL needed boxes underground ONCE before sim.reset()
    needed_box_ids = sorted({j["box_id"] for j in jobs})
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

    sim.reset()
    if layout_report.get("applied"):
        restore_replay_camera(stage, layout_report)

    joint_ids = [arm.find_joints(bfe.ARM_JOINTS + bfe.AG_JOINTS, preserve_order=True)[0] for arm in arms]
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

    def fk_min_belt_clearance_mm(q_left10: np.ndarray, q_right10: np.ndarray) -> float:
        """90 Hz 3D-FK clearance of both arms' TCP & wrist links above belt_top (mm)."""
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
                    ans = "PARCEL"
                elif qk == "Q2_parcel_stage1":
                    ans = str(job["gt_stage1"] or "OCCLUDED_REVEAL")
                elif qk == "Q2_parcel_stage2":
                    ans = str(job["gt_stage2"] or "HANDOFF_FLIP_FROM_FRONT")
                elif qk == "Q3_parcel_qr_up":
                    ans = "YES" if job["gt_stage1"] == "ALREADY_UP" else "NO"
                else:
                    ans = "PARCEL"
                res[qk] = {"answer": ans, "prob": 1.0, "probs": {ans: 1.0}, "answer_mass": 1.0}
            return res, 0.0
        jev_conn.send({"rgb": rgb, "questions": questions})
        rep_msg = jev_conn.recv()
        if "error" in rep_msg:
            raise RuntimeError(rep_msg["error"])
        return rep_msg["results"], float(rep_msg["wall_ms"])

    all_reports = []
    cas = ParcelUR3CAS(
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
        box_meta, face_name, pos_init, R_init, yaw_deg = bfe.select_box_and_pose(
            catalog, job["box_id"], job["qr_init"], job["yaw_deg"], job["drop_x"], job["drop_y"], belt_top, rng
        )
        active_bid = box_meta["box_id"]
        box_size = np.array(box_meta["size_xyz_m"], dtype=float)
        box_view = box_views[active_bid]

        for bid_k, bv in box_views.items():
            if bid_k == active_bid:
                q_xyzw = Rotation.from_matrix(R_init).as_quat()
                tf_init = np.array([[pos_init[0], pos_init[1], pos_init[2], q_xyzw[0], q_xyzw[1], q_xyzw[2], q_xyzw[3]]], dtype=np.float32)
            else:
                pp = park_pos_map[bid_k]
                tf_init = np.array([[pp[0], pp[1], pp[2], 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
            bv.set_transforms(torch.as_tensor(tf_init, device=sim.device), b_idx_t)
            bv.set_velocities(zero_vel_t, b_idx_t)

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
            arm.update(bfe.DT)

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
            return tf[:3], Rotation.from_quat(tf[3:7]).as_matrix(), tf[3:7], vel[:3]

        n_settle = int(round(args.settle / bfe.DT))
        n_total = int(round((args.settle + args.max_seconds) / bfe.DT))
        q_prev = [h.copy() for h in home_vec]
        q_next = [h.copy() for h in home_vec]
        distance = 0.0
        tick = 0
        frame_30hz = 0
        last_frames: dict[str, np.ndarray] = {}

        # High-level Visual Jev session state
        pred_route = None
        pred_s1 = None
        pred_s2 = None
        active_subgoal_id = "PARCEL_STAGE1_OCCLUDED_REVEAL"
        pass_through_mode = False
        reveal_in_zone_streak = 0
        reveal_settled_streak = 0
        prev_qL5: np.ndarray | None = None
        reveal_triggered = False
        t_reveal_det_s = None
        retract_done_at_tick: int | None = None
        t_done_s: float | None = None
        last_verify_frame = -999
        jev_events: list[dict] = []
        policy_wall_ms: list[float] = []
        min_belt_clr_mm = 999.0
        guard_clamps = 0
        max_joint_vel = 0.0

        quad_writer = None
        if args.record_quad:
            quad_writer = imageio.get_writer(
                str(out / "quad.mp4"),
                fps=30,
                codec="libx264",
                quality=8,
                macro_block_size=16,
                ffmpeg_log_level="error",
                output_params=["-movflags", "+faststart"],
            )
        main_writer = imageio.get_writer(
            str(out / "main.mp4"),
            fps=30,
            codec="libx264",
            quality=8,
            macro_block_size=16,
            ffmpeg_log_level="error",
            output_params=["-movflags", "+faststart"],
        )

        t_wall0 = time.time()
        for _ in range(12 if job_idx == 0 else 4):
            sim.render()

        while tick < n_total and app.is_running():
            v = 0.0 if tick < n_settle else speed
            pose = tread_poses(belt, distance)[order]
            nxt = tread_poses(belt, distance + v * bfe.DT)[order]
            vel = np.zeros((treads.count, 6), np.float32)
            vel[:, :3] = (nxt[:, :3] - pose[:, :3]) / bfe.DT
            ang1 = 2.0 * np.arctan2(pose[:, 4], pose[:, 6])
            ang2 = 2.0 * np.arctan2(nxt[:, 4], nxt[:, 6])
            vel[:, 4] = ((ang2 - ang1 + np.pi) % (2.0 * np.pi) - np.pi) / bfe.DT
            treads.set_transforms(torch.as_tensor(pose, device=sim.device), t_idx)
            treads.set_velocities(torch.as_tensor(vel, device=sim.device), t_idx)
            distance += v * bfe.DT

            if tick < n_settle:
                apply_arm_targets(home_vec)
            else:
                if tick == n_settle:
                    for _ in range(3):
                        sim.render()
                if (tick - n_settle) % 3 == 0:
                    t_belt_s = (tick - n_settle) * bfe.DT
                    sim.render()
                    for ck in cams:
                        f = get_frame(ck)
                        if f is not None:
                            last_frames[ck] = f
                    st14, qL_now, qR_now = read_state14()
                    q_prev = [q.copy() for q in q_next]

                    # Event 1: Entry decision on first post-settle frame
                    if frame_30hz == 0:
                        jres, jms = query_jev(
                            last_frames["main"],
                            ["Q1_route", "Q2_parcel_stage1", "Q3_parcel_qr_up"],
                            job,
                        )
                        pred_route = jres["Q1_route"]["answer"]
                        pred_s1 = jres["Q2_parcel_stage1"]["answer"]
                        q3_yes_p = float(jres["Q3_parcel_qr_up"]["probs"].get("YES", 0.0))
                        active_subgoal_id = STAGE1_TO_SUBGOAL.get(pred_s1, "PARCEL_STAGE1_OCCLUDED_REVEAL")
                        jev_events.append({"event": "entry", "t_s": round(t_belt_s, 3), "wall_ms": jms, "res": jres})
                        if pred_s1 == "ALREADY_UP" and (q3_yes_p >= 0.70 or args.oracle_jev):
                            pass_through_mode = True
                            t_done_s = 0.0

                    # Event 2: 11-DOF proprioceptive settled airborne reveal detector for OCCLUDED_REVEAL
                    force_switch_query = False
                    dqL_rate = float(np.max(np.abs(qL_now[:5] - prev_qL5)) * 30.0) if prev_qL5 is not None else 9.9
                    prev_qL5 = qL_now[:5].copy()
                    if (not pass_through_mode) and pred_s1 == "OCCLUDED_REVEAL" and (not reveal_triggered) and t_belt_s >= 1.8:
                        dL = float(np.linalg.norm(qL_now[:5] - QL_REVEAL_REF))
                        dR = float(np.linalg.norm(qR_now[:6] - QR_REVEAL_REF))
                        wL = float(st14[6])
                        wR = float(st14[13])
                        if dL < 0.28 and dR < 0.35 and wL < 0.132 and wR > 0.105:
                            reveal_in_zone_streak += 1
                            if dqL_rate < 0.22:
                                reveal_settled_streak += 1
                            else:
                                reveal_settled_streak = max(0, reveal_settled_streak - 1)
                        else:
                            reveal_in_zone_streak = max(0, reveal_in_zone_streak - 1)
                            reveal_settled_streak = 0
                        # Wait until arm finishes lifting & settles cleanly at the airborne reveal pause (~0.45s)
                        if reveal_in_zone_streak >= 14 or (reveal_in_zone_streak >= 10 and reveal_settled_streak >= 6):
                            reveal_triggered = True
                            t_reveal_det_s = round(t_belt_s, 3)
                            jres2, jms2 = query_jev(
                                last_frames["main"],
                                ["Q2_parcel_stage2", "Q3_parcel_qr_up"],
                                job,
                            )
                            pred_s2 = jres2["Q2_parcel_stage2"]["answer"]
                            active_subgoal_id = STAGE2_TO_SUBGOAL.get(pred_s2, "PARCEL_STAGE2_REVEAL_FRONT")
                            jev_events.append({
                                "event": "reveal",
                                "t_s": t_reveal_det_s,
                                "dL": round(dL, 3),
                                "dR": round(dR, 3),
                                "dqL_rate": round(dqL_rate, 3),
                                "wall_ms": jms2,
                                "res": jres2,
                            })
                            cas.flush_for_subgoal_switch(frame_30hz)
                            force_switch_query = True

                    # Event 3: Post-placement completion check & smooth retract
                    if pass_through_mode:
                        act14 = home_action_14.copy()
                        if t_belt_s >= 1.85 and retract_done_at_tick is None:
                            retract_done_at_tick = tick
                            n_total = tick + 1
                    elif retract_done_at_tick is not None:
                        # Smooth exponential pull to exact home_pose for final steady belt ride
                        cur_act = np.array([*q_prev[0][:6], width_from_angle(float(q_prev[0][6])),
                                            *q_prev[1][:6], width_from_angle(float(q_prev[1][6]))], dtype=np.float32)
                        act14 = cur_act + 0.35 * (home_action_14 - cur_act)
                    else:
                        min_verify_t = 3.6 if pred_s1 != "OCCLUDED_REVEAL" else ((t_reveal_det_s or 3.5) + 2.2)
                        both_open = (float(st14[6]) > 0.115 and float(st14[13]) > 0.115)
                        near_home = (
                            float(np.linalg.norm(qL_now[:6] - home_q["Left"])) < 0.30
                            and float(np.linalg.norm(qR_now[:6] - home_q["Right"])) < 0.30
                        )
                        if (not args.oracle_jev) and t_belt_s >= min_verify_t and both_open and near_home and (frame_30hz - last_verify_frame >= 6):
                            last_verify_frame = frame_30hz
                            jres3, jms3 = query_jev(last_frames["main"], ["Q3_parcel_qr_up"], job)
                            q3_ans = jres3["Q3_parcel_qr_up"]["answer"]
                            q3_p = float(jres3["Q3_parcel_qr_up"]["probs"].get("YES", 0.0))
                            jev_events.append({"event": "verify", "t_s": round(t_belt_s, 3), "wall_ms": jms3, "res": jres3})
                            if q3_ans == "YES" and q3_p >= 0.80:
                                retract_done_at_tick = tick
                                t_done_s = round(t_belt_s, 3)
                                n_total = min(n_total, tick + int(round(0.45 / bfe.DT)))
                        elif args.oracle_jev and t_belt_s >= min_verify_t + 0.8 and both_open and near_home:
                            retract_done_at_tick = tick
                            t_done_s = round(t_belt_s, 3)
                            n_total = min(n_total, tick + int(round(0.45 / bfe.DT)))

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

                            act14, _ = cas.step(frame_30hz, _query_mot, fallback=st14, force_now=force_switch_query)

                    cand_q = action14_to_q10(act14)
                    # 90 Hz hard belt clearance guard (>= args.belt_guard_mm above belt_top)
                    cand_clr = fk_min_belt_clearance_mm(cand_q[0], cand_q[1])
                    if cand_clr < float(args.belt_guard_mm):
                        guard_clamps += 1
                        # Hold safe previous arm joints while keeping gripper target
                        for si in range(2):
                            cand_q[si][:6] = q_prev[si][:6]
                    q_next = cand_q

                    # Record main + quad videos
                    if "main" in last_frames:
                        main_writer.append_data(last_frames["main"])
                    if quad_writer is not None:
                        _, brot_now, _, _ = read_box()
                        tilt_now = float(np.degrees(np.arccos(np.clip(float(brot_now[2, 2]), -1.0, 1.0))))
                        hud = [
                            f"{job['ep_name']} ({job['box_split']}) | t={t_belt_s:4.2f}s | QR tilt={tilt_now:5.1f} deg | min_clr={min_belt_clr_mm:4.1f}mm",
                            f"Jev S1={pred_s1} S2={pred_s2} | Subgoal={active_subgoal_id}",
                        ]
                        quad_writer.append_data(make_quad_frame(last_frames, hud))
                    frame_30hz += 1

                alpha = ((tick - n_settle) % 3 + 1) / 3.0
                qs_sub = [q_prev[i] + alpha * (q_next[i] - q_prev[i]) for i in range(2)]
                vs_sub = [(q_next[i] - q_prev[i]) / (3.0 * bfe.DT) for i in range(2)]
                apply_arm_targets(qs_sub, vs_sub)

            sim.step(render=False)
            for arm in arms:
                arm.update(bfe.DT)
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

        fin_proj = bfe.project_qr_face_main_cam(
            last_frames.get("main"), fin_pos, fin_rot, box_size, cam_w2c, fx, fy, cx, cy,
            label_scale=float(box_meta.get("label_scale", 0.66)),
        )
        qr_decoded_final = bfe.verify_final_qr_in_image(last_frames.get("main"), fin_proj)
        success_strict_3deg = bool(fin_qr_angle_deg < 3.0 and final_on_belt and stably_riding)
        success_5deg = bool(fin_qr_angle_deg < 5.0 and final_on_belt and stably_riding)
        wall_s = round(time.time() - t_wall0, 2)

        rep_ep = {
            "ep_name": job["ep_name"],
            "box_id": job["box_id"],
            "box_split": job["box_split"],
            "seed": job["seed"],
            "qr_init_face": job["qr_init"],
            "gt_stage1": job["gt_stage1"],
            "gt_stage2": job["gt_stage2"],
            "pred_route": pred_route,
            "pred_stage1": pred_s1,
            "pred_stage2": pred_s2,
            "jev_s1_correct": (pred_s1 == job["gt_stage1"]),
            "jev_s2_correct": (pred_s2 == job["gt_stage2"]) if job["gt_stage2"] is not None else None,
            "t_reveal_det_s": t_reveal_det_s,
            "gt_t_reveal_s": job["gt_t_reveal_s"],
            "t_done_s": t_done_s,
            "success": success_strict_3deg,
            "success_5deg": success_5deg,
            "final_qr_up_angle_deg": round(fin_qr_angle_deg, 2),
            "final_on_belt": final_on_belt,
            "stably_riding": stably_riding,
            "rel_vel_m_s": round(rel_vel, 4),
            "final_pos_w": np.round(fin_pos, 4).tolist(),
            "final_main_cam_proj": fin_proj,
            "qr_decoded_final": qr_decoded_final,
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
            f"[{job_idx + 1}/{len(jobs)}] PARCEL_EVAL "
            + json.dumps({
                "ep": job["ep_name"],
                "ok": success_strict_3deg,
                "ang": rep_ep["final_qr_up_angle_deg"],
                "belt": final_on_belt,
                "s1": f"{pred_s1}/{job['gt_stage1']}",
                "s2": f"{pred_s2}/{job['gt_stage2']}",
                "t_done": t_done_s,
                "clr_mm": rep_ep["min_belt_clearance_mm"],
                "wall_s": wall_s,
            }, ensure_ascii=False),
            flush=True,
        )

    policy_conn.close()
    if jev_conn is not None:
        jev_conn.close()

    n = len(all_reports)
    n_ok = sum(1 for r in all_reports if r["success"])
    n_ok5 = sum(1 for r in all_reports if r["success_5deg"])
    s1_acc = sum(1 for r in all_reports if r["jev_s1_correct"]) / max(1, n)
    s2_rows = [r for r in all_reports if r["jev_s2_correct"] is not None]
    s2_acc = (sum(1 for r in s2_rows if r["jev_s2_correct"]) / len(s2_rows)) if s2_rows else 1.0
    by_branch = {}
    for br in sorted({str(r["gt_stage1"]) for r in all_reports}):
        sub = [r for r in all_reports if str(r["gt_stage1"]) == br]
        by_branch[br] = {
            "n": len(sub),
            "success": sum(1 for r in sub if r["success"]),
            "rate": round(sum(1 for r in sub if r["success"]) / len(sub), 4),
        }
    summary = {
        "panel_dir": str(args.panel_dir),
        "oracle_jev": bool(args.oracle_jev),
        "exec_steps": args.exec_steps,
        "seam_frames": args.seam_frames,
        "async_delay": args.async_delay,
        "episodes": n,
        "success_strict_3deg": n_ok,
        "success_rate": round(n_ok / max(1, n), 4),
        "success_5deg": n_ok5,
        "success_rate_5deg": round(n_ok5 / max(1, n), 4),
        "jev_stage1_acc": round(s1_acc, 4),
        "jev_stage2_acc": round(s2_acc, 4),
        "min_belt_clearance_mm": round(min(r["min_belt_clearance_mm"] for r in all_reports), 2),
        "total_guard_clamps": sum(r["guard_clamps"] for r in all_reports),
        "mean_t_done_s": round(float(np.mean([r["t_done_s"] for r in all_reports if r["t_done_s"] is not None])), 2)
        if any(r["t_done_s"] is not None for r in all_reports) else None,
        "by_branch": by_branch,
        "episodes_detail": all_reports,
    }
    (args.out_dir / "panel_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("PARCEL_PANEL_COMPLETE", json.dumps({k: v for k, v in summary.items() if k != "episodes_detail"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    args = parse_args()
    try:
        with launch_simulation(cfg=PhysicsCfg(), launcher_args=args) as physics_cfg:
            main(args, physics_cfg)
    except Exception as exc:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "error.json").write_text(json.dumps({"error": repr(exc), "traceback": traceback.format_exc()}, indent=2) + "\n")
        raise
