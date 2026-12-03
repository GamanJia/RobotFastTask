"""Measured full-pose UR3 replay of an immutable restored SO101 episode.

No teacher simulation, physical robot connection, automatic retiming, or
point-only IK fallback is used. Explicit --tcp-calibration matches geometric
finger-front references and verifies the exact old-TCP targets independently.
Explicit --time-scale changes only
playback timing, with joint-space interpolation between original waypoints.
Cloth retains its original rest
shape and measured initial positions/velocities. Tracking and task success are
measured independently; reaching the end does not imply a perfect replay.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from gripper_release_delay import GripperReleaseDelay
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.physics import PhysicsCfg

ROOT = Path(__file__).resolve().parent
SOURCE_DEFAULT = ROOT / 'restored-teacher61-20261018/trial-seed2'
TRAJECTORY_DEFAULT = ROOT / 'restored-ur3-replay-20261018/retarget/ur3_retargeted_trajectory.npz'
TABLE_Z = .92
XY_SHIFT = np.array([.027, .35, 0.])
ARM_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']
AG_JOINTS = ['left_main_joint', 'left_tip_joint', 'right_main_joint', 'right_tip_joint']


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def interpolate_joint_target(previous, waypoint, substep, time_scale):
    """Joint-space target; return the unchanged source target at each boundary."""
    if not 1 <= substep <= time_scale or time_scale < 1:
        raise ValueError('Expected a substep in [1, time_scale]')
    if substep == time_scale:
        return waypoint
    return previous + (waypoint-previous) * (substep/time_scale)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, conflict_handler='resolve')
    p.add_argument('--physics', default='isaacsim_physx')
    p.add_argument('--source', type=Path, default=SOURCE_DEFAULT)
    p.add_argument('--trajectory', type=Path, default=TRAJECTORY_DEFAULT)
    p.add_argument('--tcp-calibration', type=Path, default=None,
                   help='Explicit verified finger-front calibration; absent preserves original TCP matching')
    p.add_argument('--output', type=Path, default=ROOT / 'restored-ur3-replay-20261018/student')
    p.add_argument('--validate-only', action='store_true')
    p.add_argument('--live', action='store_true',
                   help='Show interactive pause/resume controls and keep the scene open after physical replay')
    p.add_argument('--loop', action='store_true',
                   help='Continuously repeat live replay, restoring robot and cloth initial states each round; record the first round only')
    p.add_argument('--scene-additions', type=Path, default=None,
                   help='Explicit JSON config for additional tabletop assets')
    p.add_argument('--start-paused', action='store_true',
                   help='Prepare the live scene and wait for Pause / Resume before any recorded motion')
    p.add_argument('--conveyor-speed', type=float, default=None,
                   help='Transport cloth on the conveyor in +X at this speed; hold both robots at their initial pose')
    p.add_argument('--transport-seconds', type=float, default=10., help='Duration for a finite conveyor validation')
    p.add_argument('--steps', type=int, default=0, help='0 replays all source transitions; otherwise a diagnostic prefix')
    p.add_argument('--time-scale', type=int, default=1,
                   help='Explicit integer playback slowdown; interpolate full joint targets over this many 90Hz physics ticks per original waypoint')
    p.add_argument('--cloth-restore-mode', choices=('direct', 'source-warmup'), default='direct',
                   help='Direct cold restore, or reproduce source cloth fall for 40 steps before exact measured-state correction')
    p.add_argument('--velocity-feedforward', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--gripper-release-delay-s', type=float, default=.3,
                   help='Extra grip hold in physical simulation seconds; delay opening only. Set 0 for the original timing.')
    p.add_argument('--stiffness-scale', type=float, default=1.)
    p.add_argument('--damping-scale', type=float, default=1.)
    p.add_argument('--arm-stiffness-scale', type=float, default=None,
                   help='Override stiffness scaling for UR3 joints only; leaves AG gains unchanged')
    p.add_argument('--arm-damping-scale', type=float, default=None,
                   help='Override damping scaling for UR3 joints only; leaves AG gains unchanged')
    p.add_argument('--initial-joint-velocity', choices=('trajectory', 'zero'), default='zero')
    add_launcher_args(p)
    p.add_argument('--headless', action='store_true', help='Run without a local window; GUI is the portable default.')
    a = p.parse_args()
    # Portable export: show the local window unless --headless is explicit.
    a.enable_cameras, a.require_kit = True, True
    if a.loop and ((not a.live and a.conveyor_speed is None) or a.validate_only):
        p.error('--loop requires --live or conveyor mode and cannot be combined with --validate-only')
    if a.start_paused and not a.live:
        p.error('--start-paused requires --live')
    if a.conveyor_speed is not None and (a.scene_additions is None or not np.isfinite(a.conveyor_speed) or a.conveyor_speed<0):
        p.error('--conveyor-speed requires --scene-additions and a nonnegative finite speed')
    if not np.isfinite(a.transport_seconds) or a.transport_seconds<=0:
        p.error('--transport-seconds must be finite and positive')
    if a.conveyor_speed is not None and (a.cloth_restore_mode!='direct' or a.validate_only):
        p.error('Conveyor mode requires direct cloth placement and cannot use --validate-only')
    if not (np.isfinite(a.stiffness_scale) and np.isfinite(a.damping_scale) and a.stiffness_scale > 0 and a.damping_scale > 0):
        p.error('gain scales must be finite and positive')
    for key in ('arm_stiffness_scale', 'arm_damping_scale'):
        value = getattr(a, key)
        if value is not None and not (np.isfinite(value) and value > 0):
            p.error('arm gain scales must be finite and positive')
    if a.steps < 0:
        p.error('--steps cannot be negative')
    if a.time_scale < 1:
        p.error('--time-scale must be a positive integer')
    if not np.isfinite(a.gripper_release_delay_s) or a.gripper_release_delay_s < 0:
        p.error('--gripper-release-delay-s must be finite and nonnegative')
    return a


def load_recording(args):
    source = np.load(args.source / 'teacher_trajectory.npz')
    ik = np.load(args.trajectory)
    initial = np.load(args.source / 'initial_cloth_state.npz')
    meta = json.loads((args.source / 'meta.json').read_text())
    target = np.asarray(source['tcp_measured_table'], dtype=float).copy()
    target[..., :3, 3] += XY_SHIFT
    calibration = None
    if args.tcp_calibration is not None:
        from fingertip_replay_contract import load_calibration
        calibration = load_calibration(args.tcp_calibration, args.source/'teacher_trajectory.npz')
        target = calibration['target_ag_original_tcp_table'].copy()
    times = np.asarray(source['time_s'], dtype=float)
    widths = np.asarray(source['opening_width_m'], dtype=float)
    actions = np.asarray(ik['actions'], dtype=float)
    count = len(times)
    if count < 2 or actions.shape != (count, 14) or target.shape != (count, 2, 4, 4):
        raise ValueError('Teacher and IK trajectory shapes differ or contain fewer than two frames')
    if not np.isfinite(actions).all() or not np.asarray(ik['success_mask']).all():
        raise RuntimeError('Full-pose IK rejected at least one frame; no relaxed/prefix replay is silently substituted')
    if abs(times[0]) > 1e-9 or not np.allclose(np.diff(times), 1/90., atol=1e-8):
        raise ValueError('Expected explicit source step0 and original 90Hz timestamps')
    if not np.allclose(ik['target_tcp_table'], target, rtol=0, atol=1e-8):
        raise ValueError('IK target frame mismatch: expected explicitly verified TCP mapping')
    if calibration is not None:
        if not np.allclose(actions[:, [6, 13]], calibration['command_width_m'], rtol=0, atol=1e-8):
            raise ValueError('IK gripper commands differ from calibrated finger geometry')
    if not np.allclose(ik['opening_width_m'], widths, atol=1e-8):
        raise ValueError('IK did not preserve recorded physical gripper opening')
    if not np.allclose(ik['timestamp'], times, atol=1e-8):
        raise ValueError('IK timestamps differ from teacher; no hidden retiming allowed')
    pos = np.asarray(initial['positions_table_m'], dtype=np.float32) + XY_SHIFT + [0, 0, TABLE_Z]
    vel = np.asarray(initial['velocities_table_m_s'], dtype=np.float32)
    state = np.c_[pos, vel].astype(np.float32)
    if state.shape != (14544, 6) or not np.isfinite(state).all():
        raise ValueError('Expected the source complete finite 14544-node position/velocity state')
    return source, initial, meta, target, widths, times, actions, state, calibration


def main(args, physics_cfg):
    import torch
    import warp as wp
    import carb
    import imageio.v2 as imageio
    import omni.physx
    import omni.replicator.core as rep
    import isaaclab.sim as sim_utils
    from isaaclab.assets import ArticulationCfg, DeformableObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab_physx.sim.schemas import (PhysxArticulationRootPropertiesCfg,
        PhysxRigidBodyPropertiesCfg, PhysxDeformableBodyPropertiesCfg)
    from isaaclab_physx.sim.spawners.materials import PhysxSurfaceDeformableBodyMaterialCfg
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, PhysxSchema, Vt
    from ag_trajectory_retarget import PoseRetargeter, command_width_to_angle
    from restored_teacher_success import evaluate_top_long

    args.output.mkdir(parents=True, exist_ok=True)
    source, initial, teacher_meta, targets, widths, times, actions, wanted_cloth, calibration = load_recording(args)
    conveyor_placement = None
    conveyor_cloth_shift = np.zeros(3)
    if args.conveyor_speed is not None:
        from conveyor_transport import place_cloth
        wanted_cloth, conveyor_cloth_shift, conveyor_placement = place_cloth(wanted_cloth, args.scene_additions)
    dt = 1 / 90.
    count = len(times) if args.steps == 0 else min(len(times), args.steps + 1)
    model = PoseRetargeter()
    finger_geometry = None
    front_targets = None
    if calibration is not None:
        from ag_fingertip_geometry import AGFingerGeometry
        finger_geometry = AGFingerGeometry(model=model.model)
        front_targets = calibration['target_front_tcp_table']
    actual_ik = np.stack([model.forward_actions(action) for action in actions])
    ik_position_error = np.linalg.norm(actual_ik[..., :3, 3]-targets[..., :3, 3], axis=-1)
    ik_rotation_error = Rotation.from_matrix((actual_ik[..., :3, :3] @ targets[..., :3, :3].swapaxes(-1, -2)).reshape(-1, 3, 3)).magnitude().reshape(-1, 2)
    if ik_position_error.max() > .001 or ik_rotation_error.max() > .01:
        raise RuntimeError('Independent FK rejects stored full-pose IK trajectory')
    if calibration is not None:
        ik_front = actual_ik.copy()
        ik_front[..., :3, 3] += actual_ik[..., :3, 2]*calibration['dAG_m'][..., None]
        if np.max(np.linalg.norm(ik_front[..., :3, 3]-front_targets[..., :3, 3], axis=-1)) > .001:
            raise RuntimeError('Independent FK rejects calibrated finger-front trajectory')
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=dt, device=args.device,
        physics=physics_cfg, render_interval=1, gravity=(0., 0., -19.62)))
    stage = sim.stage
    PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(sim.cfg.physics_prim_path)).CreateGpuMaxDeformableSurfaceContactsAttr(4 * 1048576)
    def box(path, size, position, color):
        cfg = sim_utils.CuboidCfg(size=tuple(size), collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(color), roughness=.5))
        cfg.func(path, cfg, translation=tuple(position))
    box('/World/Ground', (10, 10, .05), (0, 0, -.025), (.22, .24, .26))
    box('/World/Table/Top', (1.4, 1.05, .035), (0, .35, .9025), (.10, .11, .12))
    for i, x in enumerate((-.62, .62)):
        for j, y in enumerate((-.095, .795)):
            box(f'/World/Table/Leg{i}{j}', (.045, .045, .885), (x, y, .4425), (.48, .50, .52))
    light = sim_utils.DomeLightCfg(intensity=1200, color=(.75, .75, .75))
    light.func('/World/Light', light)
    arms, joint_ids = [], []
    arm_stiffness_scale = args.stiffness_scale if args.arm_stiffness_scale is None else args.arm_stiffness_scale
    arm_damping_scale = args.damping_scale if args.arm_damping_scale is None else args.arm_damping_scale
    def expanded(action):
        result = []
        for one in np.asarray(action).reshape(2, 7):
            angle = command_width_to_angle(float(one[6]))
            result.append([*one[:6], angle, -angle, -angle, angle])
        return np.asarray(result, dtype=np.float32)
    expanded_actions = np.stack([expanded(action) for action in actions])
    command_joint_velocities = (np.gradient(expanded_actions.astype(np.float64), times,
        axis=0, edge_order=1) / args.time_scale).astype(np.float32)
    segment_joint_velocities = (np.diff(expanded_actions.astype(np.float64), axis=0)
        / (np.diff(times) * args.time_scale)[:, None, None]).astype(np.float32)
    initial_joint_positions = expanded_actions[0]
    release_filter = GripperReleaseDelay(initial_joint_positions, dt, args.gripper_release_delay_s)
    initial_joint_velocities = ((expanded(actions[1])-initial_joint_positions)/(dt * args.time_scale)
                               if args.initial_joint_velocity == 'trajectory' else np.zeros((2, 10), np.float32))
    spawn_joint_velocities = (np.zeros_like(initial_joint_velocities)
                              if args.cloth_restore_mode == 'source-warmup' else initial_joint_velocities)
    for index, (side, x) in enumerate(zip(('Left', 'Right'), (-.36, .36))):
        cfg = ArticulationCfg(prim_path=f'/World/Robots/{side}',
            spawn=sim_utils.UsdFileCfg(usd_path=str(ROOT / 'assets/ur3_ag105145.usdc'),
                rigid_props=PhysxRigidBodyPropertiesCfg(disable_gravity=False),
                articulation_props=PhysxArticulationRootPropertiesCfg(enabled_self_collisions=True,
                    solver_position_iteration_count=16, solver_velocity_iteration_count=16, fix_root_link=True)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(x, .02, .932), rot=(0., 0., 0., 1.),
                joint_pos=dict(zip(ARM_JOINTS+AG_JOINTS, initial_joint_positions[index])),
                joint_vel=dict(zip(ARM_JOINTS+AG_JOINTS, spawn_joint_velocities[index]))),
            actuators={
                'arm': ImplicitActuatorCfg(joint_names_expr=ARM_JOINTS,
                    joint_effort_limit={'shoulder.*|elbow_joint':56., 'wrist.*':12.}, joint_velocity_limit=3.15,
                    stiffness={'shoulder.*|elbow_joint':2000.*arm_stiffness_scale, 'wrist.*':500.*arm_stiffness_scale},
                    damping={'shoulder.*|elbow_joint':100.*arm_damping_scale, 'wrist.*':30.*arm_damping_scale}),
                'gripper': ImplicitActuatorCfg(joint_names_expr=AG_JOINTS,
                    joint_effort_limit=6., joint_velocity_limit=1.5, stiffness=50.*args.stiffness_scale, damping=3.*args.damping_scale)})
        arms.append(cfg.class_type(cfg))
        box(f'/World/MountPlates/{side}', (.23, .23, .012), (x, .02, .926), (.15, .17, .19))

    source_table_z = float(teacher_meta['tabletop_z_m'])
    translation_world = XY_SHIFT + [0, 0, TABLE_Z-source_table_z]
    pre_actor_cloth_state = wanted_cloth
    if args.cloth_restore_mode == 'source-warmup':
        reset_recording = np.load(args.source / 'reset_cloth_state.npz')
        pre_actor_cloth_state = np.asarray(reset_recording['nodal_state_world'], dtype=np.float32).copy()
        if pre_actor_cloth_state.shape != wanted_cloth.shape or not np.isfinite(pre_actor_cloth_state).all():
            raise ValueError('Source reset cloth must contain the complete finite node position/velocity state')
        if not np.array_equal(reset_recording['triangle_indices'], initial['triangle_indices']):
            raise ValueError('Source reset and measured initial cloth triangle indexing differ')
        pre_actor_cloth_state[:, :3] += translation_world
        if int(teacher_meta['preparation_physics_steps']) != 40 or not np.isclose(teacher_meta['dt_s'], dt):
            raise ValueError('Source-warmup mode expects original 40-step preparation at 90Hz')
    cloth_root_position = np.asarray(initial['reset_position_world_m']) + translation_world + conveyor_cloth_shift
    cloth_root_rotation = np.asarray(initial['reset_quaternion_xyzw'])
    asset = Path(teacher_meta['surface_garment_asset'])
    if not asset.is_absolute():
        asset = ROOT / asset
    surface_material = teacher_meta['surface_physics_material']
    cloth_cfg = DeformableObjectCfg(prim_path='/World/Garment',
        init_state=DeformableObjectCfg.InitialStateCfg(pos=tuple(cloth_root_position), rot=tuple(cloth_root_rotation)),
        spawn=sim_utils.UsdFileCfg(usd_path=str(asset),
            deformable_props=PhysxDeformableBodyPropertiesCfg(solver_position_iteration_count=32,
                self_collision=True, linear_damping=.1, max_linear_velocity=-1., collision_iteration_multiplier=2.),
            physics_material=PhysxSurfaceDeformableBodyMaterialCfg(**surface_material)))
    garment = cloth_cfg.class_type(cloth_cfg)
    sim_mesh = UsdGeom.Mesh(stage.GetPrimAtPath('/World/Garment/sim_mesh'))
    collision = PhysxSchema.PhysxCollisionAPI.Apply(sim_mesh.GetPrim())
    collision.CreateRestOffsetAttr(float(teacher_meta['surface_rest_offset_m']))
    collision.CreateContactOffsetAttr(float(teacher_meta['surface_contact_offset_m']))
    triangles = np.asarray(sim_mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1, 3)
    if not np.array_equal(triangles, initial['triangle_indices']):
        raise RuntimeError('Student and teacher surface triangle indexing differs')
    # Critical: preserve original elastic rest shape AND visual/simulation bind
    # references, while authoring either the measured deformed state or the
    # source undeformed reset state BEFORE the first PhysX actor is created.
    # A late nodal setter alone leaves stale surface contact/skin history.
    rest_points = np.asarray(sim_mesh.GetPrim().GetAttribute('omniphysics:restShapePoints').Get(), dtype=np.float32).copy()
    authored_meshes = []
    for name in ('sim_mesh', 'mesh'):
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath('/World/Garment/'+name))
        prim = mesh.GetPrim()
        original_points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        bind = prim.GetAttribute('deformablePose:default:omniphysics:points')
        if not bind or not bind.HasAuthoredValueOpinion():
            prim.CreateAttribute('deformablePose:default:omniphysics:points', Sdf.ValueTypeNames.Point3fArray).Set(Vt.Vec3fArray.FromNumpy(original_points))
        transform = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        inv = np.linalg.inv(transform)
        local_points = pre_actor_cloth_state[:, :3] @ inv[:3, :3] + inv[3, :3]
        local_velocities = pre_actor_cloth_state[:, 3:] @ inv[:3, :3]
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local_points.astype(np.float32)))
        mesh.CreateVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(local_velocities.astype(np.float32)))
        authored_meshes.append(str(prim.GetPath()))
    if not np.array_equal(rest_points, np.asarray(sim_mesh.GetPrim().GetAttribute('omniphysics:restShapePoints').Get())):
        raise RuntimeError('Authoring current positions changed elastic rest shape')

    camera = UsdGeom.Camera.Define(stage, '/World/Cameras/Replay')
    camera.CreateFocalLengthAttr(24.)
    camera.CreateHorizontalApertureAttr(36.)
    camera.CreateVerticalApertureAttr(27.)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 20.))
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(.95,-1.05,1.85), Gf.Vec3d(0,.35,1.), Gf.Vec3d(0,0,1)).GetInverse())
    settings = carb.settings.get_settings()
    rep.settings.set_render_rtx_realtime(antialiasing='DLAA')
    settings.set('/rtx-transient/post/aa/limitedOps', True)
    settings.set('/rtx-transient/dlssg/enabled', False)
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(str(camera.GetPath()), (960, 720))
    rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach(product)
    from omni.kit.viewport.utility import get_active_viewport
    viewport = get_active_viewport()
    if viewport:
        viewport.camera_path = str(camera.GetPath())
    # Add all layout references before PhysX/Fabric initialization. Adding them
    # after the exact joint-state correction can reset rendered links to their
    # authored asset transforms while the physical bodies retain the new pose.
    from restore_inspection_layout import restore_layout
    layout_restoration = restore_layout(stage, disable_added_collisions=True,
                                        report_path=args.output/'layout_restoration.json')
    scene_layout_report = {'applied': False}
    scene_additions_report = None
    if args.scene_additions is not None:
        from scene_layout_overrides import apply_scene_layout
        scene_layout_report = apply_scene_layout(stage, args.scene_additions,
            report_path=args.output/'scene_layout_overrides.json')
        from tabletop_additions import add_tabletop_assets
        scene_additions_report = add_tabletop_assets(stage, args.scene_additions)
        write_json(args.output/'scene_additions.json', scene_additions_report)
    conveyor_belt = None
    if args.conveyor_speed is not None:
        from conveyor_transport import prepare_belt
        conveyor_belt = prepare_belt(stage, args.scene_additions, args.conveyor_speed)
        scene_additions_report.update(belt_speed_m_s=args.conveyor_speed,
            powered_conveyance_implemented=True,
            transport_method='Motor-driven rigid tread colliders; cloth moved by physical contact',
            driven_tread_count=conveyor_belt['count'])
        write_json(args.output/'scene_additions.json', scene_additions_report)
    replay_camera_pose = Gf.Matrix4d(UsdGeom.Xformable(camera).GetLocalTransformation())
    sim.reset()
    # SimulationContext.reset initializes the active viewport to its default
    # camera pose. Restore the intended recording view after that initialization.
    if scene_layout_report.get('applied'):
        from scene_layout_overrides import restore_replay_camera
        restore_replay_camera(stage, scene_layout_report)
    else:
        UsdGeom.Xformable(camera).GetOrderedXformOps()[0].Set(replay_camera_pose)
    gravity_compensation = []
    for index, arm in enumerate(arms):
        ids, names = arm.find_joints(ARM_JOINTS+AG_JOINTS, preserve_order=True)
        if names != ARM_JOINTS+AG_JOINTS:
            raise RuntimeError(f'Unexpected student joint order {names}')
        joint_ids.append(ids)
        q, qd = arm.data.joint_pos.torch.clone(), arm.data.joint_vel.torch.clone()
        q[0, ids] = torch.as_tensor(initial_joint_positions[index], device=sim.device)
        qd[0, ids] = torch.as_tensor(spawn_joint_velocities[index], device=sim.device)
        arm.write_joint_position_to_sim_index(position=q)
        arm.write_joint_velocity_to_sim_index(velocity=qd)
        arm.update(dt)
        # The cloth needs source 2g, whereas UR3 must retain normal 1g load.
        # Apply +m*g at each link's CoM in world coordinates every write_data_to_sim.
        # No gravity-disable, altered mass, or inertial scaling is used.
        mass = arm.data.body_mass.torch.to(device=sim.device, dtype=torch.float32)
        force = torch.zeros((*mass.shape, 3), device=sim.device, dtype=torch.float32)
        force[..., 2] = mass * 9.81
        arm.permanent_wrench_composer.set_forces_and_torques_index(forces=force, is_global=True)
        gravity_compensation.append({'body_names':list(arm.body_names), 'mass_kg':mass[0].cpu().tolist(),
            'added_world_z_force_n':force[0,:,2].cpu().tolist(), 'force_application':'body center of mass',
            'net_uniform_acceleration_m_s2':[0.,0.,-9.81]})

    last_commanded_joint_position = initial_joint_positions.copy()
    last_commanded_joint_velocity = command_joint_velocities[0].copy()
    last_applied_velocity_target = np.zeros((2, 10), dtype=np.float32)
    def apply_expanded_target(q, reference_velocity):
        nonlocal last_commanded_joint_position, last_commanded_joint_velocity, last_applied_velocity_target
        q = np.asarray(q, dtype=np.float32)
        reference_velocity = np.asarray(reference_velocity, dtype=np.float32)
        if q.shape != (2, 10) or reference_velocity.shape != (2, 10) or not (np.isfinite(q).all() and np.isfinite(reference_velocity).all()):
            raise ValueError('Expected finite expanded [2,10] joint position and velocity targets')
        last_commanded_joint_position = q.copy()
        last_commanded_joint_velocity = reference_velocity.copy()
        last_applied_velocity_target = (reference_velocity.copy() if args.velocity_feedforward
                                        else np.zeros((2, 10), dtype=np.float32))
        for index, arm in enumerate(arms):
            arm.actuators.target_command.set_position_index(
                value=torch.as_tensor(q[index], device=sim.device).reshape(1,10), joint_ids=joint_ids[index])
            velocity = last_applied_velocity_target[index]
            arm.actuators.target_command.set_velocity_index(value=torch.as_tensor(velocity,device=sim.device).reshape(1,10),joint_ids=joint_ids[index])
            arm.write_data_to_sim()
    def read_cloth():
        view = garment.root_view
        parts = []
        for raw in (view.get_simulation_nodal_positions(), view.get_simulation_nodal_velocities()):
            value = raw if isinstance(raw, torch.Tensor) else wp.to_torch(raw)
            parts.append(value.reshape(view.count, view.max_simulation_nodes_per_body, 3)[0].detach().cpu().numpy().copy())
        state = np.concatenate(parts, axis=1)
        if not np.isfinite(state).all():
            raise RuntimeError('Nonfinite student cloth state')
        return state
    cloth_warmup_report = {'mode': args.cloth_restore_mode, 'executed': False,
                           'physics_steps': 0, 'physical_seconds': 0.0}
    if args.cloth_restore_mode == 'source-warmup':
        # Reproduce the source reset setter AFTER SimulationContext's internal
        # startup warmup, then the original 20 rendered + 20 raw physics steps.
        # UR3 holds its task-start joint pose with zero velocity during this
        # preparation. Its usual 1g load compensation remains active throughout.
        hold_velocity = np.zeros_like(initial_joint_velocities)
        apply_expanded_target(initial_joint_positions, hold_velocity)
        garment.write_nodal_state_to_sim_index(torch.as_tensor(pre_actor_cloth_state[None], device=sim.device))
        sim.forward()
        warmup_start = read_cloth()
        if np.max(np.abs(warmup_start-pre_actor_cloth_state)) > 2e-6:
            raise RuntimeError('Source reset cloth failed backend readback before warm preparation')
        for _ in range(30):
            sim.render()
        warmup_samples, warmup_sample_steps = [warmup_start], [0]
        for warmup_step in range(1, 41):
            apply_expanded_target(initial_joint_positions, hold_velocity)
            sim.step(render=False)
            for arm in arms:
                arm.update(dt)
            garment.update(dt)
            if warmup_step <= 20:
                sim.render()
                if warmup_step % 10 == 0:
                    sim.render()
            if warmup_step in (1, 2, 4, 10, 20, 40):
                warmup_samples.append(read_cloth())
                warmup_sample_steps.append(warmup_step)
        sim.render()
        before_correction = read_cloth()
        delta = before_correction-wanted_cloth
        held_joint_positions = np.stack([arm.data.joint_pos.torch[0, ids].cpu().numpy().copy()
                                        for arm, ids in zip(arms, joint_ids)])
        held_joint_velocities = np.stack([arm.data.joint_vel.torch[0, ids].cpu().numpy().copy()
                                         for arm, ids in zip(arms, joint_ids)])
        cloth_warmup_report = {
            'mode': args.cloth_restore_mode, 'executed': True, 'physics_steps': 40,
            'physical_seconds': 40*dt, 'source_reset': str(args.source/'reset_cloth_state.npz'),
            'source_reset_backend_max_error': float(np.max(np.abs(warmup_start-pre_actor_cloth_state))),
            'before_correction_max_node_position_difference_m': float(np.linalg.norm(delta[:, :3], axis=1).max()),
            'before_correction_rms_node_position_difference_m': float(np.sqrt(np.mean(np.sum(delta[:, :3]**2, axis=1)))),
            'before_correction_max_node_velocity_difference_m_s': float(np.linalg.norm(delta[:, 3:], axis=1).max()),
            'before_correction_cloth_bounds_world_m': [before_correction[:, :3].min(0).tolist(), before_correction[:, :3].max(0).tolist()],
            'robot_hold_max_joint_position_drift_rad': float(np.abs(held_joint_positions-initial_joint_positions).max()),
            'robot_hold_max_joint_speed_rad_s': float(np.abs(held_joint_velocities).max()),
            'cloth_gravity_m_s2': [0., 0., -19.62], 'ur3_effective_gravity_m_s2': [0., 0., -9.81],
            'method': 'Source reset state after startup warmup; 20 rendered and20 raw physical steps; restore robot task-start q/qd without reset; exact measured cloth p/v correction follows.',
            'limitation': 'Source SO preparation contacts and internal solver state are not reproduced; compare the measured pre-correction difference and subsequent transient.',
            'no_physics_reset_after_preparation': True,
        }
        write_json(args.output/'cloth_source_warmup.json', cloth_warmup_report)
        np.savez_compressed(args.output/'cloth_source_warmup.npz',
            nodal_state_world=np.asarray(warmup_samples), physics_steps=np.asarray(warmup_sample_steps),
            requested_reset_state=pre_actor_cloth_state, requested_initial_state=wanted_cloth,
            before_correction=before_correction, triangle_indices=triangles,
            robot_joint_positions_before_restore=held_joint_positions,
            robot_joint_velocities_before_restore=held_joint_velocities)
        # Preserve the warmed cloth actors/contact history. Only restore UR3
        # joints; never stop/recreate the scene between this and exact correction.
        for index, (arm, ids) in enumerate(zip(arms, joint_ids)):
            q, qd = arm.data.joint_pos.torch.clone(), arm.data.joint_vel.torch.clone()
            q[0, ids] = torch.as_tensor(initial_joint_positions[index], device=sim.device)
            qd[0, ids] = torch.as_tensor(initial_joint_velocities[index], device=sim.device)
            arm.write_joint_position_to_sim_index(position=q)
            arm.write_joint_velocity_to_sim_index(velocity=qd)
            arm.update(dt)
        print('STUDENT_CLOTH_SOURCE_WARMUP '+json.dumps(cloth_warmup_report), flush=True)
    apply_expanded_target(expanded_actions[0], command_joint_velocities[0])
    before_setter = read_cloth()
    garment.write_nodal_state_to_sim_index(torch.as_tensor(wanted_cloth[None], device=sim.device))
    sim.forward()
    immediate = read_cloth()
    manager = sim.physics_manager
    if manager._view is not None:
        manager._view.update_articulations_kinematic()
    def robot_backend_snapshot():
        result = []
        for arm in arms:
            for getter in (arm.root_view.get_dof_positions, arm.root_view.get_dof_velocities,
                           arm.root_view.get_link_transforms):
                raw = getter()
                tensor = raw if isinstance(raw, torch.Tensor) else wp.to_torch(raw)
                result.append(tensor.detach().cpu().numpy().copy())
        return result
    def publish_measured_robot_pose():
        before_publish_robot = robot_backend_snapshot()
        # This PhysX/Fabric build leaves render transforms at their authored rest
        # pose after a tensor-only joint reset until its first physical tick.
        # Publish measured rigid-body poses once before recorded step0; do not
        # advance physics (which would change the exact source cloth state).
        published_bodies = []
        for side, arm in zip(('Left', 'Right'), arms):
            prims = {prim.GetName(): prim for prim in Usd.PrimRange(stage.GetPrimAtPath(f'/World/Robots/{side}'))
                     if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
            for index, name in enumerate(arm.body_names):
                world = np.eye(4)
                world[:3, :3] = Rotation.from_quat(arm.data.body_link_quat_w.torch[0, index].cpu().numpy()).as_matrix()
                world[:3, 3] = arm.data.body_link_pos_w.torch[0, index].cpu().numpy()
                published_bodies.append((prims[name], Gf.Matrix4d(world.T.tolist())))
        for prim, world in sorted(published_bodies, key=lambda item: str(item[0].GetPath()).count('/')):
            xform = UsdGeom.Xformable(prim)
            reset_stack = xform.GetResetXformStack()
            parent = UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            xform.MakeMatrixXform().Set(world if reset_stack else world * parent.GetInverse())
            xform.SetResetXformStack(reset_stack)
        manager._sync_fabric_after_resume()
        for _ in range(30):
            sim.render()
        after_publish_robot = robot_backend_snapshot()
        publication_errors = [float(np.max(np.abs(after-before)))
                              for before, after in zip(before_publish_robot, after_publish_robot)]
        publication_validation = {'method': 'Direct uncached PhysX articulation getters before and after one-time measured-pose publication',
            'array_order': ['left_q', 'left_qd', 'left_link_transforms', 'right_q', 'right_qd', 'right_link_transforms'],
            'max_absolute_errors': publication_errors, 'verified': max(publication_errors) <= 2e-6,
            'physics_steps': 0, 'subsequent_motion': 'Normal PhysX actuator simulation; no per-frame display pose replacement'}
        if not publication_validation['verified']:
            raise RuntimeError('Publishing the initial measured pose changed the backend robot state')
        return publication_validation
    publication_validation = publish_measured_robot_pose()
    write_json(args.output/'initial_pose_publication_validation.json', publication_validation)
    actual_cloth = read_cloth()
    garment.update(dt)
    # Verify the tensors used by the backend, not only the USD rest attribute.
    # Rest getter coordinates vary by backend; edge lengths are invariant under
    # the rigid root pose and must match the unmodified original rest asset.
    view = garment.root_view
    def backend_numpy(raw):
        value = raw if isinstance(raw, torch.Tensor) else wp.to_torch(raw)
        return value.detach().cpu().numpy().copy()
    backend_rest = backend_numpy(view.get_rest_nodal_positions()).reshape(
        view.count, view.max_rest_nodes_per_body, 3)[0]
    backend_rest_indices = backend_numpy(view.get_rest_element_indices()).reshape(
        view.count, -1, view.num_nodes_per_element)[0]
    backend_sim_indices = backend_numpy(view.get_simulation_element_indices()).reshape(
        view.count, -1, view.num_nodes_per_element)[0]
    original_asset_stage = Usd.Stage.Open(str(asset))
    original_asset_mesh = UsdGeom.Mesh(original_asset_stage.GetPrimAtPath(
        str(original_asset_stage.GetDefaultPrim().GetPath()) + '/mesh'))
    if not original_asset_mesh:
        raise RuntimeError('Original immutable cloth asset /mesh is unavailable for rest verification')
    original_asset_rest = np.asarray(original_asset_mesh.GetPointsAttr().Get(), dtype=np.float64)
    indices_match = bool(np.array_equal(backend_rest_indices, triangles)
                         and np.array_equal(backend_sim_indices, triangles))
    if backend_rest.shape != original_asset_rest.shape or not np.isfinite(backend_rest).all() or not indices_match:
        raise RuntimeError('Backend cloth rest nodes/indices or simulation indices differ from original source topology')
    edges = np.unique(np.sort(np.concatenate([
        triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1), axis=0)
    expected_rest_lengths = np.linalg.norm(original_asset_rest[edges[:, 0]]-original_asset_rest[edges[:, 1]], axis=1)
    backend_rest_lengths = np.linalg.norm(backend_rest[edges[:, 0]]-backend_rest[edges[:, 1]], axis=1)
    rest_length_error = np.abs(backend_rest_lengths-expected_rest_lengths)
    rest_transform = np.asarray(sim_mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    original_rest_world = original_asset_rest @ rest_transform[:3, :3] + rest_transform[3, :3]
    rest_backend_report = {
        'verified': bool(rest_length_error.max() <= 2e-6),
        'original_asset': str(asset), 'original_asset_sha256': hashlib.sha256(asset.read_bytes()).hexdigest(),
        'rest_nodes': len(backend_rest), 'rest_elements': len(backend_rest_indices), 'edges': len(edges),
        'rest_element_indices_match_teacher': bool(np.array_equal(backend_rest_indices, initial['triangle_indices'])),
        'simulation_element_indices_match_teacher': bool(np.array_equal(backend_sim_indices, initial['triangle_indices'])),
        'maximum_rest_edge_length_error_m': float(rest_length_error.max()),
        'rms_rest_edge_length_error_m': float(np.sqrt(np.mean(rest_length_error**2))),
        'rest_edge_length_tolerance_m': 2e-6,
        'maximum_node_error_if_rest_is_asset_local_m': float(np.linalg.norm(backend_rest-original_asset_rest, axis=1).max()),
        'maximum_node_error_if_rest_is_world_m': float(np.linalg.norm(backend_rest-original_rest_world, axis=1).max()),
        'method': 'Backend get_rest_nodal_positions/get_rest_element_indices/get_simulation_element_indices; all original rest edges checked independently of rigid coordinate frame',
    }
    write_json(args.output/'backend_rest_validation.json', rest_backend_report)
    np.savez_compressed(args.output/'backend_rest_validation.npz', backend_rest_points=backend_rest,
        backend_rest_element_indices=backend_rest_indices, backend_simulation_element_indices=backend_sim_indices,
        original_asset_rest_points=original_asset_rest, edges=edges,
        original_rest_edge_lengths_m=expected_rest_lengths, backend_rest_edge_lengths_m=backend_rest_lengths)
    if not rest_backend_report['verified']:
        raise RuntimeError('Backend elastic rest edge lengths differ from original teacher asset')
    state_error = np.max(np.abs(actual_cloth-wanted_cloth), axis=0)
    restore_report = {'verified':bool(state_error.max() <= 2e-6 and rest_backend_report['verified']),
        'method':'Author current points/velocities before first PhysX actor; preserve elastic rest and bind geometry; then independently restore/read backend tensors',
        'cloth_restore_mode':args.cloth_restore_mode, 'source_warmup':cloth_warmup_report,
        'extra_settle_steps':cloth_warmup_report['physics_steps'], 'extra_settle_steps_after_exact_restore':0,
        'authored_meshes':authored_meshes, 'original_rest_shape_unchanged':True,
        'backend_rest_shape_validation':rest_backend_report,
        'max_position_error_m':float(state_error[:3].max()), 'max_velocity_error_m_s':float(state_error[3:].max()),
        'max_render_position_drift_m':float(np.abs(actual_cloth[:,:3]-immediate[:,:3]).max()),
        'initial_bounds_table_m':[(actual_cloth[:,:3]-[0,0,TABLE_Z]).min(0).tolist(), (actual_cloth[:,:3]-[0,0,TABLE_Z]).max(0).tolist()]}
    write_json(args.output/'initial_cloth_restore.json',restore_report)
    np.savez_compressed(args.output/'initial_cloth_restore.npz',requested=wanted_cloth,before_setter=before_setter,
        immediate=immediate,after_render=actual_cloth,rest_points=rest_points,triangle_indices=triangles)
    if not restore_report['verified']:
        raise RuntimeError('Student initial cloth positions or velocities failed independent PhysX readback')

    pad_reference = {}
    for side in ('Left','Right'):
        for body_name,part,inner_max in [('left_tip',1,True),('right_tip',24,False)]:
            points=np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(f'/World/Robots/{side}/AG105145/{body_name}/part_{part:03}')).GetPointsAttr().Get())
            point=(points.min(0)+points.max(0))/2
            point[0]=points[:,0].max() if inner_max else points[:,0].min()
            pad_reference[side,body_name]=point
    def sample_robot(frame, physics_tick=0):
        poses,opening,states,velocities,all_bodies=[],[],[],[],[]
        front_poses,front_offsets=[],[]
        effort_estimates,clipped_efforts,limit_events=[],[],[]
        for side,arm,ids in zip(('Left','Right'),arms,joint_ids):
            pos=arm.data.body_link_pos_w.torch[0].cpu().numpy()
            quat=arm.data.body_link_quat_w.torch[0].cpu().numpy()
            base_id=arm.find_bodies('base')[0][0]
            rotation=Rotation.from_quat(quat[base_id]).as_matrix()
            contacts=[]
            for name in ('left_tip','right_tip'):
                bid=arm.find_bodies(name)[0][0]
                contacts.append(Rotation.from_quat(quat[bid]).apply(pad_reference[side,name])+pos[bid])
            pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=np.mean(contacts,axis=0)-[0,0,TABLE_Z]
            poses.append(pose);opening.append(float((rotation.T@(contacts[1]-contacts[0]))[0]))
            if finger_geometry is not None:
                measured_bodies={}
                for path in (finger_geometry.model._gripper_base, *finger_geometry.body_paths.values()):
                    bid=arm.find_bodies(path.rsplit('/',1)[1])[0][0]
                    measured=np.eye(4)
                    measured[:3,:3]=Rotation.from_quat(quat[bid]).as_matrix()
                    measured[:3,3]=pos[bid]-[0,0,TABLE_Z]
                    measured_bodies[path]=measured
                detail=finger_geometry.measured_details(measured_bodies)
                if np.max(np.abs(detail['old_tcp']-pose))>2e-6:
                    raise RuntimeError('Actual finger geometry reference differs from measured pad-midpoint TCP')
                front_poses.append(detail['frontplane_tcp'])
                front_offsets.append(detail['extent_m'])
            states.append(arm.data.joint_pos.torch[0,ids].cpu().tolist())
            velocities.append(arm.data.joint_vel.torch[0,ids].cpu().tolist())
            computed=arm.actuators.computed_effort.torch[0,ids].detach().cpu().numpy()
            applied=arm.actuators.applied_effort.torch[0,ids].detach().cpu().numpy()
            effort_estimates.append(computed.tolist());clipped_efforts.append(applied.tolist())
            pos_limits=arm.data.joint_pos_limits.torch[0,ids].cpu().numpy()
            vel_limits=arm.data.joint_vel_limits.torch[0,ids].cpu().numpy()
            effort_limits=arm.data.joint_effort_limits.torch[0,ids].cpu().numpy()
            q=np.asarray(states[-1]);qd=np.asarray(velocities[-1]);which=len(states)-1
            limit_events.append({'measured_position_outside_limits':((q<pos_limits[:,0]-1e-5)|(q>pos_limits[:,1]+1e-5)).tolist(),
                'measured_speed_at_limit':(np.abs(qd)>=vel_limits*.999).tolist(),
                'command_speed_exceeds_limit':(np.abs(last_commanded_joint_velocity[which])>vel_limits).tolist(),
                'estimated_pd_effort_exceeds_limit':(np.abs(computed)>effort_limits).tolist(),
                'velocity_limits_rad_s':vel_limits.tolist(),'effort_limits_nm':effort_limits.tolist()})
            all_bodies.append({'names':list(arm.body_names),'position_world_m':pos.tolist(),'quaternion_xyzw':quat.tolist()})
        poses=np.asarray(poses)
        effective_commands = .145 - 2*(.064*(1-np.cos(last_commanded_joint_position[:, 6]))
                                         + .0582*np.sin(last_commanded_joint_position[:, 6]))
        effective_commands = np.clip(effective_commands, 0., .145)
        effective_opening = np.array([model.model.actual_opening(float(w)) for w in effective_commands])
        effective_action = np.array([[*last_commanded_joint_position[side, :6], effective_commands[side]]
                                     for side in range(2)]).reshape(14)
        effective_command_pose = model.forward_actions(effective_action)
        # Quantify the tool geometry shift caused by holding AG closed while
        # retaining the original arm joint path; do not claim unchanged TCP.
        timing_geometry_shift = np.linalg.norm(effective_command_pose[:, :3, 3]
                                               - actual_ik[frame, :, :3, 3], axis=1)
        poserr=np.linalg.norm(poses[:,:3,3]-targets[frame,:,:3,3],axis=1)
        roterr=Rotation.from_matrix(poses[:,:3,:3]@targets[frame,:,:3,:3].transpose(0,2,1)).magnitude()
        record={'frame':frame,'source_step':frame,'physics_tick':physics_tick,
            'time_s':float(physics_tick*dt),'source_time_s':float(times[frame]),
            'tcp_measured_table':poses.tolist(),'target_tcp_table':targets[frame].tolist(),
            'opening_width_m':opening,'target_opening_width_m':widths[frame].tolist(),
            'position_error_m':poserr.tolist(),'orientation_error_rad':roterr.tolist(),
            'opening_error_m':(np.asarray(opening)-widths[frame]).tolist(),
            'effective_gripper_command_width_m':effective_commands.tolist(),
            'effective_opening_target_m':effective_opening.tolist(),
            'effective_opening_error_m':(np.asarray(opening)-effective_opening).tolist(),
            'gripper_timing_only_tcp_shift_m':timing_geometry_shift.tolist(),
            'joint_state_rad':states,'joint_velocity_rad_s':velocities,
            'joint_target_action':actions[frame].tolist(),'rigid_bodies':all_bodies,
            'actuator_computed_effort_estimate_nm':effort_estimates,'actuator_clipped_effort_estimate_nm':clipped_efforts,
            'joint_limit_events':limit_events,'command_joint_velocity_rad_s':last_commanded_joint_velocity.tolist(),
            'command_joint_position_rad':last_commanded_joint_position.tolist(),
            'applied_velocity_target_rad_s':last_applied_velocity_target.tolist()}
        if finger_geometry is not None:
            fronts=np.asarray(front_poses)
            record.update(actual_front_tcp_table=fronts.tolist(),
                target_front_tcp_table=front_targets[frame].tolist(),
                actual_front_offset_m=front_offsets,
                front_position_error_m=np.linalg.norm(fronts[:,:3,3]-front_targets[frame,:,:3,3],axis=1).tolist())
        return record
    def pixels():
        value=np.asarray(rgb.get_data())
        if value.shape[:2]!=(720,960) or value.ndim!=3:
            raise RuntimeError(f'Unexpected student video pixels {value.shape}')
        return np.ascontiguousarray(value[:,:,:3],dtype=np.uint8)
    def check_task(state):
        return evaluate_top_long(state[:,:3]-[0,0,TABLE_Z]-XY_SHIFT,
            source_to_point_indices=np.asarray(initial['source_to_surface_vertex_indices']))
    initial_robot=sample_robot(0)
    initial_ok=max(initial_robot['position_error_m'])<=.001 and max(initial_robot['orientation_error_rad'])<=.01 and max(abs(v) for v in initial_robot['opening_error_m'])<=.001
    if calibration is not None:
        initial_ok=initial_ok and max(initial_robot['front_position_error_m'])<=.001
    write_json(args.output/'initial_teacher_student_pose.json',{'verified':initial_ok,**initial_robot})
    if not initial_ok:
        raise RuntimeError('Actual UR3 step0 TCP pose/opening does not match the immutable teacher target')
    for _ in range(20):
        sim.render()
    imageio.imwrite(args.output/'initial_student.png',pixels())
    from usdrt import Usd as UsdRt, Rt as UsdRtGeom
    from pxr import UsdUtils
    rt_stage = UsdRt.Stage.Attach(UsdUtils.StageCache.Get().GetId(stage).ToLongInt())
    def check_render_body_poses():
        render_pose_checks = []
        for side, arm in zip(('Left', 'Right'), arms):
            root_prim = stage.GetPrimAtPath(f'/World/Robots/{side}')
            bodies = {prim.GetName(): prim for prim in Usd.PrimRange(root_prim)
                      if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
            for index, name in enumerate(arm.body_names):
                matrix = np.asarray(UsdGeom.Xformable(bodies[name]).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                position = arm.data.body_link_pos_w.torch[0, index].cpu().numpy()
                rotation = Rotation.from_quat(arm.data.body_link_quat_w.torch[0, index].cpu().numpy()).as_matrix()
                pe = float(np.linalg.norm(matrix[:3, 3]-position))
                re = float(Rotation.from_matrix(matrix[:3, :3] @ rotation.T).magnitude())
                attr = UsdRtGeom.Xformable(rt_stage.GetPrimAtPath(str(bodies[name].GetPath()))).GetFabricHierarchyWorldMatrixAttr()
                value = attr.Get() if attr else None
                if value is None:
                    raise RuntimeError(f'Missing Fabric world transform for {side}/{name}')
                fabric_matrix = np.array([[float(value[i][j]) for j in range(4)] for i in range(4)]).T
                fpe = float(np.linalg.norm(fabric_matrix[:3, 3]-position))
                fre = float(Rotation.from_matrix(fabric_matrix[:3, :3] @ rotation.T).magnitude())
                render_pose_checks.append({'side': side, 'body': name,
                                          'usd_position_error_m': pe, 'usd_orientation_error_rad': re,
                                          'position_error_m': fpe, 'orientation_error_rad': fre})
        return render_pose_checks
    render_pose_checks = check_render_body_poses()
    render_pose_validation = {'method': 'Compare actual Fabric hierarchy world matrices used by rendering against measured PhysX body poses; USD residuals are diagnostic only',
        'physics_steps_after_exact_initialization': 0, 'bodies': render_pose_checks,
        'verified': all(item['position_error_m'] <= 1e-4 and item['orientation_error_rad'] <= 1e-3
                        for item in render_pose_checks)}
    write_json(args.output/'initial_render_pose_validation.json', render_pose_validation)
    if not render_pose_validation['verified']:
        raise RuntimeError('Initial rendered/USD body transforms do not match the physical starting pose')
    imageio.imwrite(args.output/'initial_student.png',pixels())
    np.savez_compressed(args.output/'initial_cloth_state.npz',nodal_state_world=actual_cloth,
        positions_world_m=actual_cloth[:,:3],positions_table_m=actual_cloth[:,:3]-[0,0,TABLE_Z],
        velocities_world_m_s=actual_cloth[:,3:],triangle_indices=triangles)
    metadata={'source_episode':str(args.source),'ik_trajectory':str(args.trajectory),'source_teacher_unchanged':True,
        'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'teacher_trajectory_sha256':hashlib.sha256((args.source/'teacher_trajectory.npz').read_bytes()).hexdigest(),
        'ik_trajectory_sha256':hashlib.sha256(args.trajectory.read_bytes()).hexdigest(),
        'runtime':'Isaac Sim 6.1','mode':'physical position-actuator full-pose trajectory replay',
        'base_positions_world_m':[[-.36,.02,.932],[.36,.02,.932]],'tabletop_z_m':TABLE_Z,
        'table_center_xy_m':[0,.35],'teacher_table_center_xy_m':[-.027,0],
        'common_table_translation_m':XY_SHIFT.tolist(),'scale_or_rotation_applied':False,
        'dt_s':dt,'retime_factor':args.time_scale,'requested_time_scale':args.time_scale,
        'source_timestamps_preserved':True,'original_timestamps_preserved':args.time_scale==1,
        'source_duration_s':float(times[count-1]),'planned_physical_duration_s':float(times[count-1]*args.time_scale),
        'interpolation':'Linear interpolation of original expanded joint targets; six UR3 arm joint waypoints are preserved. AG opening then passes through the explicit physical-time release-delay filter; original opening is not preserved when that filter is active. Cartesian motion is independently measured.',
        'source_waypoint_interval_physics_ticks':args.time_scale,
        'telemetry_and_cloth_sampling':'One measured sample per original source waypoint, including step0; no intermediate Cartesian tracking guarantee',
        'velocity_feedforward_reference':'UR3: original segment derivative divided by time_scale. AG with release delay enabled: finite difference of filtered physical-tick targets; with delay disabled: original segment derivative divided by time_scale.',
        'scaled_peak_arm_command_velocity_rad_s':float(np.abs(segment_joint_velocities[:count-1,:,:6]).max()),
        'scaled_peak_gripper_command_velocity_rad_s':float(np.abs(segment_joint_velocities[:count-1,:,6:]).max()),
        'initial_joint_velocity_mode':args.initial_joint_velocity,'initial_joint_velocity_rad_s':initial_joint_velocities.tolist(),
        'initial_velocity_note':('UR3 starts at rest' if args.initial_joint_velocity == 'zero' else 'Forward difference of mapped full joint targets divided by time_scale')+'; cloth measured velocities preserved exactly',
        'reset_warmup_note':'SimulationContext.reset internally advances one warmup step before tensor views exist. Optional source-warmup prepares40 physical steps, then full robot and cloth state is restored before recorded step0. No physical step follows exact correction before recorded step0.',
        'cloth_restore_mode':args.cloth_restore_mode,'cloth_source_warmup':cloth_warmup_report,
        'cloth_asset':str(asset),'cloth_material':surface_material,'scene_gravity_m_s2':[0,0,-19.62],
        'ur3_gravity_compensation':gravity_compensation,'ur3_net_gravity_m_s2':[0,0,-9.81],
        'cloth_effective_gravity_m_s2':[0,0,-19.62],'cloth_restore':restore_report,
        'robot_pd':'Existing UR3/AG gains scaled only by explicit CLI; original force/velocity limits unchanged',
        'stiffness_scale':args.stiffness_scale,'damping_scale':args.damping_scale,'velocity_feedforward':args.velocity_feedforward,
        'effective_arm_stiffness_scale':arm_stiffness_scale,'effective_arm_damping_scale':arm_damping_scale,
        'effective_gripper_stiffness_scale':args.stiffness_scale,'effective_gripper_damping_scale':args.damping_scale,
        'effort_telemetry_note':'Implicit-actuator computed/applied effort are PD estimates; not exact PhysX drive torque. Limit triggers based on estimates are labeled accordingly.',
        'solver_state_note':'Node positions/velocities and original rest shape reproduced; unavailable contact/friction warm-start buffers are not claimed identical.',
        'no_robot_teleport_during_replay':True,'video_fps':30,
        'video_frames_source_step':'physical_tick/time_scale at tick0, multiples of3 physics ticks, and terminal tick; source index may be fractional',
        'video_timing':'30fps at actual playback time; terminal partial 3-tick interval is included as a final frame',
        'independent_ik_max_position_error_m':float(ik_position_error.max()),
        'independent_ik_max_orientation_error_rad':float(ik_rotation_error.max()),
        'completion_is_not_folding_success':True}
    metadata['gripper_release_delay'] = release_filter.summary()
    metadata['gripper_release_delay_scope'] = ('Nominal retargeted six arm joint commands retained; only AG opening is delayed. '
        'Actual TCP can shift with AG linkage opening; that shift is measured separately from the explicit calibrated fingertip offset.')
    metadata['ag_forward_offset_m'] = (float(calibration.get('ag_forward_offset_m', 0.))
                                       if calibration is not None else 0.)
    metadata['ag_forward_offset_scope'] = ('Nominal AG finger front extends this distance along the teacher tool +Z beyond '
        'the translated teacher finger front; full orientation is retained. Actual dynamic tracking is measured independently.')
    metadata['opening_error_scope'] = 'opening_error_m compares to original teacher; effective_opening_error_m compares to delayed command'
    metadata['joint_target_action_scope'] = 'Original nominal retarget action; command_joint_position_rad records the actual filtered actuator target'
    metadata['real_layout_visuals'] = layout_restoration
    metadata['scene_layout_overrides'] = scene_layout_report
    metadata['scene_additions'] = scene_additions_report
    metadata['start_paused'] = bool(args.start_paused)
    metadata['initial_render_pose_validation'] = render_pose_validation
    metadata['initial_pose_publication_validation'] = publication_validation
    metadata['interactive_live_view'] = bool(args.live)
    metadata['continuous_replay'] = bool(args.loop)
    metadata['loop_recording_policy'] = 'First round recorded in full; subsequent rounds keep only bounded current status and last-round summary'
    if args.conveyor_speed is not None:
        metadata.update(mode='Conveyor transport; both UR3 arms hold their initial pose',
            continuous_replay=False,trajectory_actions_executed=False,
            cloth_initial_placement=conveyor_placement,belt_speed_m_s=args.conveyor_speed,
            automatic_cloth_reload=bool(args.loop),
            loop_recording_policy='Record initial transport interval only; keep bounded live status and latest image thereafter')
    if calibration is not None:
        metadata.update(tcp_calibration=calibration['metadata'],
            tcp_calibration_sha256=calibration['metadata']['sha256'],
            main_tracking_reference='Measured maximum forward finger plane',
            actual_front_measurement='Actual AG base and both tip body poses transform all selected CAD vertices; no target orientation or target offset substituted')
    write_json(args.output/'meta.json',metadata)
    stage.Export(str(args.output/'scene.usdc'))
    if args.conveyor_speed is not None:
        from conveyor_transport import run_transport
        run_transport(args, sim, arms, garment, dt, wanted_cloth, conveyor_placement, conveyor_belt,
            lambda: apply_expanded_target(initial_joint_positions, np.zeros_like(initial_joint_velocities)),
            read_cloth, pixels, rgb, write_json, publish_measured_robot_pose)
        return
    records=[initial_robot];cloth_records=[actual_cloth];task=check_task(actual_cloth)
    status='validated';error=None;completed=0;physics_ticks=0;wall=time.perf_counter()
    def report():
        position=np.asarray([r['position_error_m'] for r in records]);rotation=np.asarray([r['orientation_error_rad'] for r in records]);opening=np.asarray([r['opening_error_m'] for r in records])
        result={'status':status,'error':error,'source':str(args.source),'replay_steps':completed,
            'planned_steps':count-1,'replay_physics_steps':physics_ticks,
            'planned_physics_steps':(count-1)*args.time_scale,'simulated_seconds':physics_ticks*dt,
            'source_seconds_completed':float(times[completed]),
            'source_equivalent_elapsed_seconds':physics_ticks*dt/args.time_scale,
            'measurement_cadence_physics_ticks':args.time_scale,
            'tracking_error_scope':'Recorded original source waypoints only',
            'wall_seconds':time.perf_counter()-wall,
            'initial_state_verified':bool(initial_ok and restore_report['verified']),
            'max_position_error_m':float(position.max()),'rms_position_error_m':float(np.sqrt(np.mean(position**2))),
            'max_orientation_error_rad':float(rotation.max()),'max_opening_error_m':float(np.abs(opening).max()),
            'replay_within_1mm_0p01rad_1mm':bool(position.max()<=.001 and rotation.max()<=.01 and np.abs(opening).max()<=.001),
            'student_folding_success':task,'policy_running_on_student':False,
            'retime_factor':args.time_scale,'physical_robot_connection':False}
        result.update(gripper_release_delay=release_filter.summary(),
            ag_forward_offset_m=metadata['ag_forward_offset_m'],
            max_effective_opening_error_m=float(np.max(np.abs([r['effective_opening_error_m'] for r in records]))),
            max_gripper_timing_only_tcp_shift_m=float(np.max([r['gripper_timing_only_tcp_shift_m'] for r in records])))
        if calibration is not None:
            front=np.asarray([r['front_position_error_m'] for r in records])
            result.update(max_front_position_error_m=float(front.max()),
                rms_front_position_error_m=float(np.sqrt(np.mean(front**2))),
                front_replay_within_1mm_0p01rad_1mm=bool(front.max()<=.001 and rotation.max()<=.01 and np.abs(opening).max()<=.001),
                main_tracking_reference='Finger front plane',tcp_calibration_sha256=calibration['metadata']['sha256'])
        write_json(args.output/'report.json',result);return result
    report()
    print('RESTORED_STUDENT_61_READY '+json.dumps(report()),flush=True)
    if args.validate_only:
        rgb.detach();return
    live_controls = None
    if args.live:
        import omni.kit.app
        import omni.ui as ui
        live_app = omni.kit.app.get_app()
        live_controls = {'paused': bool(args.start_paused)}
        free_camera = UsdGeom.Camera.Define(stage, '/World/Cameras/InteractiveView').GetPrim()
        for attr in camera.GetPrim().GetAttributes():
            value = attr.Get()
            if value is not None:
                free_camera.CreateAttribute(attr.GetName(), attr.GetTypeName(), attr.IsCustom()).Set(value)
        free_camera.CreateAttribute('omni:kit:cameraLock', Sdf.ValueTypeNames.Bool).Set(False)
        viewport = get_active_viewport()
        if viewport:
            viewport.set_active_camera(str(free_camera.GetPath()))
        live_window = ui.Window('UR3 physical trajectory replay', width=400, height=160)
        with live_window.frame:
            with ui.VStack(spacing=8):
                ui.Label(f'UR3 | fingertip +{metadata["ag_forward_offset_m"]*1000:g} mm | release +{args.gripper_release_delay_s:g} s')
                live_label = ui.Label(f'{"Paused" if args.start_paused else "Running"}: 0 / {count-1}')
                def toggle_live_pause():
                    live_controls['paused'] = not live_controls['paused']
                    live_label.text = f'{"Paused" if live_controls["paused"] else "Running"}: {completed} / {count-1}'
                live_button = ui.Button('Pause / Resume', clicked_fn=toggle_live_pause)
                ui.Label('Continuous replay | reset each round' if args.loop else 'Free camera | measured teacher trajectory | simulation only')
    last_live_status = [None]
    def live_loop_status(cycle, step, state, **extra):
        if args.loop:
            signature = (cycle, step, state)
            if signature == last_live_status[0]:
                return
            last_live_status[0] = signature
            write_json(args.output/'live_loop_status.json', {
                'status': state, 'cycle': cycle, 'step': step, 'steps_per_cycle': count-1,
                'ag_forward_offset_m': metadata['ag_forward_offset_m'],
                'gripper_release_delay_s': args.gripper_release_delay_s,
                'retime_factor': args.time_scale, 'physical_robot_connection': False,
                'continuous': True, **extra})
    live_loop_status(1, 0, 'paused' if args.start_paused else 'replaying')
    video=imageio.get_writer(str(args.output/'ur3_replay.mp4'),fps=30,codec='libx264',quality=8,
        macro_block_size=16,ffmpeg_log_level='error',output_params=['-movflags','+faststart'])
    video_ticks=[0];video.append_data(pixels())
    trace=(args.output/'ur3_actual_trajectory.jsonl').open('w');trace.write(json.dumps(initial_robot)+'\n')
    current=actual_cloth
    timing_original=[initial_joint_positions.copy()]
    timing_filtered=[initial_joint_positions.copy()]
    timing_velocity=[last_applied_velocity_target.copy()]
    try:
        status='replaying'
        for frame in range(1,count):
            previous_target=expanded_actions[frame-1]
            waypoint_target=expanded_actions[frame]
            for substep in range(1,args.time_scale+1):
                if live_controls is not None:
                    while live_controls['paused'] and live_app.is_running():
                        sim.render()
                        time.sleep(.005)
                    if not live_app.is_running():
                        raise RuntimeError('Interactive replay window closed before completion')
                # Use the literal final waypoint on the final substep, avoiding
                # extra float interpolation rounding at preserved source poses.
                target_q=interpolate_joint_target(previous_target,waypoint_target,substep,args.time_scale)
                filtered_q, filtered_velocity = release_filter.apply(target_q, segment_joint_velocities[frame-1])
                timing_original.append(target_q.copy())
                timing_filtered.append(filtered_q.copy())
                timing_velocity.append(filtered_velocity.copy())
                apply_expanded_target(filtered_q,filtered_velocity)
                sim.step(render=False)
                physics_ticks+=1
                for arm in arms:arm.update(dt)
                garment.update(dt)
                current=read_cloth()
                sim.render()
                if physics_ticks in (1, (count-1)*args.time_scale):
                    dynamic_render_checks = check_render_body_poses()
                    dynamic_render_validation = {'physics_tick': physics_ticks, 'bodies': dynamic_render_checks,
                        'verified': all(item['position_error_m'] <= 1e-4 and item['orientation_error_rad'] <= 1e-3
                                        for item in dynamic_render_checks),
                        'method': 'Normal physics update and render after single initial publication; no pose overwrite'}
                    write_json(args.output/f'render_pose_tick_{physics_ticks}.json', dynamic_render_validation)
                    if not dynamic_render_validation['verified']:
                        raise RuntimeError('Rendered bodies diverged from actual PhysX motion')
                if physics_ticks%3==0 or (frame==count-1 and substep==args.time_scale):
                    video.append_data(pixels());video_ticks.append(physics_ticks)
                if current[:,2].min()<TABLE_Z-.06:
                    raise RuntimeError('Student cloth penetrated table by more than6cm')
            completed=frame
            robot=sample_robot(frame,physics_ticks)
            if not np.isfinite(np.asarray(robot['joint_state_rad'])).all():
                raise RuntimeError('Nonfinite UR3 joints')
            cloth_records.append(current);records.append(robot)
            trace.write(json.dumps(robot)+'\n')
            if frame%10==0:
                task=check_task(current);trace.flush();report()
                if live_controls is not None:
                    live_label.text = f'Running: {completed} / {count-1} | simulation {physics_ticks*dt:.1f} s'
                live_loop_status(1, completed, 'replaying')
                print('RESTORED_STUDENT_PROGRESS '+json.dumps({'step':frame,'physics_tick':physics_ticks,
                    'source_time_s':float(times[frame]),'physical_time_s':physics_ticks*dt,'time_scale':args.time_scale,
                    'position_error_m':robot['position_error_m'],'orientation_error_rad':robot['orientation_error_rad'],
                    'opening_error_m':robot['opening_error_m'],'cloth_z_world_m':[float(current[:,2].min()),float(current[:,2].max())],
                    'check_status':task['check_status']}),flush=True)
        task=check_task(cloth_records[-1]);status='complete'
    except Exception as exc:
        status='error';error=repr(exc)
        write_json(args.output/'error.json',{'error':error,'traceback':traceback.format_exc()})
        raise
    finally:
        if video_ticks[-1]!=physics_ticks:
            video.append_data(pixels());video_ticks.append(physics_ticks)
        video.close();trace.close()
        task=check_task(current)
        arrays={key:np.asarray([r[key] for r in records]) for key in ('time_s','source_time_s','source_step','physics_tick','tcp_measured_table','target_tcp_table',
            'opening_width_m','target_opening_width_m','position_error_m','orientation_error_rad','opening_error_m',
            'joint_state_rad','joint_velocity_rad_s','joint_target_action','actuator_computed_effort_estimate_nm',
            'actuator_clipped_effort_estimate_nm','command_joint_velocity_rad_s','command_joint_position_rad',
            'applied_velocity_target_rad_s')}
        arrays.update({key:np.asarray([r[key] for r in records]) for key in
            ('effective_gripper_command_width_m','effective_opening_target_m','effective_opening_error_m',
             'gripper_timing_only_tcp_shift_m')})
        timing_ticks=np.arange(len(timing_original))
        np.savez_compressed(args.output/'gripper_release_delay_trace.npz',
            physics_tick=timing_ticks,physical_time_s=timing_ticks*dt,
            original_joint_target_rad=np.asarray(timing_original),
            filtered_joint_target_rad=np.asarray(timing_filtered),
            filtered_reference_velocity_rad_s=np.asarray(timing_velocity),
            executed_physics_ticks=physics_ticks)
        write_json(args.output/'gripper_release_delay.json',release_filter.summary())
        if calibration is not None:
            arrays.update({key:np.asarray([r[key] for r in records]) for key in
                ('actual_front_tcp_table','target_front_tcp_table','actual_front_offset_m','front_position_error_m')})
        np.savez_compressed(args.output/'ur3_actual_trajectory.npz',**arrays)
        np.savez_compressed(args.output/'cloth_trajectory.npz',nodal_state_world=np.asarray(cloth_records),
            time_s=np.asarray([r['time_s'] for r in records]),
            source_time_s=np.asarray([r['source_time_s'] for r in records]),
            source_step=np.asarray([r['source_step'] for r in records]),
            physics_tick=np.asarray([r['physics_tick'] for r in records]),triangle_indices=triangles,
            source_to_surface_vertex_indices=initial['source_to_surface_vertex_indices'])
        np.savez_compressed(args.output/'terminal_cloth_state.npz',nodal_state_world=current,
            physics_tick=physics_ticks,time_s=physics_ticks*dt,source_step=physics_ticks/args.time_scale,
            source_time_s=physics_ticks*dt/args.time_scale,triangle_indices=triangles)
        imageio.imwrite(args.output/'final_student.png',pixels())
        write_json(args.output/'video_alignment.json',{'video_fps':30,'retime_factor':args.time_scale,
            'physics_ticks':video_ticks,'physical_time_s':[tick*dt for tick in video_ticks],
            'source_steps':[tick/args.time_scale for tick in video_ticks],
            'source_time_s':[tick*dt/args.time_scale for tick in video_ticks],
            'source_teacher_video':str(args.source/'teacher.mp4'),
            'source_teacher_video_rule':'0,multiples of3; inspect teacher meta for final-frame convention'})
        print('RESTORED_STUDENT_FINISHED '+json.dumps(report()),flush=True)
        rgb.detach()
    if args.loop:
        cycle = 1
        while live_app.is_running():
            while live_controls['paused'] and live_app.is_running():
                live_loop_status(cycle, count-1, 'paused')
                sim.render()
                time.sleep(.005)
            if not live_app.is_running():
                break
            cycle += 1
            live_label.text = f'Round {cycle}: restoring initial state'
            live_loop_status(cycle, 0, 'resetting')
            for index, (arm, ids) in enumerate(zip(arms, joint_ids)):
                q, qd = arm.data.joint_pos.torch.clone(), arm.data.joint_vel.torch.clone()
                q[0, ids] = torch.as_tensor(initial_joint_positions[index], device=sim.device)
                qd[0, ids] = torch.as_tensor(initial_joint_velocities[index], device=sim.device)
                arm.write_joint_position_to_sim_index(position=q)
                arm.write_joint_velocity_to_sim_index(velocity=qd)
                arm.update(dt)
            release_filter = GripperReleaseDelay(initial_joint_positions, dt, args.gripper_release_delay_s)
            apply_expanded_target(initial_joint_positions, command_joint_velocities[0])
            garment.write_nodal_state_to_sim_index(torch.as_tensor(wanted_cloth[None], device=sim.device))
            garment.update(dt)
            sim.forward()
            publish_validation = publish_measured_robot_pose()
            restored_cloth = read_cloth()
            cloth_error = float(np.max(np.abs(restored_cloth-wanted_cloth)))
            reset_robot = sample_robot(0)
            render_checks = check_render_body_poses()
            reset_q_error = float(np.max(np.abs(np.asarray(reset_robot['joint_state_rad'])-initial_joint_positions)))
            reset_qd_error = float(np.max(np.abs(np.asarray(reset_robot['joint_velocity_rad_s'])-initial_joint_velocities)))
            reset_ok = (cloth_error <= 2e-6 and reset_q_error <= 2e-6 and reset_qd_error <= 2e-6
                        and max(reset_robot['position_error_m']) <= .001
                        and max(reset_robot['orientation_error_rad']) <= .01
                        and all(item['position_error_m'] <= 1e-4 and item['orientation_error_rad'] <= 1e-3
                                for item in render_checks))
            reset_report = {'cycle': cycle, 'verified': reset_ok, 'max_cloth_state_error': cloth_error,
                'max_joint_position_error_rad': reset_q_error, 'max_joint_velocity_error_rad_s': reset_qd_error,
                'pose_publication': publish_validation, 'render_checks': render_checks,
                'physics_steps_after_restore': 0,
                'scope': 'Robot q/qd and cloth nodal p/v restored; solver contact history is not asserted identical'}
            write_json(args.output/'last_loop_reset.json', reset_report)
            if not reset_ok:
                raise RuntimeError('Live replay loop failed robot/cloth/render initial state verification')
            print(f'UR3_LOOP_RESET_VERIFIED cycle={cycle}', flush=True)
            loop_ticks = 0
            for loop_frame in range(1, count):
                for substep in range(1, args.time_scale+1):
                    while live_controls['paused'] and live_app.is_running():
                        live_label.text = f'Round {cycle}: paused at {loop_frame-1} / {count-1}'
                        live_loop_status(cycle, loop_frame-1, 'paused')
                        sim.render()
                        time.sleep(.005)
                    if not live_app.is_running():
                        live_loop_status(cycle, loop_frame-1, 'stopped')
                        return
                    target_q = interpolate_joint_target(expanded_actions[loop_frame-1], expanded_actions[loop_frame],
                                                        substep, args.time_scale)
                    filtered_q, filtered_velocity = release_filter.apply(target_q, segment_joint_velocities[loop_frame-1])
                    apply_expanded_target(filtered_q, filtered_velocity)
                    sim.step(render=False)
                    loop_ticks += 1
                    for arm in arms:
                        arm.update(dt)
                    garment.update(dt)
                    sim.render()
                    if loop_ticks == 1:
                        checks = check_render_body_poses()
                        if not all(item['position_error_m'] <= 1e-4 and item['orientation_error_rad'] <= 1e-3 for item in checks):
                            raise RuntimeError('Loop first-frame rendering differs from actual physics')
                if loop_frame % 10 == 0 or loop_frame == count-1:
                    loop_robot = sample_robot(loop_frame, loop_ticks)
                    loop_cloth = read_cloth()
                    if not np.isfinite(np.asarray(loop_robot['joint_state_rad'])).all() or loop_cloth[:,2].min() < TABLE_Z-.06:
                        raise RuntimeError('Invalid live-loop robot/cloth state')
                    completed = loop_frame
                    live_label.text = f'Round {cycle}: {loop_frame} / {count-1} | continuous replay'
                    live_loop_status(cycle, loop_frame, 'replaying',
                        initial_state_verified=reset_ok, physics_tick=loop_ticks,
                        measured_joint_position_rad=loop_robot['joint_state_rad'])
            write_json(args.output/'last_completed_loop.json', {'cycle':cycle, 'steps':count-1,
                'physics_ticks':loop_ticks, 'gripper_release_delay':release_filter.summary(),
                'folding_success':check_task(read_cloth()), 'initial_state_verified':reset_ok})
            print(f'UR3_LOOP_COMPLETE cycle={cycle} steps={count-1}', flush=True)
    if live_controls is not None:
        live_button.enabled = False
        live_label.text = f'Complete: {completed} / {count-1} | fold success: {bool(task["official_style_success"])}'
        print('UR3_LIVE_REPLAY_COMPLETE_SCENE_OPEN', flush=True)
        while live_app.is_running():
            sim.render()
            time.sleep(.005)


if __name__=='__main__':
    args=parse_args()
    try:
        with launch_simulation(cfg=PhysicsCfg(),launcher_args=args) as physics_cfg:
            main(args,physics_cfg)
    except Exception as exc:
        args.output.mkdir(parents=True,exist_ok=True)
        write_json(args.output/'startup_or_run_error.json',{'error':repr(exc),'traceback':traceback.format_exc()})
        if args.loop:
            write_json(args.output/'live_loop_status.json', {'status':'error', 'error':repr(exc), 'continuous':True})
        raise
