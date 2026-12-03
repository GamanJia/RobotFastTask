"""Retarget table-frame TCP recordings to the current UR3 + DH AG-105-145 scene.

The constructor reads USD once; solving subsequently uses only NumPy/SciPy and
can run in a background thread. No simulator, GPU, network or robot connection
is used. The positions are neither scaled nor translated. ``pose`` enforces the
recorded orientation too; ``position`` must be requested explicitly and reports
orientation errors without treating them as failures.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.spatial.transform import Rotation

from ur3_kinematics import (
    JOINT_NAMES, IKResult, UR3Kinematics, _Joint, _joint_frame, _transform,
    _usd_matrix, _vector,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_ASSET = ROOT / 'assets/ur3_ag105145.usdc'


def command_width_to_angle(width: float) -> float:
    """Use exactly the command conversion in paired_scene.RealWorkbench."""
    if not np.isfinite(width) or width < -1e-9 or width > .145 + 1e-9:
        raise ValueError('AG command width must be within [0, .145] metres')
    lo, hi = 0., 1.04
    for _ in range(30):
        q = (lo + hi) / 2.
        gap = .145 - 2. * (.064 * (1. - np.cos(q)) + .0582 * np.sin(q))
        if gap > width:
            lo = q
        else:
            hi = q
    return (lo + hi) / 2.


class AGKinematics(UR3Kinematics):
    """USD-derived arm and approximate AG linkage, matching the current scene.

    TCP = midpoint of the two CAD inner-pad reference points. Its axes are the
    AG base axes (+X closure, +Z along fingers), exactly as ``tcp_samples`` uses.
    ``forward`` and ``inverse`` use *commanded opening in metres*, not Robotiq
    finger angles. Do not call inherited Robotiq-specific width methods.
    """

    def __init__(self, asset: str | Path = DEFAULT_ASSET):
        from pxr import Usd, UsdGeom, UsdPhysics
        self.asset = Path(asset).resolve()
        stage = Usd.Stage.Open(str(self.asset))
        if stage is None:
            raise ValueError(f'Cannot open AG asset: {self.asset}')
        root = str(stage.GetDefaultPrim().GetPath())
        joint_prims = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}

        def read_joint(prim):
            joint = UsdPhysics.Joint(prim)
            parents, children = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if len(parents) != 1 or len(children) != 1:
                raise ValueError(f'Expected two joint bodies: {prim.GetPath()}')
            axis = np.zeros(3)
            if prim.IsA(UsdPhysics.RevoluteJoint):
                axis['XYZ'.index(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())] = 1.
            return _Joint(prim.GetName(), str(parents[0]), str(children[0]),
                          _joint_frame(joint, 0), np.linalg.inv(_joint_frame(joint, 1)), axis)

        self._joints, limits = [], []
        parent = root + '/base_link'
        for name in JOINT_NAMES:
            prim = joint_prims[name]
            joint = read_joint(prim)
            if joint.parent != parent:
                raise ValueError(f'Unexpected UR3 joint chain: {name}')
            parent = joint.child
            self._joints.append(joint)
            revolute = UsdPhysics.RevoluteJoint(prim)
            limits.append(np.deg2rad([revolute.GetLowerLimitAttr().Get(), revolute.GetUpperLimitAttr().Get()]))
        self.limits = np.asarray(limits)
        mount = read_joint(joint_prims['mount_joint'])
        if mount.parent != parent or mount.child != root + '/AG105145/base':
            raise ValueError('Expected current AG mount at wrist_3_link')
        self._mount = mount.relative(0.)
        self._gripper_base = root + '/AG105145/base'
        self._ag_joints = [read_joint(joint_prims[name]) for name in (
            'left_main_joint', 'left_tip_joint', 'right_main_joint', 'right_tip_joint')]
        self._pad_centers = []
        for name, part, inner_max in [('left_tip', 1, True), ('right_tip', 24, False)]:
            body_path = root + '/AG105145/' + name
            prim = stage.GetPrimAtPath(body_path + f'/part_{part:03}')
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
            # Authoring currently has identity pad-mesh local transforms. Include
            # any future transform rather than assuming points are body-local.
            body_world = _usd_matrix(UsdGeom.Xformable(stage.GetPrimAtPath(body_path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            mesh_world = _usd_matrix(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            local = np.linalg.inv(body_world) @ mesh_world
            if not np.allclose(local, np.eye(4), atol=1e-7):
                raise ValueError('AG pad has a nonidentity transform; update the scene TCP sampler too')
            point = (points.min(0) + points.max(0)) / 2.
            point[0] = points[:, 0].max() if inner_max else points[:, 0].min()
            self._pad_centers.append((body_path, point))
        self.command_width_limits = np.array([0., .145])
        self.opening_width_limits = np.array([self.actual_opening(0.), self.actual_opening(.145)])
        base_world = _usd_matrix(UsdGeom.Xformable(stage.GetPrimAtPath(root + '/base_link')).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        wrist_world = _usd_matrix(UsdGeom.Xformable(stage.GetPrimAtPath(parent)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        zero_error = float(np.max(np.abs(np.linalg.inv(base_world) @ wrist_world - self.forward_wrist(np.zeros(6)))))
        if zero_error > 2e-5:
            raise ValueError(f'AG asset zero-pose arm FK mismatch: {zero_error}')
        self.calibration = {
            'asset': str(self.asset), 'asset_sha256': hashlib.sha256(self.asset.read_bytes()).hexdigest(),
            'joint_names': list(JOINT_NAMES), 'joint_limits_rad': self.limits.tolist(),
            'tcp_position': 'Midpoint of inner-surface CAD pad reference points; same as RealWorkbench.tcp_samples',
            'tcp_axes': 'AG base axes: +X closure, +Z along fingers; +Y completes right-handed frame',
            'command_width_limits_m': self.command_width_limits.tolist(),
            'actual_opening_limits_m': self.opening_width_limits.tolist(),
            'usd_zero_pose_matrix_error': zero_error,
            'physics_model': 'Current approximate AG driven linkage, not calibrated real gripper dynamics',
        }

    def _ag_contacts(self, command_width):
        angle = command_width_to_angle(float(command_width))
        poses = {self._gripper_base: np.eye(4)}
        for joint, q in zip(self._ag_joints, [angle, -angle, -angle, angle], strict=True):
            poses[joint.child] = poses[joint.parent] @ joint.relative(q)
        return np.array([poses[path][:3, :3] @ point + poses[path][:3, 3] for path, point in self._pad_centers])

    def actual_opening(self, command_width):
        points = self._ag_contacts(command_width)
        return float(points[1, 0] - points[0, 0])

    def command_from_opening(self, opening, *, clip=False):
        target = float(opening)
        if not np.isfinite(target):
            raise ValueError('Opening must be finite')
        low, high = self.opening_width_limits
        if not clip and not low - 1e-7 <= target <= high + 1e-7:
            raise ValueError(f'Opening {target} outside simulated AG range {low, high}')
        target = float(np.clip(target, low, high))
        if target <= low + 1e-10:
            return 0.
        if target >= high - 1e-10:
            return .145
        return float(brentq(lambda value: self.actual_opening(value) - target, 0., .145, xtol=1e-10))

    def tcp_in_gripper(self, command_width=.12):
        transform = np.eye(4)
        transform[:3, 3] = self._ag_contacts(command_width).mean(0)
        return transform

    def tool_transform(self, command_width=.12):
        return self._mount @ self.tcp_in_gripper(command_width)

    def forward(self, joints, command_width=.12):
        return self.forward_wrist(joints) @ self.tool_transform(command_width)

    def inverse(self, target, seed, command_width=.12, **kwargs):
        return super().inverse(target, seed, finger_angle=command_width, **kwargs)

    def pose_geometry(self, target, command_width=.12):
        """Necessary shoulder-cylinder check for this installed UR3 USD chain."""
        target = _transform(target, 'target')
        wrist = target @ np.linalg.inv(self.tool_transform(command_width))
        last = self._joints[-1]
        axis_offset = last.frame_parent[:3, :3].T @ last.frame_parent[:3, 3]
        wrist_center = wrist[:3, 3] - wrist[:3, :3] @ last.inverse_frame_child[:3, :3].T @ axis_offset
        radius = float(np.linalg.norm(wrist_center[:2]))
        minimum = float(abs(self._joints[3].frame_parent[2, 3]))
        return {'wrist_center_in_base_m': wrist_center.tolist(),
                'wrist_center_radius_m': radius, 'shoulder_offset_m': minimum,
                'shoulder_cylinder_margin_m': radius - minimum,
                'necessary_condition_met': radius >= minimum - 1e-7}

    def inverse_with_restarts(self, target, seed, command_width=.12, *,
                              position_tolerance=.001, orientation_tolerance=.01,
                              max_evaluations=120, max_joint_step=None, restart_count=8):
        """Try alternate seeds after a failed full-pose solve; never drop axes.

        Equivalent angles are rewrapped toward the actual previous state, and
        continuity bounds apply to that state rather than to each restart seed.
        A failed result remains diagnostic even if its best-fit pose is finite.
        """
        reference = _vector(seed, 6, 'seed')
        target = _transform(target, 'target')
        geometry = self.pose_geometry(target, command_width)
        attempts, total_evaluations = [], 0
        def solve(start):
            nonlocal total_evaluations
            candidate = self.inverse(target, start, command_width,
                position_tolerance=position_tolerance, orientation_tolerance=orientation_tolerance,
                max_evaluations=max_evaluations)
            total_evaluations += candidate.evaluations
            q = candidate.joints.copy()
            for index, angle in enumerate(q):
                equivalents = angle + 2 * np.pi * np.arange(-2, 3)
                equivalents = equivalents[(equivalents >= self.limits[index, 0] - 1e-9) &
                                          (equivalents <= self.limits[index, 1] + 1e-9)]
                q[index] = equivalents[np.argmin(np.abs(equivalents - reference[index]))]
            step = float(np.max(np.abs(q - reference)))
            reason = []
            if candidate.position_error > position_tolerance:
                reason.append('position_residual')
            if candidate.orientation_error > orientation_tolerance:
                reason.append('orientation_residual')
            if max_joint_step is not None and step > max_joint_step:
                reason.append('joint_step_limit')
            attempts.append(IKResult(not reason, q, candidate.position_error,
                candidate.orientation_error, ','.join(reason) or 'converged', candidate.evaluations, step))
        solve(reference)
        # An exact target inside the shoulder-offset cylinder cannot be repaired
        # by choosing another numerical branch. Still preserve the first solve's
        # residual, which may lie inside the caller's explicit tolerances.
        if not attempts[0].success and geometry['shoulder_cylinder_margin_m'] >= -2 * position_tolerance:
            rng = np.random.default_rng(17)
            for index in range(restart_count):
                if index < min(4, restart_count):
                    start = reference + rng.normal(0., .45, 6)
                else:
                    start = rng.uniform(self.limits[:, 0], self.limits[:, 1])
                solve(np.clip(start, self.limits[:, 0], self.limits[:, 1]))
        valid = [a for a in attempts if a.success]
        if valid:
            best = min(valid, key=lambda a: (a.max_joint_step, np.linalg.norm(a.joints - reference)))
        else:
            best = min(attempts, key=lambda a: a.position_error / position_tolerance + a.orientation_error / orientation_tolerance)
        result = IKResult(best.success, best.joints, best.position_error, best.orientation_error,
                          best.reason, total_evaluations, best.max_joint_step)
        return result, {'attempt_count': len(attempts), 'recovered': not attempts[0].success and result.success,
                        'geometry': geometry}

    def inverse_position(self, target, seed, command_width=.12, position_tolerance=.001,
                         max_evaluations=100, max_joint_step=None):
        """Preserve position, choosing the redundant pose close to the last seed."""
        target = _transform(target, 'target')
        seed = _vector(seed, 6, 'seed')
        if np.any(seed < self.limits[:, 0] - 1e-9) or np.any(seed > self.limits[:, 1] + 1e-9):
            raise ValueError('Seed outside UR3 limits')
        tool = self.tool_transform(command_width)
        def residual(q):
            current = self.forward_wrist(q) @ tool
            return np.r_[current[:3, 3] - target[:3, 3], 1e-5 * (q - seed)]
        solution = least_squares(residual, np.clip(seed, self.limits[:, 0], self.limits[:, 1]),
                                 bounds=(self.limits[:, 0], self.limits[:, 1]), max_nfev=max_evaluations,
                                 ftol=1e-10, xtol=1e-10, gtol=1e-10)
        q = solution.x.copy()
        current = self.forward_wrist(q) @ tool
        error = float(np.linalg.norm(current[:3, 3] - target[:3, 3]))
        rotation_error = float(Rotation.from_matrix(current[:3, :3] @ target[:3, :3].T).magnitude())
        step = float(np.max(np.abs(q - seed)))
        reasons = []
        if error > position_tolerance:
            reasons.append('position_residual')
        if max_joint_step is not None and step > max_joint_step:
            reasons.append('joint_step_limit')
        if not np.isfinite(q).all() or np.any(q < self.limits[:, 0] - 1e-8) or np.any(q > self.limits[:, 1] + 1e-8):
            reasons.append('joint_limits_or_nonfinite')
        return IKResult(not reasons, q, error, rotation_error, ','.join(reasons) or 'converged_position_only',
                        int(solution.nfev), step)


@dataclass
class RetargetResult:
    actions: np.ndarray
    report: dict
    achieved_tcp_table: np.ndarray
    success_mask: np.ndarray

    def __iter__(self):
        # Convenient unpacking: actions, report = retargeter.retarget(...).
        yield self.actions
        yield self.report


class PoseRetargeter:
    """Independent paired-scene layout binding; instantiate before worker use."""

    def __init__(self, layout=None, preview=None, *, asset=DEFAULT_ASSET,
                 base_poses_table=None, seed_actions=None):
        self.layout = self._read(layout, ROOT / 'real_setup/measured_layout.json')
        self.preview = self._read(preview, ROOT / 'real_setup/preview_layout.json')
        self.model = AGKinematics(asset)
        if base_poses_table is None:
            sep = self.layout['measurements']['robot_base_center_separation_m']
            offset = np.asarray(self.layout.get('scene_adjustments', {}).get('shared_robot_translation_m', [0, 0, 0]), dtype=float)
            bases = np.repeat(np.eye(4)[None], 2, axis=0)
            bases[:, :3, :3] = Rotation.from_quat(self.preview['base_rotation_xyzw']).as_matrix()
            for index, x in enumerate([-.5 * sep, .5 * sep]):
                bases[index, :3, 3] = [x, 0., self.preview['base_plate_thickness_m']]
                bases[index, :3, 3] += offset
            self.base_poses_table = bases
        else:
            self.base_poses_table = np.asarray([_transform(p, 'base pose') for p in base_poses_table])
            if self.base_poses_table.shape != (2, 4, 4):
                raise ValueError('Expected two table-frame base poses')
        self.base_inverse = np.linalg.inv(self.base_poses_table)
        if seed_actions is None:
            seed_actions = np.array([[*q, self.preview['home_gripper_width_m']]
                                     for q in self.preview['home_arm_joints_rad']]).reshape(14)
        self.seed_actions = _vector(seed_actions, 14, 'seed actions')
        self.home_tcp_table = self.forward_actions(self.seed_actions)

    @staticmethod
    def _read(value, default):
        return json.loads(Path(default if value is None else value).read_text()) if value is None or isinstance(value, (str, Path)) else value

    def forward_actions(self, actions):
        actions = _vector(actions, 14, 'actions').reshape(2, 7)
        return np.asarray([base @ self.model.forward(a[:6], a[6]) for base, a in zip(self.base_poses_table, actions, strict=True)])

    def retarget(self, tcp_table, opening, timestamps=None, *, mode='pose', output_dir=None,
                 seed_actions=None, position_tolerance=.001, orientation_tolerance=.01,
                 max_joint_step=None, clip_opening=False, progress: Callable | None = None,
                 restart_count=8):
        """Solve without altering target positions; rejected poses have NaN actions.

        A report's ``success`` means every pose met the requested IK constraints.
        It does not imply collision-free dynamics or successful cloth folding.
        ``max_joint_step`` is optional because valid fast traces can be retimed by
        the runtime; the report always includes the speed and discontinuity data.
        No rejected best-fit pose is returned as an executable joint command.
        """
        if mode not in ('pose', 'position'):
            raise ValueError('Mode must be pose or position; position is an explicit relaxation')
        targets = np.asarray(tcp_table, dtype=float)
        widths = np.asarray(opening, dtype=float)
        if targets.ndim != 4 or targets.shape[1:] != (2, 4, 4) or not len(targets):
            raise ValueError('tcp_table must have nonempty shape [N,2,4,4]')
        count = len(targets)
        if widths.shape != (count, 2) or not np.isfinite(widths).all():
            raise ValueError('opening must be finite [N,2] metres')
        for pair in targets:
            for target in pair:
                _transform(target, 'TCP target')
        if timestamps is None:
            timestamps = np.arange(count, dtype=float) / 90.
        timestamps = np.asarray(timestamps, dtype=float)
        if timestamps.shape != (count,) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
            raise ValueError('timestamps must be finite and strictly increasing')
        current = self.seed_actions.copy() if seed_actions is None else _vector(seed_actions, 14, 'seed actions')
        seeds = current.reshape(2, 7).copy()
        actions = np.full((count, 14), np.nan)
        candidate_actions = np.full((count, 14), np.nan)
        achieved = np.full_like(targets, np.nan)
        success = np.zeros((count, 2), dtype=bool)
        pos_error, rot_error = np.full((count, 2), np.nan), np.full((count, 2), np.nan)
        joint_steps = np.full((count, 2), np.nan)
        clipping = np.zeros((count, 2), dtype=bool)
        failures, evaluations = [], 0
        restart_attempts, recovered_arm_frames = 0, 0
        geometry_failures = []
        for frame in range(count):
            for side in range(2):
                desired_width = widths[frame, side]
                low, high = self.model.opening_width_limits
                clipping[frame, side] = not low - 1e-7 <= desired_width <= high + 1e-7
                if clipping[frame, side] and not clip_opening:
                    failures.append({'frame': frame, 'side': side, 'reason': 'opening_outside_AG_range', 'opening_m': float(desired_width)})
                    continue
                command_width = self.model.command_from_opening(desired_width, clip=clip_opening)
                target_base = self.base_inverse[side] @ targets[frame, side]
                kwargs = dict(command_width=command_width, position_tolerance=position_tolerance,
                              max_joint_step=max_joint_step if frame else None)
                if mode == 'pose':
                    result, diagnostic = self.model.inverse_with_restarts(target_base, seeds[side, :6],
                        orientation_tolerance=orientation_tolerance, restart_count=restart_count, **kwargs)
                    restart_attempts += diagnostic['attempt_count'] - 1
                    recovered_arm_frames += int(diagnostic['recovered'])
                    if not diagnostic['geometry']['necessary_condition_met']:
                        geometry_failures.append({'frame': frame, 'side': side, **diagnostic['geometry']})
                        reason = result.reason if not result.success else ''
                        reason = ','.join(filter(None, (reason, 'shoulder_cylinder')))
                        # Residual tolerances must never turn an impossible
                        # exact target into an executable approximate pose.
                        result = IKResult(False, result.joints, result.position_error,
                                          result.orientation_error, reason,
                                          result.evaluations, result.max_joint_step)
                else:
                    result = self.model.inverse_position(target_base, seeds[side, :6], **kwargs)
                candidate_actions[frame, side * 7:side * 7 + 7] = [*result.joints, command_width]
                achieved[frame, side] = self.base_poses_table[side] @ self.model.forward(result.joints, command_width)
                pos_error[frame, side] = result.position_error
                rot_error[frame, side] = result.orientation_error
                joint_steps[frame, side] = result.max_joint_step
                evaluations += result.evaluations
                success[frame, side] = result.success
                if result.success:
                    actions[frame, side * 7:side * 7 + 7] = [*result.joints, command_width]
                    seeds[side] = [*result.joints, command_width]
                else:
                    failures.append({'frame': frame, 'side': side, 'reason': result.reason,
                                     'position_error_m': result.position_error,
                                     'orientation_error_rad': result.orientation_error,
                                     'max_joint_step_rad': result.max_joint_step})
            if progress and (frame % 25 == 0 or frame == count - 1):
                progress(frame + 1, count)
        arm_q = candidate_actions.reshape(count, 2, 7)[:, :, :6]
        finite = np.isfinite(arm_q).all(axis=2)
        violations = finite & np.any((arm_q < self.model.limits[None, None, :, 0] - 1e-8) |
                                    (arm_q > self.model.limits[None, None, :, 1] + 1e-8), axis=2)
        delta = np.diff(arm_q, axis=0)
        speeds = np.abs(delta / np.diff(timestamps)[:, None, None]) if count > 1 else np.empty((0, 2, 6))
        max_speed = float(np.nanmax(speeds)) if np.isfinite(speeds).any() else 0.
        gripper_angles = np.full((count, 2), np.nan)
        for frame in range(count):
            for side in range(2):
                width = candidate_actions[frame, side * 7 + 6]
                if np.isfinite(width):
                    gripper_angles[frame, side] = command_width_to_angle(width)
        gripper_speeds = np.abs(np.diff(gripper_angles, axis=0) / np.diff(timestamps)[:, None]) if count > 1 else np.empty((0, 2))
        max_gripper_speed = float(np.nanmax(gripper_speeds)) if np.isfinite(gripper_speeds).any() else 0.
        report = {
            'success': bool(success.all()), 'mode': mode, 'frame_count': count,
            'successful_arm_frames': int(success.sum()), 'total_arm_frames': count * 2,
            'frame': 'table_layout; X left-to-right, Y toward main camera, Z above tabletop',
            'position_mapping': 'identity: no scaling, shift, rotation or warp of recorded table coordinates',
            'orientation_enforced': mode == 'pose', 'position_tolerance_m': position_tolerance,
            'orientation_tolerance_rad': orientation_tolerance if mode == 'pose' else None,
            'max_position_error_m': float(np.nanmax(pos_error)) if np.isfinite(pos_error).any() else None,
            'max_orientation_error_rad': float(np.nanmax(rot_error)) if np.isfinite(rot_error).any() else None,
            'max_joint_step_rad': float(np.nanmax(joint_steps)) if np.isfinite(joint_steps).any() else None,
            'max_recorded_joint_speed_rad_s': max_speed,
            'scene_arm_velocity_limit_rad_s': 3.15,
            'minimum_uniform_retime_factor_at_3p15_rad_s': max(1., max_speed / 3.15),
            'max_recorded_gripper_joint_speed_rad_s': max_gripper_speed,
            'scene_gripper_velocity_limit_rad_s': 1.5,
            'minimum_uniform_retime_factor_combined': max(1., max_speed / 3.15, max_gripper_speed / 1.5),
            'joint_limit_violation_arm_frames': int(violations.sum()),
            'opening_clipping_requested': bool(clip_opening), 'opening_clipped_arm_frames': int(clipping.sum()) if clip_opening else 0,
            'opening_out_of_range_arm_frames': int(clipping.sum()),
            'base_poses_table': self.base_poses_table.tolist(), 'seed_actions': current.tolist(),
            'model': self.model.calibration, 'solver_evaluations': evaluations,
            'alternate_seed_attempts': restart_attempts, 'recovered_arm_frames': recovered_arm_frames,
            'shoulder_cylinder_violations': geometry_failures,
            'necessary_geometry_enforced': mode == 'pose',
            'max_joint_step_constraint_rad': max_joint_step,
            'initial_frame_exempt_from_step_constraint': True,
            'failures': failures,
            'position_error_m': pos_error.tolist(), 'orientation_error_rad': rot_error.tolist(),
            'success_mask': success.tolist(), 'joint_steps_rad': joint_steps.tolist(),
            'collision_checking': False,
            'execution_note': 'NaNs mark rejected actions and must never be commanded. Finite IK is geometric only; check playback dynamics and contacts separately.',
        }
        if output_dir is not None:
            output = Path(output_dir)
            output.mkdir(parents=True, exist_ok=True)
            path = output / f'ur3_{mode}_trajectory.npz'
            np.savez_compressed(path, actions=actions, target_tcp_table=targets, achieved_tcp_table=achieved,
                                opening_width_m=widths, timestamp=timestamps, success_mask=success,
                                position_error_m=pos_error, orientation_error_rad=rot_error,
                                diagnostic_candidate_actions=candidate_actions)
            (output / f'ur3_{mode}_retarget_report.json').write_text(json.dumps(report, indent=2) + '\n')
            report['trajectory_file'] = str(path)
        return RetargetResult(actions, report, achieved, success)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['pose', 'position'], default='pose')
    parser.add_argument('--clip-opening', action='store_true')
    args = parser.parse_args()
    data = np.load(args.recording)
    pose_key = next((key for key in ['teacher_tcp_measured_table', 'tcp_measured_table', 'tcp_table'] if key in data), None)
    width_key = next((key for key in ['teacher_opening_width_m', 'opening_width_m', 'opening'] if key in data), None)
    time_key = next((key for key in ['timestamp', 'timestamps', 'time_s', 'time'] if key in data), None)
    if pose_key is None or width_key is None:
        raise ValueError(f'Recording lacks teacher table poses or openings: {data.files}')
    result = PoseRetargeter().retarget(data[pose_key], data[width_key], data[time_key] if time_key else None,
                                     mode=args.mode, output_dir=args.output, clip_opening=args.clip_opening)
    print(json.dumps({key: result.report[key] for key in ('success', 'mode', 'frame_count', 'max_position_error_m',
                     'max_orientation_error_rad', 'max_joint_step_rad', 'minimum_uniform_retime_factor_at_3p15_rad_s')}, indent=2))
    return 0 if result.report['success'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
