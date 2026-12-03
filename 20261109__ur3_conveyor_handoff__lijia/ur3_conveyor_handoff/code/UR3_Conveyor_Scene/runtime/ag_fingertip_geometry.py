"""CPU-only DH AG-105-145 distal-finger geometry and TCP reference calibration.

Widths are AG *commands* in metres, as in ``AGKinematics``.  Returned finger
points are in the existing inner-pad-midpoint TCP frame: +X closes the jaws,
+Z points along the fingers.  The new reference is the plane through the most
forward selected CAD vertex, perpendicular to +Z.  This changes the reference
point only; it is not a world-Z trajectory lift or a collision-free certificate.

All meshes belonging to left_tip/right_tip are selected, including the contact
pads and their distal support/hardware.  Base and proximal linkage are excluded.
No Kit, GPU, simulated/physical robot, or network is started by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from ag_trajectory_retarget import AGKinematics, command_width_to_angle


def _apply(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Column-vector pose applied to an Nx3 array of row-stored points."""
    return points @ pose[:3, :3].T + pose[:3, 3]


def _validate_pose(value, name: str) -> np.ndarray:
    pose = np.asarray(value, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f'{name} must be a finite 4x4 transform')
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError(f'{name} has an invalid homogeneous row')
    if not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError(f'{name} must have a rigid, unscaled rotation')
    if np.linalg.det(pose[:3, :3]) < 0:
        raise ValueError(f'{name} rotation must be right-handed')
    return pose


class AGFingerGeometry:
    """Read exact CAD mesh vertices once, then use the existing AG linkage FK.

    ``body_meshes`` is a tuple of dictionaries with ``body``, ``path``,
    ``points_body`` (Nx3), ``side``, and collision/material metadata.  It can be
    used with measured rigid-body poses without assuming ideal joint tracking.
    ``body_points`` maps each tip body path to its concatenated local vertices.
    Pose dictionaries use asset paths; callers must map runtime body names.
    """

    def __init__(self, model: AGKinematics | None = None):
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

        self.model = AGKinematics() if model is None else model
        stage = Usd.Stage.Open(str(self.model.asset))
        if stage is None:
            raise ValueError(f'Cannot open {self.model.asset}')
        ag_root = self.model._gripper_base.rsplit('/', 1)[0]
        self.body_paths = {side: f'{ag_root}/{side}_tip' for side in ('left', 'right')}
        self.body_meshes = []
        self.body_points = {}
        for side, body_path in self.body_paths.items():
            body = stage.GetPrimAtPath(body_path)
            if not body:
                raise ValueError(f'Missing distal finger body: {body_path}')
            body_world = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()), dtype=float).T
            selected = []
            for prim in Usd.PrimRange(body):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
                if points.ndim != 2 or points.shape[1] != 3 or not len(points):
                    raise ValueError(f'Invalid mesh points: {prim.GetPath()}')
                mesh_world = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()), dtype=float).T
                points_body = _apply(points, np.linalg.inv(body_world) @ mesh_world)
                collision = prim.HasAPI(UsdPhysics.CollisionAPI) and bool(
                    UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
                approximation = (str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
                                 if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else None)
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                path = str(prim.GetPath())
                points_body.setflags(write=False)
                record = dict(side=side, body=body_path, path=path,
                              points_body=points_body,
                              collision_enabled=collision,
                              collision_approximation=approximation,
                              material_path=str(material.GetPath()) if material else None,
                              role='contact_pad' if prim.GetName() in ('part_001', 'part_024')
                                   else 'distal_finger_support_or_hardware')
                self.body_meshes.append(record)
                selected.append(points_body)
            if not selected:
                raise ValueError(f'No selected geometry: {body_path}')
            self.body_points[body_path] = np.concatenate(selected)
            self.body_points[body_path].setflags(write=False)
        self.body_meshes = tuple(self.body_meshes)
        self.metadata = {
            'asset': str(self.model.asset),
            'asset_sha256': hashlib.sha256(self.model.asset.read_bytes()).hexdigest(),
            'frame': 'Old inner-pad midpoint TCP; AG base axes, +Z along fingers, +X closure',
            'selection': 'All CAD meshes on left_tip/right_tip; exclude base and proximal arms',
            'front_plane_rule': 'Maximum +Z over both complete distal-finger CAD assemblies',
            'reference_transform': 'T_new = T_old @ Trans(0, 0, extent(command_width))',
            'mesh_count': len(self.body_meshes),
            'meshes': [self._mesh_metadata(m) for m in self.body_meshes],
            'limits': [
                'Current AG driven linkage is approximate, not calibrated real gripper dynamics.',
                'CAD visual meshes without enabled CollisionAPI do not produce simulation contacts.',
                'Enabled AG convexHull extrema are preserved by the hull, but cooked contact/rest offsets are not included.',
                'Aligns the most-forward planes; it does not establish equal shape, contact patch, or table clearance.',
            ],
        }

    @staticmethod
    def _mesh_metadata(mesh):
        return {k: v for k, v in mesh.items() if k != 'points_body'} | {
            'vertex_count': len(mesh['points_body']),
            'bounds_body_m': [mesh['points_body'].min(0).tolist(), mesh['points_body'].max(0).tolist()],
        }

    def body_poses_in_gripper(self, command_width: float) -> dict[str, np.ndarray]:
        angle = command_width_to_angle(float(command_width))
        poses = {self.model._gripper_base: np.eye(4)}
        for joint, q in zip(self.model._ag_joints, [angle, -angle, -angle, angle], strict=True):
            poses[joint.child] = poses[joint.parent] @ joint.relative(q)
        return poses

    def old_tcp_in_gripper(self, command_width: float) -> np.ndarray:
        return self.model.tcp_in_gripper(float(command_width)).copy()

    def finger_points_in_gripper(self, command_width: float) -> dict[str, np.ndarray]:
        poses = self.body_poses_in_gripper(command_width)
        return {side: _apply(self.body_points[body], poses[body])
                for side, body in self.body_paths.items()}

    def finger_points(self, command_width: float) -> dict[str, np.ndarray]:
        """Complete left/right distal assemblies in the old canonical TCP frame."""
        old_tcp = self.old_tcp_in_gripper(command_width)
        inverse = np.linalg.inv(old_tcp)
        return {side: _apply(points, inverse)
                for side, points in self.finger_points_in_gripper(command_width).items()}

    def extent(self, command_width: float) -> float:
        return max(float(p[:, 2].max()) for p in self.finger_points(command_width).values())

    @staticmethod
    def _point_details(points: Mapping[str, np.ndarray]) -> dict:
        sides = {side: {'minimum_m': p.min(0).tolist(), 'maximum_m': p.max(0).tolist(),
                        'forward_extent_m': float(p[:, 2].max()), 'vertex_count': len(p)}
                 for side, p in points.items()}
        d = max(s['forward_extent_m'] for s in sides.values())
        for side in sides.values():
            side['front_plane_z_after_shift_m'] = side['forward_extent_m'] - d
        return {'extent_m': d, 'per_finger': sides,
                'front_plane_asymmetry_m': abs(sides['left']['forward_extent_m'] -
                                               sides['right']['forward_extent_m']),
                'both_fingers_individually_on_front_plane':
                    all(abs(s['forward_extent_m'] - d) <= 1e-8 for s in sides.values())}

    def details(self, command_width: float) -> dict:
        result = self._point_details(self.finger_points(command_width))
        result['command_width_m'] = float(command_width)
        result['actual_opening_m'] = self.model.actual_opening(command_width)
        result['old_tcp_position_in_gripper_m'] = self.old_tcp_in_gripper(command_width)[:3, 3].tolist()
        poses = self.body_poses_in_gripper(command_width)
        inv_tcp = np.linalg.inv(self.old_tcp_in_gripper(command_width))
        result['per_mesh_forward_extent_m'] = {
            mesh['path']: float(_apply(mesh['points_body'], inv_tcp @ poses[mesh['body']])[:, 2].max())
            for mesh in self.body_meshes}
        result['front_plane_meshes'] = [path for path, value in result['per_mesh_forward_extent_m'].items()
                                       if abs(value - result['extent_m']) < 1e-8]
        return result

    def shifted_tcp(self, old_tcp, command_width: float) -> np.ndarray:
        """Same orientation, reference origin moved along its own forward axis."""
        shifted = _validate_pose(old_tcp, 'old_tcp').copy()
        shifted[:3, 3] += shifted[:3, :3] @ np.array([0., 0., self.extent(command_width)])
        return shifted

    def frontplane_tcp_in_gripper(self, command_width: float) -> np.ndarray:
        return self.shifted_tcp(self.old_tcp_in_gripper(command_width), command_width)

    def finger_points_at_frontplane(self, frontplane_pose, command_width: float) -> dict[str, np.ndarray]:
        """World/table geometry for a specified new reference pose (no IK)."""
        pose = _validate_pose(frontplane_pose, 'frontplane_pose')
        points = self.finger_points(command_width)
        shift = np.array([0., 0., max(p[:, 2].max() for p in points.values())])
        return {side: _apply(p - shift, pose) for side, p in points.items()}

    def measured_details(self, body_poses: Mapping[str, np.ndarray]) -> dict:
        """Actual-state calibration, using measured AG base and both tip poses.

        Each pose is a world/table 4x4 rigid transform keyed by the corresponding
        asset body path.  No commanded joint angle or parallel-jaw assumption is
        used here.  Old midpoint uses the same two inner-pad references as FK.
        """
        poses = {path: _validate_pose(body_poses[path], path)
                 for path in [self.model._gripper_base, *self.body_paths.values()]}
        contacts = [_apply(point[None], poses[path])[0] for path, point in self.model._pad_centers]
        old = poses[self.model._gripper_base].copy()
        old[:3, 3] = np.mean(contacts, axis=0)
        inverse = np.linalg.inv(old)
        points = {side: _apply(self.body_points[path], inverse @ poses[path])
                  for side, path in self.body_paths.items()}
        result = self._point_details(points)
        new = old.copy()
        new[:3, 3] += old[:3, 2] * result['extent_m']
        result['old_tcp'] = old
        result['frontplane_tcp'] = new
        result['finger_points_old_tcp'] = points
        return result


def audit_source(source: str | Path, output: str | Path) -> dict:
    source, output = Path(source).resolve(), Path(output).resolve()
    data = np.load(source, allow_pickle=False)
    openings = np.asarray(data['opening_width_m'], dtype=float)
    if openings.ndim != 2 or openings.shape[1] != 2:
        raise ValueError('Expected source opening_width_m shape [frames, 2]')
    geometry = AGFingerGeometry()
    commands = np.array([[geometry.model.command_from_opening(w) for w in row] for row in openings])
    offsets, per_finger, pad_extents = np.empty_like(commands), np.empty((*commands.shape, 2)), np.empty((*commands.shape, 2))
    roundtrip, measured_error = [], []
    for index in np.ndindex(commands.shape):
        command = float(commands[index])
        details = geometry.details(command)
        offsets[index] = details['extent_m']
        per_finger[index] = [details['per_finger'][side]['forward_extent_m'] for side in ('left', 'right')]
        pad_extents[index] = [next(v for k, v in details['per_mesh_forward_extent_m'].items()
                                   if k.endswith('/' + part)) for part in ('part_001', 'part_024')]
        roundtrip.append(abs(geometry.model.actual_opening(command) - openings[index]))
        measured = geometry.measured_details(geometry.body_poses_in_gripper(command))
        measured_error.append(abs(measured['extent_m'] - details['extent_m']))
    after = per_finger - offsets[..., None]
    report = {
        'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'operation': 'CPU-only reference calibration; no source/target/IK/simulator state was changed',
        'geometry': geometry.metadata,
        'sample_shape': list(commands.shape),
        'source_opening_range_m': [float(openings.min()), float(openings.max())],
        'command_width_range_m': [float(commands.min()), float(commands.max())],
        'extent_range_m': [float(offsets.min()), float(offsets.max())],
        'maximum_left_right_front_asymmetry_m': float(np.max(np.abs(np.diff(per_finger, axis=-1)))),
        'all_tip_geometry_vs_pad_only_extent_max_difference_m': float(np.max(np.abs(per_finger - pad_extents))),
        'max_abs_each_finger_front_z_after_reference_shift_m': float(np.max(np.abs(after))),
        'both_fingers_individually_on_front_plane_all_samples': bool(np.max(np.abs(after)) <= 1e-8),
        'opening_roundtrip_max_error_m': float(max(roundtrip)),
        'command_vs_measured_pose_api_max_extent_error_m': float(max(measured_error)),
        'first_frame': [geometry.details(float(command)) for command in commands[0]],
        'interpretation': 'This AG asset has two equally forward finger pads at the sampled openings. SO may have unequal fixed/moving-finger extents; matching both grippers maximum plane does not necessarily match each corresponding finger.',
        'world_lowest_point': 'Depends on the full chosen frontplane pose/orientation and transverse shape. Use finger_points_at_frontplane after SO reference calibration; equality of maximum +Z is not equality of world minimum Z.',
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'ag_geometry_audit.npz', command_width_m=commands,
                        source_opening_width_m=openings, old_tcp_to_frontplane_offset_m=offsets,
                        per_finger_extent_m=per_finger, pad_only_extent_m=pad_extents,
                        per_finger_front_z_after_shift_m=after)
    (output / 'ag_geometry_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path,
                        default=root / 'restored-teacher61-20261018/trial-seed2/teacher_trajectory.npz')
    parser.add_argument('--output', type=Path,
                        default=root / 'restored-ur3-replay-20261018/finger-reference-calibration')
    args = parser.parse_args()
    result = audit_source(args.source, args.output)
    print(json.dumps({k: v for k, v in result.items() if k not in ('geometry', 'first_frame')}, indent=2))
