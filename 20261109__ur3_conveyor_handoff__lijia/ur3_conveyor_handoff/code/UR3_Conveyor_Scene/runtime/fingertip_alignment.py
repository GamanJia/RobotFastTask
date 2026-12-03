"""CPU geometry calibration of the SO-ARM101 distal finger reference plane.

The new origin preserves the old TCP's X/Y coordinates and orientation, and
moves along its local +Z to the most distal vertex of either selected finger.
This is a visible-material reference, not a claim about cloth contact or the
PhysX capsule boundary. No simulator import or source-trajectory mutation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from retarget_source import SO101Kinematics, _rotation_z


ROOT = Path(__file__).resolve().parent
DEFAULT_ASSET = ROOT / 'assets/scene/robots/lerobot/so101_follower_good.usd'
DEFAULT_SOURCE = ROOT / 'restored-teacher61-20261018/trial-seed2/teacher_trajectory.npz'


def _matrix(xformable):
    from pxr import Usd
    return np.asarray(xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float).T


def _transform_points(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


class SOFingerGeometry:
    """Selected finger material in the original canonical TCP coordinates.

    ``q`` accepts a scalar gripper angle in radians or one six-joint SO state.
    ``finger_points(q)`` returns a dict with fixed/moving N-by-3 point arrays.
    The fixed finger shares a CAD part with its wrist bracket. Including the
    whole part avoids an invented crop plane; its distal support point is on
    the finger. The separate servo mesh is explicitly excluded.
    """

    def __init__(self, asset=DEFAULT_ASSET):
        from pxr import Usd, UsdGeom, UsdPhysics, Sdf
        self.asset = Path(asset).resolve()
        self.kinematics = SO101Kinematics()
        stage = Usd.Stage.Open(str(self.asset))
        root = str(stage.GetDefaultPrim().GetPath())
        self.paths = {
            'fixed': root + '/gripper/visuals/wrist_roll_follower_so101_v1/mesh',
            'moving': root + '/jaw/visuals/moving_jaw_so101_v1/mesh',
        }
        self.body_paths = {'fixed': root + '/gripper', 'moving': root + '/jaw'}
        self.body_points = {}
        self.mesh_details = {}
        for name, path in self.paths.items():
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
            body = UsdGeom.Xformable(stage.GetPrimAtPath(self.body_paths[name]))
            mesh_to_body = np.linalg.inv(_matrix(body)) @ _matrix(mesh)
            points = _transform_points(mesh_to_body, np.asarray(mesh.GetPointsAttr().Get(), dtype=float))
            self.body_points[name] = np.unique(points, axis=0)
            self.mesh_details[name] = {
                'path': path, 'body': self.body_paths[name],
                'unique_vertex_count': len(self.body_points[name]),
                'body_local_bounds_m': [points.min(0).tolist(), points.max(0).tolist()],
                'mesh_to_body': mesh_to_body.tolist(),
            }
        self.capsules = {}
        # Parsing the body ranges includes parent rigid bodies and therefore
        # returns body-local shape transforms. The parser warns that the
        # CollisionAPI on the /collisions Xforms is not a supported GPrim.
        parsed = UsdPhysics.LoadUsdPhysicsFromRange(stage, [Sdf.Path(root)])
        parsed_capsules = {}
        for object_type, (paths, descriptions) in parsed.items():
            if object_type == UsdPhysics.ObjectType.CapsuleShape:
                parsed_capsules = {str(path): desc for path, desc in zip(paths, descriptions)}
        for name, body_path in self.body_paths.items():
            path = body_path + '/Capsule'
            capsule = UsdGeom.Capsule(stage.GetPrimAtPath(path))
            body = UsdGeom.Xformable(stage.GetPrimAtPath(body_path))
            local = np.linalg.inv(_matrix(body)) @ _matrix(capsule)
            scales = np.linalg.norm(local[:3, :3], axis=0)
            rotation = local[:3, :3] / scales
            desc = parsed_capsules[path]
            self.capsules[name] = {
                'path': path, 'body': body_path,
                'authored_matrix_body': local,
                'authored_radius': float(capsule.GetRadiusAttr().Get()),
                'authored_half_height': float(capsule.GetHeightAttr().Get()) / 2,
                'axis_index': 'XYZ'.index(capsule.GetAxisAttr().Get()),
                'parsed_radius_m': float(desc.radius),
                'parsed_half_height_m': float(desc.halfHeight),
                'body_rotation': rotation, 'body_position': local[:3, 3],
                'authored_scales': scales,
            }
        self.provenance = {
            'asset': str(self.asset), 'asset_sha256': hashlib.sha256(self.asset.read_bytes()).hexdigest(),
            'definition': 'old_TCP @ Translation(0,0,max(selected visible finger vertices in old TCP local +Z))',
            'axis': 'old canonical +Z along fingers; unchanged old X/Y origin and orientation',
            'selection': self.mesh_details,
            'excluded': root + '/gripper/visuals/sts3215_03a_v1/mesh (servo motor)',
            'selection_limit': 'Fixed finger and wrist bracket are one CAD mesh; the whole mesh is included, without an arbitrary distal cut.',
            'physics_geometry': 'USD physics parser identifies the fixed and moving Capsules; CollisionAPI on non-GPrim /collisions Xforms is rejected by that parser.',
            'physics_limit': 'Parsed capsule dimensions are offline USD descriptors, not an independently measured PhysX 6.1 runtime shape. Nonuniform capsule scale warnings occur in the recorded teacher run.',
        }

    @staticmethod
    def _angle(q):
        value = np.asarray(q, dtype=float)
        if value.shape == (6,):
            value = value[5]
        if value.shape != () or not np.isfinite(value):
            raise ValueError('q must be a finite scalar gripper angle or six-joint SO state')
        return float(value)

    def _body_to_tcp(self, q):
        q = self._angle(q)
        inverse_tcp = np.linalg.inv(self.kinematics.tool_transform(q))
        return {'fixed': inverse_tcp,
                'moving': inverse_tcp @ self.kinematics.gripper_origin @ _rotation_z(q)}

    def finger_points(self, q):
        transforms = self._body_to_tcp(q)
        return {name: _transform_points(transforms[name], points)
                for name, points in self.body_points.items()}

    def extent(self, q):
        """Furthest selected material projection along old TCP local +Z, metres."""
        return max(float(points[:, 2].max()) for points in self.finger_points(q).values())

    def shifted_tcp(self, old_tcp, q):
        matrix = np.asarray(old_tcp, dtype=float)
        if matrix.shape != (4, 4):
            raise ValueError('old_tcp must have shape (4,4)')
        result = matrix.copy()
        result[:3, 3] += result[:3, :3] @ np.array([0., 0., self.extent(q)])
        return result

    def measured_reference(self, gripper_world, jaw_world, old_tcp_world):
        """Build the plane directly from two measured body poses, without q/FK.

        The old recorded reference supplies only the origin's preserved X/Y
        and canonical orientation. Each finger's vertices are transformed by
        its own independently recorded rigid-body pose.
        """
        old = np.asarray(old_tcp_world, dtype=float)
        bodies = {'fixed': np.asarray(gripper_world, dtype=float),
                  'moving': np.asarray(jaw_world, dtype=float)}
        points = {name: _transform_points(bodies[name], values)
                  for name, values in self.body_points.items()}
        projections = {name: (values-old[:3, 3]) @ old[:3, :3]
                       for name, values in points.items()}
        fronts = {name: float(values[:, 2].max()) for name, values in projections.items()}
        distance = max(fronts.values())
        new = old.copy()
        new[:3, 3] += new[:3, :3] @ np.array([0., 0., distance])
        return {'tcp_world': new, 'extent_m': distance, 'finger_front_m': fronts,
                'visual_min_height_world_m': min(float(p[:, 2].min()) for p in points.values())}

    def capsule_extents(self, q):
        """Exact support of authored scaled capsule vs parsed round capsule."""
        transforms = self._body_to_tcp(q)
        result = {}
        for name, capsule in self.capsules.items():
            transform = transforms[name]
            authored = transform @ capsule['authored_matrix_body']
            row = authored[2, :3]
            axis = capsule['axis_index']
            authored_support = (authored[2, 3] + abs(row[axis]) * capsule['authored_half_height']
                                + np.linalg.norm(row) * capsule['authored_radius'])
            rotation = transform[:3, :3] @ capsule['body_rotation']
            center = _transform_points(transform, capsule['body_position'][None])[0]
            parsed_support = (center[2] + abs(rotation[2, axis]) * capsule['parsed_half_height_m']
                              + capsule['parsed_radius_m'])
            result[name] = {'authored_scaled_capsule_front_m': float(authored_support),
                            'usd_parsed_round_capsule_front_m': float(parsed_support)}
        return result

    def details(self, q):
        points = self.finger_points(q)
        tips = {name: values[int(np.argmax(values[:, 2]))] for name, values in points.items()}
        fronts = {name: float(tip[2]) for name, tip in tips.items()}
        distance = max(fronts.values())
        return {
            'gripper_angle_rad': self._angle(q), 'offset_local_z_m': distance,
            'finger_front_old_tcp_m': fronts,
            'front_vertex_old_tcp_m': {k: v.tolist() for k, v in tips.items()},
            'finger_front_new_tcp_m': {k: v-distance for k, v in fronts.items()},
            'finger_front_asymmetry_m': abs(fronts['fixed']-fronts['moving']),
            'both_fingers_at_reference_plane': bool(abs(fronts['fixed']-fronts['moving']) <= 1e-6),
            'capsules': self.capsule_extents(q),
        }


def audit_source(source=DEFAULT_SOURCE):
    geometry = SOFingerGeometry()
    source = Path(source)
    data = np.load(source, allow_pickle=False)
    states = data['joint_state_rad'].reshape(-1, 2, 6)
    tcp = data['tcp_measured_table']
    rows = []
    for frame, (pair, poses) in enumerate(zip(states, tcp)):
        for side, (joints, old_tcp) in enumerate(zip(pair, poses)):
            row = geometry.details(joints)
            table_points = {k: _transform_points(old_tcp, p) for k, p in geometry.finger_points(joints).items()}
            new_tcp = geometry.shifted_tcp(old_tcp, joints)
            residual = max(float(p[:, 2].max()-row['offset_local_z_m'])
                           for p in geometry.finger_points(joints).values())
            if abs(residual) > 1e-12:
                raise AssertionError('New reference failed zero forward-extension construction')
            row.update(frame=frame, side=['left', 'right'][side],
                       old_tcp_height_table_m=float(old_tcp[2, 3]),
                       new_tcp_height_table_m=float(new_tcp[2, 3]),
                       finger_visual_min_height_table_m={k: float(p[:, 2].min()) for k, p in table_points.items()},
                       new_front_extension_residual_m=residual)
            rows.append(row)
    offsets = np.asarray([r['offset_local_z_m'] for r in rows])
    minima = np.asarray([min(r['finger_visual_min_height_table_m'].values()) for r in rows])
    worst = int(np.argmin(minima))
    # Meaningful invariants: a rigid change of world frame must commute with
    # calibration; changing world height must not affect local offset.
    transform = np.eye(4)
    transform[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    transform[:3, 3] = [.3, -.2, 1.7]
    covariance_error = float(np.max(np.abs(
        geometry.shifted_tcp(transform @ tcp[0, 0], states[0, 0])
        - transform @ geometry.shifted_tcp(tcp[0, 0], states[0, 0]))))
    if covariance_error > 1e-12:
        raise AssertionError('Geometry calibration is not rigid-transform equivariant')
    return {
        'provenance': geometry.provenance,
        'source_path': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_frame_count': len(states), 'source_unchanged': True,
        'offset_local_z_range_m': [float(offsets.min()), float(offsets.max())],
        'max_finger_asymmetry_m': max(r['finger_front_asymmetry_m'] for r in rows),
        'visual_material_below_table_arm_frames': int(np.count_nonzero(minima < -1e-6)),
        'worst_visual_material_height_table_m': float(minima[worst]),
        'worst_visual_row': rows[worst],
        'new_reference_plane_below_table_arm_frames': sum(r['new_tcp_height_table_m'] < -1e-6 for r in rows),
        'capsule_dimensions': {name: {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                     for k, v in capsule.items()}
                               for name, capsule in geometry.capsules.items()},
        'verification': {'max_new_forward_extension_m': max(abs(r['new_front_extension_residual_m']) for r in rows),
                         'rigid_transform_covariance_error': covariance_error,
                         'meaning': 'Zero extension is the maximum over both visible fingers. A single origin generally cannot make each finger independently terminate at zero because the moving finger pivots.'},
        'opening_samples': [geometry.details(np.deg2rad(v)) for v in [-10, 0, 30, 60, 90, 100]],
        'rows': rows,
    }


def audit_measured_source(source=DEFAULT_SOURCE, output_dir=None):
    """Independently validate all new reference poses against saved body poses."""
    from scipy.spatial.transform import Rotation
    from retarget_source import FIXED_CONTACT
    geometry = SOFingerGeometry()
    source = Path(source)
    jsonl = source.with_name('trajectory.jsonl')
    rows = [json.loads(line) for line in jsonl.read_text().splitlines()]
    data = np.load(source, allow_pickle=False)
    count = len(rows)
    if count != len(data['time_s']):
        raise ValueError('Saved JSONL/NPZ frame counts differ')
    actual_world = np.zeros((count, 2, 4, 4))
    actual_table = np.zeros_like(actual_world)
    kinematic_table = np.zeros_like(actual_world)
    position_errors = np.zeros((count, 2))
    midpoint_errors = np.zeros((count, 2))
    minima = np.zeros((count, 2))
    extents = np.zeros((count, 2))
    for frame, row in enumerate(rows):
        if row['control_step'] != frame:
            raise ValueError('Source JSONL steps are not contiguous')
        joints = np.asarray(row['joint_state_rad']).reshape(2, 6)
        for side, bodies in enumerate(row['rigid_bodies']):
            old_world = np.asarray(row['tcp_measured_world'][side])
            old_table = np.asarray(row['tcp_measured_table'][side])
            if not np.array_equal(old_table, data['tcp_measured_table'][frame, side]):
                raise ValueError('Recorded JSONL/NPZ TCP differs')
            body_poses = {}
            for name in ('gripper', 'jaw'):
                index = bodies['names'].index(name)
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_quat(bodies['quaternion_xyzw'][index]).as_matrix()
                pose[:3, 3] = bodies['position_world_m'][index]
                body_poses[name] = pose
            measured = geometry.measured_reference(body_poses['gripper'], body_poses['jaw'], old_world)
            actual_world[frame, side] = measured['tcp_world']
            table_origin = old_world[:3, 3]-old_table[:3, 3]
            actual_table[frame, side] = measured['tcp_world']
            actual_table[frame, side, :3, 3] -= table_origin
            kinematic_table[frame, side] = geometry.shifted_tcp(old_table, joints[side])
            position_errors[frame, side] = np.linalg.norm(actual_table[frame, side, :3, 3]
                                                         -kinematic_table[frame, side, :3, 3])
            references = [_transform_points(body_poses['gripper'], FIXED_CONTACT[None])[0],
                          _transform_points(body_poses['jaw'], geometry.kinematics.moving_contact[None, :3])[0]]
            midpoint_errors[frame, side] = np.linalg.norm(np.mean(references, axis=0)-old_world[:3, 3])
            minima[frame, side] = measured['visual_min_height_world_m']-table_origin[2]
            extents[frame, side] = measured['extent_m']
    worst = list(map(int, np.unravel_index(position_errors.argmax(), position_errors.shape)))
    low = list(map(int, np.unravel_index(minima.argmin(), minima.shape)))
    report = {
        'method': 'Transform selected CAD vertices with independently saved actual gripper and jaw body_link poses. Direct support calculation does not use q or robot FK. Compare with recorded measured TCP plus geometry.extent(q).',
        'source_npz': str(source), 'source_jsonl': str(jsonl),
        'source_npz_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_jsonl_sha256': hashlib.sha256(jsonl.read_bytes()).hexdigest(),
        'frame_count': count, 'arm_frame_count': count*2,
        'maximum_new_reference_position_error_m': float(position_errors.max()),
        'maximum_error_frame_side': worst,
        'maximum_old_midpoint_reconstruction_error_m': float(midpoint_errors.max()),
        'minimum_actual_visual_material_height_table_m': float(minima.min()),
        'minimum_height_frame_side': low,
        'actual_visual_below_table_arm_frames': int(np.count_nonzero(minima < -1e-6)),
        'verified_within_1micrometre': bool(position_errors.max() <= 1e-6 and midpoint_errors.max() <= 1e-6),
        'source_unchanged': True,
        'scope': 'Visible material reference only. Does not certify equivalent PhysX capsule geometry, cloth contact, or calibrated real hardware.',
    }
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output/'so_actual_reference_validation.json').write_text(json.dumps(report, indent=2)+'\n')
        np.savez_compressed(output/'so_actual_reference_validation.npz',
            actual_tcp_world=actual_world, actual_tcp_table=actual_table,
            kinematic_tcp_table=kinematic_table, new_reference_position_error_m=position_errors,
            old_midpoint_reconstruction_error_m=midpoint_errors,
            actual_visual_min_height_table_m=minima, actual_extent_m=extents,
            source_time_s=data['time_s'])
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit_source(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('offset_local_z_range_m', 'max_finger_asymmetry_m',
        'visual_material_below_table_arm_frames', 'worst_visual_material_height_table_m',
        'new_reference_plane_below_table_arm_frames', 'verification')}, indent=2))


if __name__ == '__main__':
    main()
