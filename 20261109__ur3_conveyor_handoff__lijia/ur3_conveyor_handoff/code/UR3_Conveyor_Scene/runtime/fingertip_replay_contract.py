"""Validate explicit fingertip-reference replay and documented axial offsets.

CPU-only. Reconstruct the calibration from the immutable measured teacher and
the current finger geometry; never accept arbitrary target translations.
"""
from pathlib import Path
import hashlib
import numpy as np


def load_calibration(calibration_path, teacher_path):
    from fingertip_alignment import SOFingerGeometry
    from ag_fingertip_geometry import AGFingerGeometry

    calibration_path, teacher_path = Path(calibration_path), Path(teacher_path)
    with np.load(calibration_path, allow_pickle=False) as f:
        data = {key: f[key].copy() for key in f.files}
    with np.load(teacher_path, allow_pickle=False) as f:
        source = {key: f[key].copy() for key in
                  ('tcp_measured_table', 'time_s', 'opening_width_m', 'joint_state_rad')}
    sha = hashlib.sha256(teacher_path.read_bytes()).hexdigest()
    if str(data['teacher_trajectory_sha256'].item()) != sha:
        raise ValueError('Fingertip calibration belongs to a different teacher recording')

    def same(key, expected, atol=1e-8):
        value = np.asarray(data[key])
        expected = np.asarray(expected)
        if value.shape != expected.shape or not np.isfinite(value).all() or not np.allclose(
                value, expected, rtol=0, atol=atol):
            raise ValueError(f'Fingertip calibration contract mismatch: {key}')

    old = source['tcp_measured_table']
    q = source['joint_state_rad'][:, [5, 11]]
    shift = np.array([.027, .35, 0.])
    same('old_teacher_tcp_table', old)
    same('source_time_s', source['time_s'])
    same('opening_width_m', source['opening_width_m'])
    same('source_joint_gripper_rad', q)
    same('task_translation_m', shift)
    so, ag = SOFingerGeometry(), AGFingerGeometry()
    commands = np.array([[ag.model.command_from_opening(float(w)) for w in row]
                         for row in source['opening_width_m']])
    dso = np.array([[so.extent(float(v)) for v in row] for row in q])
    dag = np.array([[ag.extent(float(v)) for v in row] for row in commands])
    same('command_width_m', commands)
    same('dSO_m', dso)
    same('dAG_m', dag)
    teacher_front = old.copy()
    teacher_front[..., :3, 3] += old[..., :3, 2] * dso[..., None]
    offset_value = np.asarray(data.get('ag_forward_offset_m', 0.))
    if offset_value.shape != () or not np.isfinite(offset_value).all() or float(offset_value) < 0:
        raise ValueError('AG forward offset must be a finite nonnegative scalar')
    forward_offset = float(offset_value)
    alignment_target = teacher_front.copy()
    alignment_target[..., :3, 3] += shift
    front_target = alignment_target.copy()
    front_target[..., :3, 3] += old[..., :3, 2] * forward_offset
    ag_old_target = front_target.copy()
    ag_old_target[..., :3, 3] -= old[..., :3, 2] * dag[..., None]
    same('teacher_front_tcp_table', teacher_front)
    same('target_front_tcp_table', front_target)
    same('target_ag_original_tcp_table', ag_old_target)
    same('maximum_forward_extension_so_m', np.zeros_like(dso))
    same('maximum_forward_extension_ag_m', np.zeros_like(dag))
    if 'target_alignment_tcp_table' in data or forward_offset:
        same('target_alignment_tcp_table', alignment_target)
    if 'maximum_forward_extension_ag_beyond_alignment_reference_m' in data or forward_offset:
        same('maximum_forward_extension_ag_beyond_alignment_reference_m', np.full_like(dag, forward_offset))
    data['ag_forward_offset_m'] = np.array(forward_offset)
    data['metadata'] = {
        'path': str(calibration_path.resolve()),
        'sha256': hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        'teacher_trajectory_sha256': sha,
        'definition': 'Teacher physical finger front mapped into student table; AG physical front advanced by explicit offset along original canonical +Z. AG geometry extent and tool orientation retained.',
        'ag_forward_offset_m': forward_offset,
        'physical_AG_front_equals_teacher_front': forward_offset == 0.,
        'ag_geometry_extent_not_changed': True,
        'geometry_recomputed_and_verified': True,
        'so_asset_sha256': hashlib.sha256(so.asset.read_bytes()).hexdigest(),
        'ag_geometry': ag.metadata,
        'arbitrary_world_z_lift_applied': False,
        'teacher_trajectory_unchanged': True,
    }
    return data
