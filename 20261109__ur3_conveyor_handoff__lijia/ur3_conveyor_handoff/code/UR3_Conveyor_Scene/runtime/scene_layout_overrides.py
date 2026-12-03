"""Explicit live-scene table/camera edits, applied before physics initialization.

The original assets and recorded robot/cloth state remain unchanged.  Call after
restore_layout(), before adding the conveyor.  Reapply only the returned Replay
camera matrix after SimulationContext.reset(), which resets the viewport pose.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom


def _world(stage, path):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise ValueError(f'Missing scene component: {path}')
    return UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)


def _bounds(stage, path):
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'], useExtentsHint=False).ComputeWorldBound(
        stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())


def _set_world(stage, path, matrix):
    prim = stage.GetPrimAtPath(path)
    if not prim:
        raise ValueError(f'Missing scene component: {path}')
    if not prim.IsA(UsdGeom.Xformable):
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    parent_world = UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent())
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.SetResetXformStack(False)
    name = 'xformOp:transform:sceneLayout'
    attr = prim.GetAttribute(name)
    operation = UsdGeom.XformOp(attr) if attr else xform.AddTransformOp(opSuffix='sceneLayout')
    xform.SetXformOpOrder([operation])
    operation.Set(matrix * parent_world.GetInverse())


def _translation(offset):
    return Gf.Matrix4d(1.).SetTranslate(Gf.Vec3d(*map(float, offset)))


def _snapshot_protected(stage):
    matrices, cloth = {}, {}
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        protected = path == '/World/Robots' or path.startswith('/World/Robots/') or path == '/World/Garment' or path.startswith('/World/Garment/')
        if not protected:
            continue
        if prim.IsA(UsdGeom.Xformable):
            matrices[path] = np.asarray(_world(stage, path)).copy()
        if path.startswith('/World/Garment/') and prim.IsA(UsdGeom.Mesh):
            for name in ('points', 'velocities', 'omniphysics:restShapePoints'):
                attr = prim.GetAttribute(name)
                if attr and attr.HasAuthoredValue():
                    cloth[(path, name)] = hashlib.sha256(np.asarray(attr.Get()).tobytes()).hexdigest()
    return matrices, cloth


def _camera_intrinsics(stage, path):
    camera = UsdGeom.Camera(stage.GetPrimAtPath(path))
    fields = ('projection', 'focalLength', 'horizontalAperture', 'verticalAperture',
              'horizontalApertureOffset', 'verticalApertureOffset', 'clippingRange',
              'fStop', 'focusDistance')
    return {name: str(camera.GetPrim().GetAttribute(name).Get()) for name in fields}


def _point_visibility(stage, camera_path, points):
    camera = UsdGeom.Camera(stage.GetPrimAtPath(camera_path))
    world_to_camera = np.asarray(_world(stage, camera_path).GetInverse())
    points = np.asarray(points, dtype=float)
    local = np.c_[points, np.ones(len(points))] @ world_to_camera
    depths = -local[:, 2]
    focal = float(camera.GetFocalLengthAttr().Get())
    half_x = float(camera.GetHorizontalApertureAttr().Get()) / (2*focal)
    half_y = float(camera.GetVerticalApertureAttr().Get()) / (2*focal)
    visible = (depths > 0) & (np.abs(local[:, 0]) <= depths*half_x) & (np.abs(local[:, 1]) <= depths*half_y)
    return {'points_world_m': points.tolist(), 'in_frustum': visible.tolist(),
            'all_points_in_frustum': bool(visible.all()),
            'horizontal_fov_degrees': float(np.degrees(2*np.arctan(half_x))),
            'vertical_fov_degrees': float(np.degrees(2*np.arctan(half_y))),
            'camera_depth_m': depths.tolist(), 'camera_image_half_width_at_depth_m': (depths*half_x).tolist()}


def apply_scene_layout(stage, config_path, report_path=None):
    """Apply the optional top-level scene_layout object and return JSON metadata.

    Schema:
      table: {size_xy_m, center_xy_m, top_height_m, scale_xy}
      main_camera_position_world_m (or main_camera_back_shift_m),
      main_camera_look_at_world_m,
      move_backdrop_with_camera, backdrop_translation_world_m,
      spectator_eye_world_m, spectator_target_world_m

    A missing scene_layout is a no-op, preserving previous recordings/runs.
    """
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    layout = config.get('scene_layout')
    if not layout:
        return {'applied': False}
    world = stage.GetPrimAtPath('/World')
    if world.GetCustomDataByKey('sceneLayoutOverrideConfig'):
        raise ValueError('Scene layout overrides have already been applied to this stage')
    protected, cloth_before = _snapshot_protected(stage)
    camera_path = '/World/Cameras/D435i'
    camera_intrinsics = _camera_intrinsics(stage, camera_path)
    table_before_min, table_before_max = _bounds(stage, '/World/Table/Top')
    table = layout.get('table', {})
    center = np.asarray(table.get('center_xy_m', ((table_before_min+table_before_max)/2)[:2]), dtype=float)
    scale = np.asarray(table.get('scale_xy', [1., 1.]), dtype=float)
    if center.shape != (2,) or scale.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Expected finite table center and positive XY scale')
    old_size = (table_before_max-table_before_min)[:2]
    expected_size = np.asarray(table.get('size_xy_m', old_size*scale), dtype=float)
    top_height = float(table.get('top_height_m', table_before_max[2]))
    if expected_size.shape != (2,) or not np.allclose(old_size*scale, expected_size, atol=1e-5, rtol=0):
        raise ValueError('Requested table dimensions do not match original table times XY scale')
    if abs(top_height-table_before_max[2]) > 1e-6:
        raise ValueError('This override only changes table length/width, not its height')
    pivot = np.r_[center, 0.]
    scale_world = _translation(-pivot) * Gf.Matrix4d(1.).SetScale(Gf.Vec3d(float(scale[0]), float(scale[1]), 1.)) * _translation(pivot)
    _set_world(stage, '/World/Table', _world(stage, '/World/Table')*scale_world)
    changed = ['/World/Table']

    old_camera = _world(stage, camera_path)
    old_eye = np.asarray(old_camera.ExtractTranslation())
    if 'main_camera_position_world_m' in layout:
        new_eye = np.asarray(layout['main_camera_position_world_m'], dtype=float)
        if new_eye.shape != (3,) or not np.isfinite(new_eye).all():
            raise ValueError('Main camera position must be a finite XYZ vector')
        offset = new_eye-old_eye
    else:
        shift = float(layout.get('main_camera_back_shift_m', 0.))
        if not np.isfinite(shift) or shift < 0:
            raise ValueError('Main camera back shift must be finite and nonnegative')
        offset = np.array([0., shift, 0.])
        new_eye = old_eye+offset
    target = np.asarray(layout.get('main_camera_look_at_world_m', [0., .27, .945]), dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all() or np.linalg.norm(new_eye-target) < 1e-6:
        raise ValueError('Invalid main-camera look-at target')
    camera_matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*new_eye.tolist()), Gf.Vec3d(*target.tolist()), Gf.Vec3d(0, 0, 1)).GetInverse()
    _set_world(stage, camera_path, camera_matrix)
    _set_world(stage, '/World/CameraStand', _world(stage, '/World/CameraStand')*_translation(offset))
    changed.extend([camera_path, '/World/CameraStand'])
    old_backdrop_min, old_backdrop_max = _bounds(stage, '/World/Backdrop')
    backdrop_would_block = bool(min(new_eye[1], target[1]) < old_backdrop_max[1] and old_backdrop_min[1] < max(new_eye[1], target[1]))
    follows_camera = bool(layout.get('move_backdrop_with_camera', True))
    backdrop_offset = np.asarray(layout.get('backdrop_translation_world_m',
        offset if follows_camera else [0., 0., 0.]), dtype=float)
    if backdrop_offset.shape != (3,) or not np.isfinite(backdrop_offset).all():
        raise ValueError('Backdrop translation must be a finite XYZ vector')
    moved_backdrop = bool(np.any(backdrop_offset != 0.))
    if moved_backdrop:
        _set_world(stage, '/World/Backdrop', _world(stage, '/World/Backdrop')*_translation(backdrop_offset))
        changed.append('/World/Backdrop')

    replay_eye = np.asarray(layout.get('spectator_eye_world_m', [3.6, -4.8, 3.7]), dtype=float)
    replay_target = np.asarray(layout.get('spectator_target_world_m', [0., .35, .92]), dtype=float)
    replay_matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*replay_eye.tolist()), Gf.Vec3d(*replay_target.tolist()), Gf.Vec3d(0, 0, 1)).GetInverse()
    _set_world(stage, '/World/Cameras/Replay', replay_matrix)
    changed.append('/World/Cameras/Replay')

    table_min, table_max = _bounds(stage, '/World/Table/Top')
    if not np.allclose((table_max-table_min)[:2], expected_size, atol=1e-5, rtol=0) or abs(table_max[2]-top_height) > 1e-6:
        raise RuntimeError('Authored table bounds do not match requested dimensions')
    matrix_error = max((float(np.max(np.abs(np.asarray(_world(stage, path))-matrix))) for path, matrix in protected.items()), default=0.)
    _, cloth_after = _snapshot_protected(stage)
    intrinsics_unchanged = _camera_intrinsics(stage, camera_path) == camera_intrinsics
    if matrix_error != 0 or cloth_before != cloth_after or not intrinsics_unchanged:
        raise RuntimeError('Layout change affected robot, wrist cameras, cloth state or camera intrinsics')
    actual_camera = np.asarray(_world(stage, camera_path).ExtractTranslation())
    if not np.allclose(actual_camera-old_eye, offset, atol=1e-10, rtol=0):
        raise RuntimeError('Main camera displacement differs from requested translation')
    table_corners = [[x, y, float(table_max[2])] for x in [table_min[0], table_max[0]]
                     for y in [table_min[1], table_max[1]]]
    spectator_visibility = _point_visibility(stage, '/World/Cameras/Replay', table_corners)
    if not spectator_visibility['all_points_in_frustum']:
        raise RuntimeError('Spectator camera does not include the full enlarged tabletop')
    conveyor = config.get('conveyor', {})
    belt_pos = np.asarray(conveyor.get('position_world_m', [0., .62, .92]), dtype=float)
    belt_len = float(conveyor.get('length_m', 3.))
    belt_width = float(conveyor.get('belt_width_m', .6))
    belt_z = belt_pos[2]+float(conveyor.get('belt_top_height_above_table_m', .15))
    belt_corners = [[belt_pos[0]+x, belt_pos[1]+y, belt_z] for x in [-belt_len/2, belt_len/2] for y in [-belt_width/2, belt_width/2]]
    main_visibility = _point_visibility(stage, camera_path, belt_corners)
    report = {'applied': True, 'config_path': str(config_path), 'changed_roots': changed,
        'table': {'original_size_xy_m': old_size.tolist(), 'requested_size_xy_m': expected_size.tolist(),
            'actual_size_xy_m': (table_max-table_min)[:2].tolist(), 'scale_xy': scale.tolist(),
            'center_xy_m': center.tolist(), 'top_height_m': float(table_max[2]),
            'bounds_min_world_m': table_min.tolist(), 'bounds_max_world_m': table_max.tolist()},
        'main_camera': {'path': camera_path, 'old_position_world_m': old_eye.tolist(),
            'new_position_world_m': actual_camera.tolist(), 'translation_world_m': offset.tolist(),
            'target_world_m': target.tolist(), 'height_above_table_m': float(actual_camera[2]-table_max[2]),
            'intrinsics_unchanged': intrinsics_unchanged, 'optical_axis_world': (-np.asarray(camera_matrix)[2, :3]).tolist(),
            'conveyor_corner_frustum_check': main_visibility,
            'coverage_note': ('Full conveyor corners fit the physical main-camera frustum.' if main_visibility['all_points_in_frustum'] else 'Physical main-camera frustum does not include the full conveyor; requested camera translation and original intrinsics are retained.')},
        'camera_stand_translation_world_m': offset.tolist(),
        'backdrop': {'old_bounds_y_m': [float(old_backdrop_min[1]), float(old_backdrop_max[1])],
            'would_intersect_main_camera_view_without_move': backdrop_would_block,
            'translated_with_camera': moved_backdrop and bool(np.array_equal(backdrop_offset, offset)),
            'translation_world_m': backdrop_offset.tolist()},
        'spectator': {'eye_world_m': replay_eye.tolist(), 'target_world_m': replay_target.tolist(),
            'tabletop_corner_frustum_check': spectator_visibility},
        'replay_camera_matrix': np.asarray(replay_matrix).tolist(),
        'protected_robot_cloth_transform_count': len(protected), 'protected_transform_max_error': matrix_error,
        'cloth_mesh_and_rest_state_unchanged': cloth_before == cloth_after}
    world.SetCustomDataByKey('sceneLayoutOverrideConfig', str(config_path))
    if report_path is not None:
        destination = Path(report_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2)+'\n')
    return report


def restore_replay_camera(stage, report):
    """Restore the spectator pose after sim.reset without applying edits twice."""
    if report.get('applied'):
        _set_world(stage, '/World/Cameras/Replay', Gf.Matrix4d(*report['replay_camera_matrix']))
