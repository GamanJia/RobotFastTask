"""Restore the original UR3 camera/background subtrees for paused inspection."""
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'real-setup-long-sleeve-validation/scene.usdc'


def restore_layout(stage, *, disable_added_collisions=False, report_path=None):
    source = Usd.Stage.Open(str(REFERENCE))
    roots = ['/World/Robots', '/World/Garment', '/World/Table']
    transforms = {
        str(prim.GetPath()): np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).copy()
        for prim in stage.Traverse()
        if prim.IsA(UsdGeom.Xformable) and any(str(prim.GetPath()).startswith(root + '/') for root in roots)
    }
    cloth = {
        str(prim.GetPath()): hashlib.sha256(np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()).tobytes()).hexdigest()
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Garment')) if prim.IsA(UsdGeom.Mesh)
    }
    paths = ['/World/Cameras/D435i', '/World/CameraStand', '/World/Backdrop']
    for side in ('Left', 'Right'):
        paths.extend(f'/World/Robots/{side}/AG105145/base/{name}' for name in ('D405', 'RedWristBracket', 'D405Bracket'))
    paths.extend(f'/World/Table/{name}' for name in ('Rail0', 'Rail1', 'FrontRail'))
    for path in paths:
        if not source.GetPrimAtPath(path):
            raise RuntimeError(f'Original layout component missing: {path}')
        if stage.GetPrimAtPath(path):
            raise RuntimeError(f'Refusing to replace an existing replay component: {path}')
    for path in paths:
        stage.OverridePrim(path).GetReferences().AddReference(str(REFERENCE), path)
        if disable_added_collisions:
            for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    max_change = max(float(np.max(np.abs(np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) - matrix)))
                     for path, matrix in transforms.items())
    cloth_unchanged = all(hashlib.sha256(np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get()).tobytes()).hexdigest() == digest
                          for path, digest in cloth.items())
    if max_change != 0 or not cloth_unchanged:
        raise RuntimeError('Restoring layout altered original robot/table/cloth state')
    def position(path):
        return list(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
    main = position('/World/Cameras/D435i')
    bases = [position(f'/World/Robots/{side}') for side in ('Left', 'Right')]
    report = {
        'reference_scene': str(REFERENCE), 'restored_prim_paths': paths,
        'applied_to': 'inspection session layer only; recorded scenes and dynamics unchanged',
        'added_component_collisions_disabled': disable_added_collisions,
        'existing_robot_table_cloth_transform_max_change': max_change,
        'cloth_mesh_points_unchanged': cloth_unchanged,
        'base_positions_world_m': bases, 'main_camera_position_world_m': main,
        'camera_height_above_table_m': main[2] - .92,
        'main_camera_y_from_original_base_line_m': main[1],
        'main_camera_y_from_shifted_base_line_m': main[1] - .02,
        'camera_aim_and_wrist_mounts': 'Original preview assumptions restored, not measured calibration',
    }
    if report_path is None:
        report_path = ROOT / 'inspection-layout-restoration.json'
    else:
        report['applied_to'] = 'Current replay scene; existing robot/table/cloth transforms unchanged'
    Path(report_path).write_text(json.dumps(report, indent=2) + '\n')
    return report
