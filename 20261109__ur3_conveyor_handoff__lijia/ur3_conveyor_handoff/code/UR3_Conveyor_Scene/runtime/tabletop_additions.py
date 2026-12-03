"""Compose the explicitly selected tabletop additions into an existing scene."""
import hashlib
import json
from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom

ROOT=Path(__file__).resolve().parent


def tabletop_bounds(stage):
    """Return the authored physical tabletop's world-aligned footprint."""
    top = stage.GetPrimAtPath('/World/Table/Top')
    if not top:
        raise ValueError('The existing scene must contain /World/Table/Top')
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'],
                              useExtentsHint=False).ComputeWorldBound(top).ComputeAlignedRange()
    minimum, maximum = np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())
    if not (np.isfinite(minimum).all() and np.isfinite(maximum).all()
            and np.all(maximum > minimum)):
        raise ValueError('The existing tabletop has invalid world bounds')
    return minimum, maximum


def add_tabletop_assets(stage, config_path):
    config_path=Path(config_path).resolve()
    cfg=json.loads(config_path.read_text())['conveyor']
    asset=ROOT/cfg['asset']
    if not asset.is_file():
        raise FileNotFoundError(asset)
    path=cfg['prim_path']
    if not path.startswith('/World/') or stage.GetPrimAtPath(path):
        raise ValueError('Addition path must be a new prim under /World')
    before={str(p.GetPath()):np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            for p in stage.Traverse() if p.IsA(UsdGeom.Xformable)}
    root=UsdGeom.Xform.Define(stage,path)
    root.GetPrim().GetReferences().AddReference(str(asset))
    root.AddTranslateOp().Set(Gf.Vec3d(*cfg['position_world_m']))
    root.AddRotateZOp().Set(float(cfg['yaw_degrees']))
    for old_path,matrix in before.items():
        if not np.array_equal(matrix,np.array(UsdGeom.Xformable(stage.GetPrimAtPath(old_path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))):
            raise RuntimeError('Adding the conveyor changed an existing scene transform: '+old_path)
    bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default']).ComputeWorldBound(root.GetPrim()).ComputeAlignedRange()
    minimum=np.array(bounds.GetMin());maximum=np.array(bounds.GetMax())
    table_minimum, table_maximum = tabletop_bounds(stage)
    table_z = float(table_maximum[2])
    tolerance = 1e-6
    if not (abs(minimum[2]-table_z)<tolerance
            and np.all(minimum[:2]>=table_minimum[:2]-tolerance)
            and np.all(maximum[:2]<=table_maximum[:2]+tolerance)):
        raise ValueError('Conveyor must rest on the current tabletop and fit within its footprint')
    report={'config':str(config_path),'config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
            'asset':str(asset),'asset_sha256':hashlib.sha256(asset.read_bytes()).hexdigest(),
            'prim_path':path,'position_world_m':cfg['position_world_m'],
            'bounds_min_world_m':minimum.tolist(),'bounds_max_world_m':maximum.tolist(),
            'length_m':cfg['length_m'],'belt_width_m':cfg['belt_width_m'],
            'belt_surface_world_z_m':float(cfg['position_world_m'][2])+cfg['belt_top_height_above_table_m'],
            'tabletop_bounds_min_world_m':table_minimum.tolist(),
            'tabletop_bounds_max_world_m':table_maximum.tolist(),
            'tabletop_height_world_m':table_z,
            'existing_transforms_unchanged':True,'fits_tabletop':True,
            'belt_speed_m_s':0.,'powered_conveyance_implemented':False}
    root.GetPrim().SetCustomDataByKey('placementConfig',str(config_path))
    return report
