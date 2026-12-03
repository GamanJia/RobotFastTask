"""Prepare three color variants by changing USD shader values only."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry_digest(stage):
    import numpy as np
    from pxr import UsdShade
    digest=hashlib.sha256()
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Shader):continue
        digest.update(str((str(prim.GetPath()),str(prim.GetTypeName()))).encode())
        for attr in prim.GetAttributes():
            value=attr.Get();array=np.asarray(value)
            digest.update(str((attr.GetName(),str(attr.GetTypeName()),attr.GetTimeSamples())).encode())
            if array.dtype.kind in 'biufc':
                digest.update(str((array.shape,str(array.dtype))).encode());digest.update(array.tobytes())
            else:digest.update(str(value).encode())
        for relationship in prim.GetRelationships():
            digest.update(str((relationship.GetName(),relationship.GetTargets())).encode())
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();source=args.source.resolve();out=args.output.resolve()
    os.sched_setaffinity(0,{32,33});mask=ctypes.c_ulong(2)
    assert ctypes.CDLL('libnuma.so.1').set_mempolicy(2,ctypes.byref(mask),64)==0
    from pxr import Usd,UsdShade,Gf
    assert source.is_dir() and not out.exists();out.mkdir(parents=True)
    colors={'blue':(.55,.72,1.0),'green':(.58,.92,.68),'red':(1.0,.62,.56)}
    originals={str(f.relative_to(source)):sha(f) for f in source.rglob('*') if f.is_file()}
    rows=[]
    for label,color in colors.items():
        target=out/label;shutil.copytree(source,target)
        geometry={}
        for name in ('garment.usdc','garment_plain.usdc'):
            original=Usd.Stage.Open(str(source/name));stage=Usd.Stage.Open(str(target/name))
            before=geometry_digest(original);modified=[]
            for prim in stage.Traverse():
                if prim.IsA(UsdShade.Shader):
                    shader=UsdShade.Shader(prim)
                    tint=shader.GetInput('diffuse_tint')
                    if tint:tint.Set(Gf.Vec3f(*color));modified.append(str(tint.GetAttr().GetPath()))
                    constant=shader.GetInput('diffuse_color_constant')
                    if constant:constant.Set(Gf.Vec3f(*color));modified.append(str(constant.GetAttr().GetPath()))
            assert modified
            stage.GetRootLayer().Save();reopened=Usd.Stage.Open(str(target/name))
            assert geometry_digest(reopened)==before
            for prim in original.Traverse():
                if prim.IsA(UsdShade.Shader):
                    for attr in prim.GetAttributes():
                        if str(attr.GetPath()) not in modified:
                            assert str(attr.Get())==str(reopened.GetAttributeAtPath(attr.GetPath()).Get())
            geometry[name]=dict(non_shader_digest=before,modified_shader_attributes=modified,
                                source_sha256=sha(source/name),variant_sha256=sha(target/name))
        for name,digest in originals.items():
            if name not in ('garment.usdc','garment_plain.usdc'):assert sha(target/name)==digest
        row=dict(color=label,tint=list(color),asset_directory=str(target),geometry=geometry,
                 all_mesh_keypoint_rest_state_and_texture_files_unchanged=True)
        (target/'color_variant.json').write_text(json.dumps(row,indent=2)+'\n');rows.append(row)
    assert originals=={str(f.relative_to(source)):sha(f) for f in source.rglob('*') if f.is_file()}
    result=dict(status='CPU_ASSETS_PREPARED_RENDER_VALIDATION_PENDING',source=str(source),variants=rows,
        scope='Same garment mesh, topology, keypoints, rest states, physical authored attributes and texture patterns. Only USD shader tint/constant colors changed. No simulation or data generation started; appearance must still be inspected in actual renders.')
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(status=result['status'],variants=list(colors))))


if __name__=='__main__':main()
