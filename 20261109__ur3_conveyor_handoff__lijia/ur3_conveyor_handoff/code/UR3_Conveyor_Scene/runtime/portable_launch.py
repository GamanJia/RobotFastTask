"""Portable local launch of the exported UR3/conveyor scene (no robot connection)."""
from __future__ import annotations
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
LAB = ROOT / 'vendor/IsaacLab'
CONFIG = ROOT / 'real_setup/tabletop_additions_3m_narrow_20cms.json'
SOURCE = ROOT / 'fingertip-batches-20261018/group-03/teacher'
TRAJECTORY = ROOT / 'fingertip-offset-2mm-delay-030s-20261018/retarget/ur3_retargeted_trajectory.npz'
CALIBRATION = ROOT / 'fingertip-offset-2mm-delay-030s-20261018/calibration/fingertip_calibration.npz'
sys.path[:0] = [str(ROOT), *(str(p) for p in sorted((LAB/'source').iterdir()) if p.is_dir())]
os.environ['ISAACLAB_PATH'] = str(LAB)

def check_environment(*, deep=False):
    if sys.version_info[:2] != (3, 12):
        raise SystemExit('This export requires the Python 3.12 environment of Isaac Sim 6.1. Set ISAAC_PYTHON accordingly.')
    try:
        version = importlib.metadata.version('isaacsim')
    except importlib.metadata.PackageNotFoundError:
        # Standalone installations may not install distribution metadata.
        version = None
    if version is not None and not version.startswith('6.1.'):
        raise SystemExit(f'Isaac Sim 6.1 is required for these surface-cloth APIs; detected {version}.')
    if importlib.util.find_spec('isaacsim') is None:
        raise SystemExit('Isaac Sim is not importable. Use its python.sh or an Isaac Sim 6.1 Python environment.')
    import isaaclab
    import isaaclab_physx
    for module in (isaaclab, isaaclab_physx):
        if not Path(module.__file__).resolve().is_relative_to(LAB.resolve()):
            raise SystemExit(f'Unexpected framework module outside this export: {module.__file__}')
    report = {'python': sys.version.split()[0], 'isaacsim': version or 'standalone installation',
              'isaaclab_module': isaaclab.__file__, 'isaaclab_physx_module': isaaclab_physx.__file__,
              'package_root': str(ROOT), 'gpu_simulation_started': False}
    if deep:
        import numpy as np
        import scipy
        import torch
        import warp
        import imageio
        import imageio_ffmpeg
        from pxr import Sdf, UsdUtils
        from restored_student_61 import load_recording
        loaded = load_recording(argparse.Namespace(source=SOURCE, trajectory=TRAJECTORY, tcp_calibration=CALIBRATION))
        report.update(teacher_frames=len(loaded[5]), cloth_nodes=int(loaded[7].shape[0]),
                      torch=torch.__version__, scipy=scipy.__version__, numpy=np.__version__)
        required = ['assets/ur3_ag105145.usdc', 'assets/long_sleeve_source_6_1.usdc',
                    'assets/scene/robots/lerobot/so101_follower_good.usd',
                    'real-setup-long-sleeve-validation/scene.usdc',
                    'assets/tabletop_conveyor_3m_w0p38m_h0p10m.usdc']
        missing = []
        for path in required:
            layer = Sdf.Layer.FindOrOpen(str(ROOT/path))
            if layer is None:
                missing.append(path)
                continue
            groups = UsdUtils.ExtractExternalReferences(str(ROOT/path))
            for asset in {entry for group in groups for entry in group}:
                if asset == 'OmniPBR.mdl':
                    continue
                resolved = Sdf.ComputeAssetPathRelativeToLayer(layer, asset)
                if not Path(resolved).is_file():
                    missing.append(f'{path}: {asset}')
        if missing:
            raise SystemExit('Unresolved asset dependencies: '+repr(missing))
        report['asset_dependency_check'] = 'PASS (OmniPBR.mdl is supplied by Isaac Sim)'
        report['calibration_and_recording_check'] = 'PASS'
        report['status'] = 'READY_FOR_SIMULATION'
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headless', action='store_true', help='Keep the interactive loop but hide the local window.')
    parser.add_argument('--check', action='store_true', help='CPU-only dependency and recording check; do not launch Kit.')
    parser.add_argument('--validate', action='store_true', help='Run a finite headless transport trial, then exit.')
    parser.add_argument('--transport-seconds', type=float, default=20., help='Finite validation duration, or first recorded interval for interactive mode.')
    parser.add_argument('--output', type=Path)
    args, extra = parser.parse_known_args()
    check = check_environment(deep=args.check)
    if args.check:
        print(json.dumps(check, indent=2))
        return
    out = args.output or (ROOT.parent/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S'))
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out/'portable_environment.json').write_text(json.dumps(check, indent=2)+'\n')
    launch = [str(ROOT/'restored_student_61.py'), '--viz', 'kit', '--livestream', '0',
              '--source', str(SOURCE), '--trajectory', str(TRAJECTORY), '--tcp-calibration', str(CALIBRATION),
              '--output', str(out), '--time-scale', '9', '--velocity-feedforward', '--arm-stiffness-scale', '4',
              '--arm-damping-scale', '2', '--gripper-release-delay-s', '0.5', '--scene-additions', str(CONFIG),
              '--conveyor-speed', '0.20', '--loop', '--transport-seconds', str(args.transport_seconds),
              '--kit_args=--/app/window/width=1920 --/app/window/height=1080 --/app/renderer/resolution/width=1920 --/app/renderer/resolution/height=1080 --/rtx/rendermode=RaytracedLighting --/rtx/post/dlss/execMode=2 --/rtx/reflections/enabled=false --/rtx/indirectDiffuse/enabled=false --/rtx/ambientOcclusion/enabled=false']
    if args.validate or args.headless:
        launch.append('--headless')
    if not args.validate:
        launch.append('--live')
    launch.extend(extra)
    print('Portable scene output: '+str(out), flush=True)
    sys.argv = launch
    runpy.run_path(str(ROOT/'restored_student_61.py'), run_name='__main__')

if __name__ == '__main__':
    main()
