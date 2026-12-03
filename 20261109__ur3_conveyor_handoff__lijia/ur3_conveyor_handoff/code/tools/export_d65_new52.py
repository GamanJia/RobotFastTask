"""CPU-only export and input validation for the new 52-episode training set."""
import ctypes
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/fast_manipulation/pi05_d65_new52_20261112'
TRAIN = ROOT / 'data/lerobot/d65_new52_20261112_train'
VAL = ROOT / 'data/lerobot/d_clearance52_20261111_validation'
ASSETS = ROOT / 'data/lerobot/pi05_d65_new52_20261112_assets'


def main():
    os.sched_setaffinity(0, {32, 33, 34, 35})
    mask = ctypes.c_ulong(2)
    assert ctypes.CDLL('libnuma.so.1').set_mempolicy(2, ctypes.byref(mask), 64) == 0
    os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', PYTHONNOUSERSITE='1',
        OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
        OPENPI_DATA_HOME=str(ROOT / '.cache/openpi'),
        HF_LEROBOT_HOME=str(ROOT / 'data/lerobot/openpi_loader_views'),
        http_proxy='http://10.242.0.218:7897', https_proxy='http://10.242.0.218:7897')
    os.environ['PATH'] = str(ROOT / 'env/local/bin') + ':' + os.environ['PATH']
    commands = [
        ('convert', ['code/tools/convert_c_lerobot.py', '--manifest', str(OUT / 'train_manifest.json'),
                     '--output', str(TRAIN), '--repo-id', 'local/' + TRAIN.name]),
        ('validate', ['code/tools/validate_c_lerobot.py', str(TRAIN)]),
        ('loader', ['code/tools/check_c_openpi_loader.py', str(TRAIN)]),
        ('model_inputs', ['code/tools/check_c_openpi_model_inputs.py', '--train', str(TRAIN),
                          '--validation', str(VAL), '--output', str(ASSETS)]),
    ]
    state = dict(pid=os.getpid(), cpu_only=True, cpus=sorted(os.sched_getaffinity(0)), memory_node=1,
                 train=str(TRAIN), validation=str(VAL), assets=str(ASSETS), completed_stages=[])
    def save():
        state['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        temporary = OUT / 'export_status.tmp'
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(OUT / 'export_status.json')
    for name, args in commands:
        state.update(stage=name, status='running'); save()
        print('STAGE', name, flush=True)
        try:
            subprocess.run([sys.executable, '-u', *args], cwd=ROOT, check=True)
        except BaseException as exc:
            state.update(status='failed', error=repr(exc)); save(); raise
        state['completed_stages'].append(name)
        save()
    state.update(stage='complete', status='ready_for_training', training_started=False)
    save()
    print('DATASET_READY_NO_MODEL_LOADED', flush=True)


if __name__ == '__main__':
    main()
