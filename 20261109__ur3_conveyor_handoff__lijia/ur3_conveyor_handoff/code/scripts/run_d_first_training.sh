#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
bash code/scripts/export_d_clearance52.sh
python3 -u - <<'PY'
from pathlib import Path
import time

prefix = str(Path('runs/fast_manipulation/e15d/11-11_clearance/raw').resolve()) + '/'
while True:
    remaining = []
    for process in Path('/proc').iterdir():
        if not process.name.isdecimal():
            continue
        try:
            args = (process / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            if '--out' in args and any(arg.startswith(prefix) for arg in args):
                remaining.append(process.name)
        except OSError:
            continue
    if not remaining:
        break
    print('Waiting for remaining collection workers', remaining, flush=True)
    time.sleep(10)
PY
bash code/scripts/train_d_pi05.sh --stop-after 100
bash code/scripts/train_d_pi05.sh --resume
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 JAX_PLATFORMS=cuda
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
export HF_LEROBOT_HOME="$PWD/data/lerobot/openpi_loader_views"
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/jax_pi05_full"
"$PWD/.venvs/pi05_train/bin/python" -u code/tools/check_d_pi05_inference.py
