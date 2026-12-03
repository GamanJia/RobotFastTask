#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2,3
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
export HF_LEROBOT_HOME="$PWD/data/lerobot/openpi_loader_views"
export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/jax_pi05_full"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export http_proxy=http://10.242.0.218:7897 https_proxy=http://10.242.0.218:7897
exec "$PWD/.venvs/pi05_train/bin/python" -u code/policies/train_d_pi05.py "$@"
