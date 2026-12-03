#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
bash code/scripts/train_d_pi05.sh --tuning-mode action_expert --stop-after 100
bash code/scripts/train_d_pi05.sh --tuning-mode action_expert --resume
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 JAX_PLATFORMS=cuda
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
export HF_LEROBOT_HOME="$PWD/data/lerobot/openpi_loader_views"
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/jax_pi05_full"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8
"$PWD/.venvs/pi05_train/bin/python" -u code/tools/check_d_pi05_inference.py --experiment frozen_vlm_s42_lr1e5_bs8
