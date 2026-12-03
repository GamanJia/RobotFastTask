#!/usr/bin/env bash
# Phase 3: Parcel QR-Flip Low-Level Expert (`Parcel ImageWAM`, FLUX.2-klein-4B MoT).
# Trains cleanly on Data Generation AI's 600-episode clean `lerobot_box_flip_600` dataset
# with per-frame visually-causal `subgoal_prompt` conditioning (8 verbatim Stage-1/Stage-2
# subgoals pre-cached in `ur3_qwen3_cache_4b`), independent Parcel 14D z-score normalization,
# and warm-start from official 14D bimanual `ImageWAM-FLUX.2-4B-RoboTwin/model.pt` (ZERO Cloth
# contamination, ZERO negative transfer).
#
# Strict GPU Safety: Defaults to Local GPU 1,2 ONLY (never GPU 0 or GPU 3) and aborts if any
# selected GPU has >= 500 MiB occupied or if `lerobot_box_flip_600` has < 600 episodes.
set -euo pipefail

ROOT="/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff"
DATASET_DIR="/data1/zw/robotics/llj/ur3_conveyor_box_flip/datasets/lerobot_box_flip_600"
INIT_CKPT="${INIT_CKPT:-/data2/llj_imagewam_20261127/checkpoints/ImageWAM-FLUX.2-4B-RoboTwin/model.pt}"
OUT="${OUT:-/data2/llj_imagewam_20261127/runs/ur3_iwam_parcel_v2_600_s4000}"
GPU_IDS="${GPU_IDS:-1,2}"
CPU_SET="${CPU_SET:-0-47}"
PORT="${PORT:-29661}"
MAX_STEPS="${MAX_STEPS:-4000}"
LR="${LR:-8e-5}"

# Verify 600/600 dataset completeness before training
TOTAL_EPS=$(python3 -c "import json; print(json.load(open('$DATASET_DIR/meta/info.json'))['total_episodes'])")
echo "Dataset $DATASET_DIR total_episodes = $TOTAL_EPS"
if [ "$TOTAL_EPS" -lt 600 ]; then
  echo "ABORT: lerobot_box_flip_600 only has $TOTAL_EPS/600 episodes!" >&2
  exit 1
fi

# Verify GPU safety on every requested GPU
IFS=',' read -ra GPU_ARR <<< "$GPU_IDS"
NUM_PROCS="${#GPU_ARR[@]}"
for gid in "${GPU_ARR[@]}"; do
  if [ "$gid" = "0" ] || [ "$gid" = "3" ]; then
    echo "ABORT: GPU $gid is strictly forbidden!" >&2
    exit 1
  fi
  MEM=$(nvidia-smi -i "$gid" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  echo "Pre-launch GPU ${gid} memory.used = ${MEM} MiB"
  if [ "${MEM}" -ge 500 ]; then
    echo "ABORT: GPU ${gid} occupied (${MEM} MiB)" >&2
    exit 1
  fi
done

if [ "$NUM_PROCS" -eq 2 ]; then
  ACCEL_CFG="$ROOT/experiments/imagewam_20261127/configs/accelerate_zero1_ds_2gpu.yaml"
  GRAD_ACCUM=2
else
  ACCEL_CFG="scripts/accelerate_configs/accelerate_zero1_ds.yaml"
  GRAD_ACCUM=4
fi

mkdir -p "$OUT"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv

cd "$ROOT/third_party/ImageWAM"
CUDA_VISIBLE_DEVICES="$GPU_IDS" \
PYTHONPATH="$ROOT/third_party/ImageWAM/src:$ROOT/third_party/flux2/src:$ROOT/third_party/flux2" \
IMAGEWAM_MEM_TRIM_EVERY=50 \
IMAGEWAM_MEM_TRIM_GC=1 \
IMAGEWAM_EARLY_HORIZON_STEPS=16 \
IMAGEWAM_EARLY_HORIZON_WEIGHT=1.8 \
IMAGEWAM_GRIPPER_DIM_WEIGHT=1.5 \
OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=2 \
taskset -c "$CPU_SET" \
"$ROOT/.venvs/imagewam/bin/accelerate" launch \
  --config_file "$ACCEL_CFG" \
  --num_processes "$NUM_PROCS" \
  --main_process_port "$PORT" \
  scripts/train.py \
  task=ur3_parcel_v2_flux2_klein_4b_imagewam \
  output_dir="$OUT" \
  batch_size=4 \
  gradient_accumulation_steps="$GRAD_ACCUM" \
  learning_rate="$LR" \
  warmup_steps=200 \
  max_steps="$MAX_STEPS" \
  log_every=25 \
  eval_every=500 \
  save_every=1000 \
  eval_num_samples=8 \
  eval_num_inference_steps=10 \
  rank_timer_every=100 \
  model.loss.lambda_video=0.5 \
  model.loss.lambda_action=2.5 \
  resume="$INIT_CKPT" \
  model.flux2_src_path="$ROOT/third_party/flux2" \
  model.flux2_model_path="/data2/llj_imagewam_20261127/checkpoints/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors" \
  model.ae_model_path="/data2/llj_imagewam_20261127/checkpoints/flux2_ae/ae.safetensors" \
  model.qwen3_model_spec="/data2/llj_imagewam_20261127/checkpoints/Qwen3-4B" \
  > "$OUT/train.log" 2>&1
