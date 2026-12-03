#!/usr/bin/env bash
# Stage-2 Multi-Epoch High-Precision Parcel ImageWAM Training (2x A40 DDP, Local GPU 1+2).
# Warm-starts directly from Stage-1 champion `Branch A step_004000.pt` (50% dev_seen_20 at 0.56 epochs)
# and scales +8,000 steps (+1.12 full epochs -> 1.68 cumulative epochs across all 114,566 frames)
# with stronger action-precision & early-horizon weighting to push TCP error < 4mm.
set -euo pipefail

ROOT="/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff"
INIT_CKPT="/data2/llj_imagewam_20261127/runs/ur3_iwam_parcel_v2_600_s4000_2gpu/checkpoints/weights/step_004000.pt"
STATS_JSON="/data2/llj_imagewam_20261127/runs/ur3_iwam_parcel_v2_600_s4000_2gpu/dataset_stats.json"
OUT="${OUT:-/data2/llj_imagewam_20261127/runs/ur3_iwam_parcel_v2_600_stage2_fromA4000_2gpu_s8000}"
GPU_IDS="${GPU_IDS:-1,2}"
CPU_SET="${CPU_SET:-0-47}"
PORT="${PORT:-29665}"
MAX_STEPS="${MAX_STEPS:-8000}"
LR="${LR:-5e-5}"

if [ ! -f "$INIT_CKPT" ]; then echo "ABORT: missing $INIT_CKPT" >&2; exit 1; fi
if [ ! -f "$STATS_JSON" ]; then echo "ABORT: missing $STATS_JSON" >&2; exit 1; fi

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

mkdir -p "$OUT"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv

cd "$ROOT/third_party/ImageWAM"
CUDA_VISIBLE_DEVICES="$GPU_IDS" \
PYTHONPATH="$ROOT/third_party/ImageWAM/src:$ROOT/third_party/flux2/src:$ROOT/third_party/flux2" \
IMAGEWAM_MEM_TRIM_EVERY=50 \
IMAGEWAM_MEM_TRIM_GC=1 \
IMAGEWAM_EARLY_HORIZON_STEPS=20 \
IMAGEWAM_EARLY_HORIZON_WEIGHT=2.2 \
IMAGEWAM_GRIPPER_DIM_WEIGHT=1.8 \
OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=2 \
taskset -c "$CPU_SET" \
"$ROOT/.venvs/imagewam/bin/accelerate" launch \
  --config_file "$ROOT/experiments/imagewam_20261127/configs/accelerate_zero1_ds_2gpu.yaml" \
  --num_processes "$NUM_PROCS" \
  --main_process_port "$PORT" \
  scripts/train.py \
  task=ur3_parcel_v2_flux2_klein_4b_imagewam \
  output_dir="$OUT" \
  data.train.pretrained_norm_stats="$STATS_JSON" \
  data.val.pretrained_norm_stats="$STATS_JSON" \
  data.train.video_augmentation.p=0.35 \
  batch_size=4 \
  gradient_accumulation_steps=2 \
  learning_rate="$LR" \
  warmup_steps=150 \
  max_steps="$MAX_STEPS" \
  seed=777 \
  log_every=25 \
  eval_every=1000 \
  save_every=2000 \
  eval_num_samples=8 \
  eval_num_inference_steps=10 \
  rank_timer_every=100 \
  model.loss.lambda_video=0.40 \
  model.loss.lambda_action=3.2 \
  resume="$INIT_CKPT" \
  model.flux2_src_path="$ROOT/third_party/flux2" \
  model.flux2_model_path="/data2/llj_imagewam_20261127/checkpoints/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors" \
  model.ae_model_path="/data2/llj_imagewam_20261127/checkpoints/flux2_ae/ae.safetensors" \
  model.qwen3_model_spec="/data2/llj_imagewam_20261127/checkpoints/Qwen3-4B" \
  > "$OUT/train.log" 2>&1
