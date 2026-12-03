#!/usr/bin/env bash
# Stage-3 Balanced World-Action Fine-Tune for ImageWAM (FLUX.2-4B MoT) on UR3 400-episode mixed dataset.
# Starts from the proven 59.68% hard8 champion cross-stage soup (35% S1-s3000 + 65% S2-s4000),
# restoring full visual world-model grounding (lambda_video=0.5) TOGETHER with action-precision
# weighting (lambda_action=2.5, 2.0x early horizon 0..20, 1.5x gripper dims 6 & 13) at gentle lr=3e-5.
set -euo pipefail

ROOT="/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff"
INIT_CKPT="${INIT_CKPT:-/data2/llj_imagewam_20261127/runs/ur3_flux2_4b_stage2_actprec_s4000/checkpoints/weights/soup_s1s3000_35_s2s4000_65.pt}"
OUT="${OUT:-/data2/llj_imagewam_20261127/runs/ur3_flux2_4b_stage3_bal_s2500}"
GPU_ID="${GPU_ID:-1}"
CPU_SET="${CPU_SET:-0-31}"
PORT="${PORT:-29647}"

GPU1_MEM=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
echo "Pre-launch GPU ${GPU_ID} memory.used = ${GPU1_MEM} MiB"
if [ "${GPU1_MEM}" -ge 500 ]; then
  echo "ABORT: GPU ${GPU_ID} occupied (${GPU1_MEM} MiB)" >&2
  exit 1
fi

rm -rf "$OUT" && mkdir -p "$OUT"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv

cd "$ROOT/third_party/ImageWAM"
CUDA_VISIBLE_DEVICES="$GPU_ID" \
PYTHONPATH="$ROOT/third_party/ImageWAM/src:$ROOT/third_party/flux2/src:$ROOT/third_party/flux2" \
IMAGEWAM_MEM_TRIM_EVERY=50 \
IMAGEWAM_MEM_TRIM_GC=1 \
IMAGEWAM_EARLY_HORIZON_STEPS=20 \
IMAGEWAM_EARLY_HORIZON_WEIGHT=2.0 \
IMAGEWAM_GRIPPER_DIM_WEIGHT=1.5 \
OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=2 \
taskset -c "$CPU_SET" \
"$ROOT/.venvs/imagewam/bin/accelerate" launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 1 \
  --main_process_port "$PORT" \
  scripts/train.py \
  task=ur3_flux2_klein_4b_imagewam \
  output_dir="$OUT" \
  learning_rate=3e-5 \
  warmup_steps=100 \
  max_steps=2500 \
  log_every=25 \
  eval_every=500 \
  save_every=500 \
  eval_num_samples=8 \
  eval_num_inference_steps=10 \
  rank_timer_every=100 \
  model.loss.lambda_action=2.5 \
  model.loss.lambda_video=0.5 \
  data.train.pretrained_norm_stats="/data2/llj_imagewam_20261127/caches/ur3_dataset_stats.json" \
  resume="$INIT_CKPT" \
  model.flux2_src_path="$ROOT/third_party/flux2" \
  model.flux2_model_path="/data2/llj_imagewam_20261127/checkpoints/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors" \
  model.ae_model_path="/data2/llj_imagewam_20261127/checkpoints/flux2_ae/ae.safetensors" \
  model.qwen3_model_spec="/data2/llj_imagewam_20261127/checkpoints/Qwen3-4B" \
  > "$OUT/train.log" 2>&1
