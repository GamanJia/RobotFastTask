#!/usr/bin/env bash
# Phase 2B: 1269-Episode Pure Action-Precision Mainline (ImageWAM FLUX.2-4B MoT).
# Pivoted to soup3_50_50.pt warm-start (zero short-sleeve grasp bias) on pure top_mixed_1269_train
# with ur3_dataset_stats_1269.json for clean A/B and same-basin souping with GPU 3 Rec-Branch!
# Local GPU 1 ONLY, NUMA0 CPUs 0-31.
set -euo pipefail

ROOT="/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff"
INIT_CKPT="${INIT_CKPT:-/data2/llj_imagewam_20261127/runs/ur3_flux2_4b_stage3_bal_s2500/checkpoints/weights/soup3_50_50.pt}"
OUT="${OUT:-/data2/llj_imagewam_20261127/runs/ur3_1269_stageB_pure_actprec_s3000}"
GPU_ID="${GPU_ID:-1}"
CPU_SET="${CPU_SET:-0-31}"
PORT="${PORT:-29653}"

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
  task=ur3_1269_flux2_klein_4b_imagewam \
  output_dir="$OUT" \
  learning_rate=3e-5 \
  warmup_steps=120 \
  max_steps=3000 \
  log_every=25 \
  eval_every=500 \
  save_every=1000 \
  eval_num_samples=8 \
  eval_num_inference_steps=10 \
  rank_timer_every=100 \
  model.loss.lambda_video=0.45 \
  model.loss.lambda_action=2.75 \
  resume="$INIT_CKPT" \
  model.flux2_src_path="$ROOT/third_party/flux2" \
  model.flux2_model_path="/data2/llj_imagewam_20261127/checkpoints/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors" \
  model.ae_model_path="/data2/llj_imagewam_20261127/checkpoints/flux2_ae/ae.safetensors" \
  model.qwen3_model_spec="/data2/llj_imagewam_20261127/checkpoints/Qwen3-4B" \
  > "$OUT/train.log" 2>&1
