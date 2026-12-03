#!/usr/bin/env bash
# Phase 3B Optional 75-min Re-Centering Polish: 1269-Pretrained Backbone -> top_mixed_400 Precision Polish (1,000 steps).
# Retains 1,269-episode (229 long0 + 393 top_long_010 + 647 short) FLUX.2-4B MoT visual/action representations
# while re-centering the t=0..20 grasp prior onto zero-offset top_mixed_400_train (ur3_dataset_stats.json)!
# Local GPU 1 ONLY, NUMA0 CPUs 0-31.
set -euo pipefail

ROOT="/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff"
INIT_CKPT="${INIT_CKPT:?Must set INIT_CKPT to 1269-pretrained checkpoint or soup}"
OUT="${OUT:-/data2/llj_imagewam_20261127/runs/ur3_1269_to_400_polish_s800}"
GPU_ID="${GPU_ID:-1}"
CPU_SET="${CPU_SET:-0-31}"
PORT="${PORT:-29657}"

if [ ! -f "$INIT_CKPT" ]; then
  echo "ABORT: INIT_CKPT missing: $INIT_CKPT" >&2
  exit 1
fi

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
  data.train.pretrained_norm_stats="/data2/llj_imagewam_20261127/caches/ur3_dataset_stats.json" \
  output_dir="$OUT" \
  learning_rate=2.5e-5 \
  warmup_steps=50 \
  max_steps=800 \
  log_every=25 \
  eval_every=400 \
  save_every=400 \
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
