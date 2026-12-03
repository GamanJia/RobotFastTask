#!/usr/bin/env bash
# Phase 2B Parallel Branch on GPU 3 (NUMA1 CPUs 48-63, strictly preemptible, save_every=1000).
# 1,269 Base + 49 Mid-Belt Recovery (5x oversampled = 18.08% effective share, keephold 1.0s tails):
#   - Warm-started from soup3_50_50.pt (zero grasp bias: 58.13% expert6 / 8/8 hard8 attach) onto ur3_dataset_stats_1269.json!
#   - seed=123, lambda_video=0.5, lambda_action=2.5, early_steps=20 (2.0x), gripper_w=1.5, lr=3e-5 cosine (exact proven Stage-3 recipe!)
#   - 4,000 steps (~4.9h -> finishes ~23:25Z, leaving 2.0h on GPU 3 for evals before 01:25Z/01:40Z hard vacate!)
# HARD RULE: Must vacate GPU 3 before 01:40 UTC (09:40 CST)!
set -euo pipefail

ROOT="/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff"
INIT_CKPT="${INIT_CKPT:-/data2/llj_imagewam_20261127/runs/ur3_flux2_4b_stage3_bal_s2500/checkpoints/weights/soup3_50_50.pt}"
OUT="${OUT:-/data2/llj_imagewam_20261127/runs/ur3_1269_rec_branch_s4000}"
GPU_ID="${GPU_ID:-3}"
CPU_SET="${CPU_SET:-48-63}"
PORT="${PORT:-29655}"

if [ ! -f "$INIT_CKPT" ]; then
  echo "ABORT: INIT_CKPT missing: $INIT_CKPT" >&2
  exit 1
fi

GPU_MEM=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
echo "Pre-launch GPU ${GPU_ID} memory.used = ${GPU_MEM} MiB"
if [ "${GPU_MEM}" -ge 500 ]; then
  echo "ABORT: GPU ${GPU_ID} occupied (${GPU_MEM} MiB)" >&2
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
  task=ur3_1269_rec_flux2_klein_4b_imagewam \
  output_dir="$OUT" \
  seed=123 \
  learning_rate=3e-5 \
  warmup_steps=150 \
  max_steps=4000 \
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
