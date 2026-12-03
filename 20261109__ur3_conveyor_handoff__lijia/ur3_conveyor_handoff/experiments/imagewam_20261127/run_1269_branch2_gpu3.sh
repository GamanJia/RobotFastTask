#!/usr/bin/env bash
# Phase 2 Parallel Branch-2 on GPU 3 (NUMA1 CPUs 48-63, strictly preemptible, save_every=1000).
# Diverse 1,269-episode Action-Precision + Full Visual Grounding run:
#   - Independent seed=123, warm-started from Stage-3 Balanced s2500 (57.75% expert6 / 4/14 pass)
#   - lambda_video=0.5, lambda_action=2.5, early_steps=20 (2.0x), gripper_w=1.5, lr=5e-5 cosine
#   - Exact same ur3_dataset_stats_1269.json normalizer as Mainline Branch-1 for clean Cross-Branch Souping!
# HARD RULE: Must vacate GPU 3 before 01:40 UTC (09:40 CST)!
set -euo pipefail

ROOT="/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff"
INIT_CKPT="${INIT_CKPT:-/data2/llj_imagewam_20261127/runs/ur3_flux2_4b_stage3_bal_s2500/checkpoints/weights/step_002500.pt}"
OUT="${OUT:-/data2/llj_imagewam_20261127/runs/ur3_1269_branch2_actprec_s4500}"
GPU_ID="${GPU_ID:-3}"
CPU_SET="${CPU_SET:-48-63}"
PORT="${PORT:-29655}"

GPU_MEM=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
echo "Pre-launch GPU ${GPU_ID} memory.used = ${GPU_MEM} MiB"
if [ "${GPU_MEM}" -ge 500 ]; then
  echo "ABORT: GPU ${GPU_ID} occupied (${GPU_MEM} MiB)" >&2
  exit 1
fi

mkdir -p "$OUT"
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
  seed=123 \
  learning_rate=5e-5 \
  warmup_steps=150 \
  max_steps=4500 \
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
