#!/usr/bin/env bash
# T3 C3: GR00T N1.7 微调 (LeHome 4 类 1000 条示教, NEW_EMBODIMENT, 模态配置 fm/groot/lehome_config.py)。
#   底座 nvidia/GR00T-N1.7-3B (HF 缓存里已有, 离线加载); 数据 = setup_t3_groot.sh 建的数据视图 four_types_merged_groot。
#   GR00T 默认配方: 冻结视觉和语言 (tune_llm / tune_visual = False), 训投影层 + 扩散动作头; 全局 batch 64, lr 1e-4。
#   卡: 默认 6、7 号 (65 号机上同一 NUMA, CPU 32-63,96-127; 别的节点用 GPUS / CPUS 给); torchrun 每卡一个进程, NCCL_P2P_DISABLE=1 (65 号机卡间 P2P 坏的,
#   troubleshooting #43); 自己在登记表里登记这几张卡 (每 10 分钟刷新), 免得评测队列挑走。
#   SMOKE=1: 只训 20 步、每 10 步存一次 (测显存、速度、存档), 输出 <EXP>_smoke
# 用法 (65 号机): tmux new -d -s cgy_t3_groot_train 'SMOKE=1 bash ~/workspace/chenguangyu/code/scripts/train_t3_groot.sh'
#   正式: tmux new -d -s cgy_t3_groot_train 'STEPS=20000 bash ~/workspace/chenguangyu/code/scripts/train_t3_groot.sh'
set -uo pipefail
PS1="${PS1:-}"
source "$HOME/workspace/chenguangyu/env.sh"
GR="$THIRD_PARTY/Isaac-GR00T"
VENV="$PROJ/envs/$ENV_GROOT"
# VIEW / OUT / LOG 可以从外面给 (E13: VIEW=$T3_DATA/lerobot/work/e13/<数据集>_groot, OUT=$RUNS/fast_manipulation/e13/groot)
VIEW="${VIEW:-$T3_DATA/lerobot/work/lehome/four_types_merged_groot}"
OUT="${OUT:-$RUNS/fast_manipulation/groot}"
# EMB: 机器人标签 (LIBERO 用官方的 LIBERO_PANDA, 模态配置是 GR00T 自带的 -> MODCFG=none)
EMB="${EMB:-NEW_EMBODIMENT}"; MODCFG="${MODCFG:-$T3/fm/groot/lehome_config.py}"
EXP="${EXP:-groot_n17_lehome}"
GPUS="${GPUS:-6,7}"; CPUS="${CPUS:-32-63,96-127}"
STEPS="${STEPS:-10000}"; BS="${BS:-64}"; LR="${LR:-1e-4}"; SAVE="${SAVE:-2000}"; WORKERS="${WORKERS:-8}"
if [ "${SMOKE:-0}" = 1 ]; then EXP="${EXP}_smoke"; STEPS=20; SAVE=10; fi
# TUNE_VISUAL=1: 视觉编码器也放开训 (官方默认冻结; 10-22 用户要求对照: 冻结视觉可能是 GR00T 叠不好的主因);
# ACCUM=2: 梯度累积 (全局 batch 不变, 每卡每次只算一半, 放开视觉后省显存)
EXTRA=()
[ "${TUNE_VISUAL:-0}" = 1 ] && EXTRA+=(--tune-visual)
[ -n "${ACCUM:-}" ] && EXTRA+=(--gradient-accumulation-steps "$ACCUM")
# GC=1: 梯度检查点 (官方入口没暴露, 用 fm/groot/launch_finetune_gc.py 包一层); 放开视觉时 2 卡每卡 8 个样本仍爆显存 (10-22)
ENTRY="gr00t/experiment/launch_finetune.py"
if [ "${GC:-0}" = 1 ]; then ENTRY="$T3/fm/groot/launch_finetune_gc.py"; EXTRA+=(--gradient-checkpointing); fi
# SEED: 训练种子 (GR00T 用 config.data.seed, 官方入口没暴露 -> 也走包装入口); 不给就是官方默认 42
if [ -n "${SEED:-}" ]; then ENTRY="$T3/fm/groot/launch_finetune_gc.py"; EXTRA+=(--seed "$SEED"); fi
[ "$MODCFG" != none ] && EXTRA+=(--modality-config-path "$MODCFG")
# SAVE_LIMIT: 最多留几个存档 (官方默认 5); SAVE_ONLY_MODEL=1: 只存模型权重, 不存优化器状态 (一个完整存档约 36 GB, E13 只要最后的模型来评测)
[ -n "${SAVE_LIMIT:-}" ] && EXTRA+=(--save-total-limit "$SAVE_LIMIT")
[ "${SAVE_ONLY_MODEL:-0}" = 1 ] && EXTRA+=(--save-only-model)
[ -f "$VIEW/meta/modality.json" ] || { echo "!! 数据视图没有 meta/modality.json"; exit 2; }
mkdir -p "$OUT"
LOG="${LOG:-$OUT/$EXP.log}"
mkdir -p "$(dirname "$LOG")"
# TS=1: 日志每行加时间戳 (scripts/ts_lines.py)
TSF=(cat); [ "${TS:-0}" = 1 ] && TSF=(python3 -u "$CODE_ROOT/scripts/ts_lines.py")
N=$(awk -F, '{print NF}' <<< "$GPUS")
IFS=, read -ra GL <<< "$GPUS"
if [ "$(hostname)" = nnmc65 ]; then  # 登记表只记卡号不记节点 (troubleshooting #45): 只在 65 号机上登记
    ( while :; do for g in "${GL[@]}"; do echo "$g" > "$RUNS/.gpu_claim_t3_groot_$g"; done; sleep 600; done ) &
    REFRESH=$!
    trap 'kill $REFRESH 2>/dev/null; for g in "${GL[@]}"; do rm -f "$RUNS/.gpu_claim_t3_groot_$g"; done' EXIT
fi
port=29700
while ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$port\$"; do port=$((port + 1)); done
echo "==== [$(date '+%F %T')] GR00T N1.7 微调 $EXP: 卡 $GPUS, $STEPS 步, batch $BS, lr $LR, 每 $SAVE 步存档, ${EXTRA[*]:-视觉语言冻结} -> $OUT/$EXP" | tee -a "$LOG"
cd "$GR" || exit 1
# 不能用 HF_HUB_OFFLINE=1: transformers 加载 Cosmos-Reason2 的分词器时 (_patch_mistral_regex -> is_base_mistral) 一定会调
# model_info 查一次, 离线模式下直接抛 OfflineModeIsEnabled (10-21)。文件都在缓存里, 在线只查元数据 / 校验, 不会重下;
# Cosmos-Reason2-2B 是受限模型, 带上项目令牌 (从文件读, 不打印)
export CUDA_VISIBLE_DEVICES="$GPUS" NCCL_P2P_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
unset HF_HUB_OFFLINE
HF_TOKEN="$(cat "$PROJ/.hf_token")"; export HF_TOKEN
taskset -c "$CPUS" "$VENV/bin/torchrun" --nproc_per_node="$N" --master_port="$port" "$ENTRY" \
    --base-model-path nvidia/GR00T-N1.7-3B --dataset-path "$VIEW" --embodiment-tag "$EMB" \
    --num-gpus "$N" --output-dir "$OUT/$EXP" \
    --max-steps "$STEPS" --global-batch-size "$BS" --learning-rate "$LR" --save-steps "$SAVE" \
    --dataloader-num-workers "$WORKERS" "${EXTRA[@]}" 2>&1 | "${TSF[@]}" | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "__DONE__ rc=$rc [$(date '+%F %T')] $OUT/$EXP" | tee -a "$LOG"
