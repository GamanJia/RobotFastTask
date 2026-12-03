#!/usr/bin/env bash
# T3 M3: 微调我们自己的 π0.5 (fm/policies/openpi_lehome.py, openpi 原生 JAX)。
#   1. 归一化参数 (没有才算)  2. 冒烟 20 步  3. 正式训练 (已有同名实验就续训)
# 产物: $RUNS/fast_manipulation/openpi/{assets,checkpoints}/<配置>/<实验>/, 日志 t3_train_<配置>_<实验>.log
#
# 用法 (服务器, tmux):
#   CONFIG=pi05_lehome_lora EXP=lora_run1 MIN_FREE_MIB=30000 \
#     tmux new -d -s cgy_t3_train "bash ~/workspace/chenguangyu/code/scripts/train_t3_pi05.sh"
#   全量 (2 卡 FSDP): CONFIG=pi05_lehome_full EXP=full_run1 N_GPU=2 MIN_FREE_MIB=40000 ...
#   多卡数据并行 (全局 batch 32 平分到各卡, 必须整除): N_GPU=4 STEPS=20000 XLA_MEM=0.7 ...
#     每张卡一个进程 (jax.distributed), 进程间走 NCCL 共享内存 (NCCL_P2P_DISABLE=1)。不能单进程多卡: 节点 65 卡间 P2P
#     是坏的, 卡间直拷静默出错 (全零)、NCCL 默认设置会挂死 (troubleshooting #43)。rank 0 的输出进主日志, 其它进 <日志>.rank<i>
#     已有同名实验就续训, 可以换卡数 (比如单卡存的档用 4 卡接着训, 全局 batch 不变)
#   XLA_PREALLOC=false: 按需占显存 (上限仍是 XLA_MEM 比例), 和别人的进程共用一张卡时用
set -uo pipefail
PS1="${PS1:-}"
source "$HOME/workspace/chenguangyu/env.sh"

CONFIG="${CONFIG:-pi05_lehome_lora}"
EXP="${EXP:-lora_run1}"
N_GPU="${N_GPU:-1}"
# GPUS=1,2,3,4: 显式指定卡号, 不走登记表。在别的节点 (61–64) 上跑必须这样给: 登记表 $RUNS/.gpu_claim_* 只记卡号不记节点,
#   是给 65 号机用的, 别的节点上 claim_gpu 会和 65 的登记互相挡。先用 find_gpu 找空卡, 并确认卡没坏 (troubleshooting #45)
GPUS="${GPUS:-}"
[ -n "$GPUS" ] && N_GPU=$(awk -F, '{print NF}' <<< "$GPUS")
# OUT / LOG 可以从外面给（E13: OUT=$RUNS/fast_manipulation/e13/openpi, LOG=.../e13/logs/train_<编号>.log）;
# TS=1: 日志每行加时间戳 (scripts/ts_lines.py)
OUT="${OUT:-$RUNS/fast_manipulation/openpi}"
LOG="${LOG:-$OUT/t3_train_${CONFIG}_${EXP}.log}"
mkdir -p "$OUT" "$(dirname "$LOG")"
if [ "${TS:-0}" = 1 ]; then exec > >(python3 -u "$CODE_ROOT/scripts/ts_lines.py" | tee -a "$LOG") 2>&1
else exec > >(tee -a "$LOG") 2>&1; fi
TSPID=$!
# 退出前等日志管道写完最后几行: 脚本一退出, tmux 就给整个会话发 SIGHUP, ts_lines / tee 来不及写的最后几行 (比如 __DONE__) 会丢,
# 队列就会把训完的任务当成失败重起 (10-25 E13 的 LIBERO 评测碰到过, troubleshooting #61)
finish_log() { exec 1>&- 2>&-; wait "$TSPID" 2>/dev/null || sleep 3; }
echo "==== [$(date '+%F %T')] $CONFIG / $EXP, $N_GPU 卡, 节点 $(hostname)"

[ -f "$T3_DATA/lerobot/work/lehome/four_types_merged/.cgy_convert.done" ] || { echo "!! v2.1 数据还没转好 (setup_t3_m3.sh)"; exit 2; }
gs=""
if [ -n "$GPUS" ]; then
    gs="$GPUS"
elif [ "$(hostname)" != nnmc65 ]; then
    echo "!! 不在 nnmc65 上, 要用 GPUS=... 显式给卡号"; exit 3
else
    for i in $(seq 1 "$N_GPU"); do
        g=$(claim_gpu "t3_train_${EXP}_$i" "${MIN_FREE_MIB:-30000}" 30) || true
        [ -n "${g:-}" ] || { echo "!! 第 $i 张卡没有空的 (要 ${MIN_FREE_MIB:-30000} MiB 空闲, util<=30%)"; gpu_status; exit 3; }
        gs="${gs:+$gs,}$g"
    done
    ( while kill -0 $$ 2>/dev/null; do for i in $(seq 1 "$N_GPU"); do touch -c "$RUNS/.gpu_claim_t3_train_${EXP}_$i"; done; sleep 600; done ) &
    trap 'for i in $(seq 1 "$N_GPU"); do release_gpu "t3_train_${EXP}_$i"; done' EXIT
fi
export CUDA_VISIBLE_DEVICES="$gs"
echo "GPU: $gs"

venv_on cgy_openpi_train || exit 1
cd "$THIRD_PARTY/openpi" || exit 1
export HF_LEROBOT_HOME="$T3_DATA/lerobot/work"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_MEM:-0.85}"   # 训练要大块显存; 共用卡上别人占着几 GB, 别设满
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PREALLOC:-true}"
# -u: python -I 会忽略 PYTHONUNBUFFERED, 输出进管道 (tee) 时 stdout 整块缓冲, train.py 的 "Step N: loss=..." 要攒满 8 KB 才出来
# CPUS=32-63,96-127: 绑到和这几张卡同一个 NUMA 节点的 CPU 上 (nvidia-smi topo -m 的 CPU Affinity)。
#   多卡时卡也要选同一个 NUMA 节点的: 63 号机 GPU 1-3 + 4 跨了两个 CPU, NCCL 走共享内存时每步多花约 2 s (2026-10-17 实测)
PYE() { ${CPUS:+taskset -c "$CPUS"} python -I -u "$T3/fm/policies/openpi_lehome.py" "$@"; }
run_train() {  # run_train <train 的参数...>: 单卡直接跑; 多卡每张卡一个进程
    if [ "$N_GPU" -le 1 ]; then PYE train "$@"; return $?; fi
    local port=29900 i r rc=0 gl pids=()
    while ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$port\$"; do port=$((port + 1)); done
    IFS=, read -ra gl <<< "$gs"
    echo "-- $N_GPU 个进程, 卡 $gs, 协调端口 $port"
    for i in "${!gl[@]}"; do
        (
            export CUDA_VISIBLE_DEVICES="${gl[$i]}" T3_DIST_NPROC="$N_GPU" T3_DIST_RANK="$i" \
                   T3_DIST_ADDR="127.0.0.1:$port" NCCL_P2P_DISABLE=1
            if [ "$i" = 0 ]; then PYE train "$@"; else PYE train "$@" > "$LOG.rank$i" 2>&1; fi
        ) &
        pids+=($!)
    done
    # 一个进程出错, 其它的会在集合通信里一直等下去 -> 一起停掉
    for i in "${!pids[@]}"; do
        wait -n "${pids[@]}"; r=$?
        if [ "$r" != 0 ]; then rc=$r; echo "!! 有进程退出码 $r, 停掉其它进程"; kill "${pids[@]}" 2>/dev/null; break; fi
    done
    wait "${pids[@]}" 2>/dev/null
    return $rc
}

# 归一化参数: 这个配置的 assets 下已经有了 (哪个数据集都算, 比如 E9 / M6 的配置是事先复制好的) 就直接用
# (10-22 前这里写死了 lehome/four_types_merged, 换了数据集的配置会重新算一份、盖掉事先放好的那份 —— E9 就是这样)
ASSETS=$(ls "$OUT"/assets/"$CONFIG"/*/*/norm_stats.json 2>/dev/null | head -1)
[ -n "$ASSETS" ] || ASSETS="$OUT/assets/$CONFIG/lehome/four_types_merged/norm_stats.json"
if [ ! -f "$ASSETS" ]; then
    echo "-- [$(date '+%T')] 归一化参数"
    # 只需要状态和动作, 但 openpi 的统计脚本每帧都要解码 3 路视频, 全量要一两个小时; 随机抽 NORM_FRAMES 帧 (默认 32000, 约 12%)
    PYE norm_stats --config "$CONFIG" --max_frames "${NORM_FRAMES:-32000}" || { echo "!! norm_stats 失败"; exit 4; }
fi
echo "-- norm_stats: $(ls -la "$ASSETS" 2>/dev/null)"

CK="$OUT/checkpoints/$CONFIG"
# SKIP_SMOKE=1: 不冒烟 (E13 每个基准只冒烟一个配置, 其余跳过: 全量微调的冒烟存档每个约 31 GB)
if [ "${SKIP_SMOKE:-0}" != 1 ] && [ ! -f "$OUT/.smoke_${CONFIG}.ok" ]; then   # 只看标记: 冒烟存档删掉之后不用再冒烟一次
    echo "-- [$(date '+%T')] 冒烟 20 步"
    # 多卡 (比如 2 卡 FSDP 的全量配置) 的冒烟也要每卡一个进程: 单进程看两张卡会走坏掉的卡间 P2P (troubleshooting #43)
    run_train --config "$CONFIG" --exp_name smoke --overwrite --steps 20 ${BATCH:+--batch_size "$BATCH"} \
        $( [ "${NO_EMA:-0}" = 1 ] && echo --no_ema ) || { echo "!! 冒烟失败"; exit 5; }
    touch "$OUT/.smoke_${CONFIG}.ok"
fi
# SMOKE_ONLY=1: 冒烟完就退出 (E13 用来先测显存和速度)
if [ "${SMOKE_ONLY:-0}" = 1 ]; then echo "__DONE__ rc=0 [$(date '+%F %T')] 只冒烟: $OUT/checkpoints/$CONFIG/smoke"; finish_log; exit 0; fi

echo "-- [$(date '+%T')] 正式训练 $EXP"
# STEPS: 总步数 (默认用配置里的 30k), 余弦退火终点跟着改。
#   L40S 单卡 batch 32 每步 4.3 s, GPU 利用率 100% (算力瓶颈, 2026-10-17 实测), 30k 步单卡要 36 h -> 多卡 + 减步数
STEPS_ARG=(); [ -n "${STEPS:-}" ] && STEPS_ARG=(--num_train_steps "$STEPS")
# INIT_FROM=<params 目录>: 从已有存档热启动一个新实验 (新的余弦学习率, 优化器从零), 比如 LoRA 训完 2 万步接着训
[ -n "${INIT_FROM:-}" ] && STEPS_ARG+=(--init_from "$INIT_FROM")
# BATCH=16: 改全局 batch (2 卡 FSDP 全量微调 batch 32 在每卡 39 GB 上爆显存, 2026-10-18 21:26)
[ -n "${BATCH:-}" ] && STEPS_ARG+=(--batch_size "$BATCH")
# NO_EMA=1: 不要 EMA 副本 (全量微调省显存)
[ "${NO_EMA:-0}" = 1 ] && STEPS_ARG+=(--no_ema)
# STRETCH=1.3: E13 补步数 (总步数、预热、余弦长度都乘这个比例; STEPS 给的是干净档的步数)
[ -n "${STRETCH:-}" ] && STEPS_ARG+=(--stretch "$STRETCH")
if [ -d "$CK/$EXP" ]; then run_train --config "$CONFIG" --exp_name "$EXP" --resume "${STEPS_ARG[@]}"
else run_train --config "$CONFIG" --exp_name "$EXP" "${STEPS_ARG[@]}"; fi
rc=$?
echo "__DONE__ rc=$rc [$(date '+%F %T')] $CK/$EXP"
finish_log
