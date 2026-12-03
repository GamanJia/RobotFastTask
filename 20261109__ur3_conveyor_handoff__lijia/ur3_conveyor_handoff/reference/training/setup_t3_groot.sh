#!/usr/bin/env bash
# T3 C3: GR00T N1.7 对照的准备 (docs/T3_下一阶段研究计划.md 第 0 节, 第 4 段)。
#   1. cgy_groot (uv venv, py3.10) = Isaac-GR00T "GR00T N1.7 Release" (23ace64) 按它的 uv.lock 装 (torch 2.7.1 cu128,
#      flash-attn 2.7.4 现成轮子); venv / uv 缓存 / uv 托管的 python 都在 $PROJ (env.sh 的 UV_* 变量)
#   2. 数据视图 $T3_DATA/lerobot/work/lehome/four_types_merged_groot: data/ videos/ 软链到 openpi 用的 v2.1 数据集,
#      meta/ 复制一份再放进 fm/data/groot_lehome/modality.json —— GR00T 会往 meta/ 里写 stats.json / relative_stats.json,
#      不能写进 openpi 那份
#   3. 验证: import gr00t / flash_attn, torch 能看到卡, 能按 NEW_EMBODIMENT 读数据视图的第一帧
#   每步幂等, 完成标记 $PROJ/envs/.cgy_groot.<步骤>.done。微调另写 (train_t3_groot.sh, 要每卡 40 GB 以上的 2–4 张卡)。
# 用法 (服务器, tmux):
#   tmux new -d -s cgy_t3_groot "bash ~/workspace/chenguangyu/code/scripts/setup_t3_groot.sh 2>&1 | tee -a ~/workspace/chenguangyu/runs/fast_manipulation/t3_setup_groot.log"
set -uo pipefail
PS1="${PS1:-}"
source "$HOME/workspace/chenguangyu/env.sh"

GR="$THIRD_PARTY/Isaac-GR00T"
VENV="$PROJ/envs/$ENV_GROOT"
MARK="$PROJ/envs/.$ENV_GROOT"
SRC="$T3_DATA/lerobot/work/lehome/four_types_merged"
VIEW="$T3_DATA/lerobot/work/lehome/four_types_merged_groot"
export UV_PYTHON_PREFERENCE=only-managed UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=8 GIT_LFS_SKIP_SMUDGE=1

step() { echo; echo "==== [$(date '+%F %T')] $*"; }
done_or() { [ -f "$MARK.$1.done" ]; }
mark() { touch "$MARK.$1.done"; echo "  -> $1 完成"; }
die() { echo "!! [$(date '+%F %T')] $*" >&2; exit 1; }

echo "Isaac-GR00T: $(git -C "$GR" log -1 --format='%h %ad %s' --date=short)"
if ! done_or sync; then
    step "1/3 uv sync (按 uv.lock) -> $VENV"
    cd "$GR" || die "cd $GR"
    UV_PROJECT_ENVIRONMENT="$VENV" uv sync --frozen --python 3.10 || die "uv sync"
    mark sync
fi

if ! done_or view; then
    step "2/3 数据视图 $VIEW"
    [ -f "$SRC/meta/info.json" ] || die "没有 v2.1 数据集 $SRC (setup_t3_m3.sh 转的)"
    mkdir -p "$VIEW/meta"
    for d in data videos; do [ -e "$VIEW/$d" ] || ln -s "$SRC/$d" "$VIEW/$d"; done
    for f in info.json tasks.jsonl episodes.jsonl episodes_stats.jsonl; do
        [ -f "$VIEW/meta/$f" ] || cp "$SRC/meta/$f" "$VIEW/meta/$f"
    done
    cp "$T3/fm/groot/modality.json" "$VIEW/meta/modality.json" || die "没有 $T3/fm/groot/modality.json (fm/data/ 不会同步到服务器, 所以放在 fm/groot/)"
    ls -la "$VIEW" "$VIEW/meta"
    mark view
fi

if ! done_or verify; then
    step "3/3 验证"
    PY="$VENV/bin/python"
    case "$PY" in "$PROJ"/*) ;; *) die "python 不在 \$PROJ 下" ;; esac
    "$PY" -I -c "import sys, torch, flash_attn, gr00t; print('python', sys.version.split()[0], '| torch', torch.__version__, torch.version.cuda, '| flash_attn', flash_attn.__version__)" || die "import"
    g=$(claim_gpu t3_groot_verify 4000 60) || true
    if [ -n "${g:-}" ]; then
        CUDA_VISIBLE_DEVICES="$g" "$PY" -I -c "import torch; print('GPU', torch.cuda.get_device_name(0), torch.cuda.is_available())" || die "torch 看不到卡"
        release_gpu t3_groot_verify
    else
        echo "  (没空卡, 跳过 GPU 检查)"
    fi
    echo "-- \$HOME 下 (workspace 以外) 新出现的文件 (应该没有我们的):"
    find "$HOME" -maxdepth 3 -newer "$MARK.view.done" -not -path "*/workspace/*" -not -path "*/.nvidia-omniverse/*" 2>/dev/null | head -20
    mark verify
fi
echo "__DONE__ [$(date '+%F %T')] $ENV_GROOT 装好: $VENV; 数据视图 $VIEW"
