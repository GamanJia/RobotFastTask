#!/usr/bin/env bash
# T3 M2: 装 cgy_openpi (uv venv) = LeHome 第一名方案 lehome_solution + 它的 openpi 子模块 (π0.5, JAX)。
# 照它 setup.sh 的第 3、4 步写的隔离版, 不跑原脚本: 原脚本要 sudo apt, 还会无条件往 ~/.bashrc 追加 PATH、
# 把 uv 装进 ~/.local, 并把 openpi 切到最新 main 再 pull (不可复现)。这里:
#   - 子模块用父仓库记录的提交 (openpi c23745b, lehome-challenge fork 5ea947e), https, 跳过 LFS
#   - venv 落在 $PROJ/envs/cgy_openpi; 解释器用 uv 托管的 3.11 ($PROJ/.cache/uv_python)
#   - 仓库没提交 uv.lock, 只能现解析; 关键版本由它的 pyproject 钉住 (jax 0.5.3 / flax 0.10.2 / torch 2.7.1 / orbax 0.11.13)
#   - 每步幂等, 完成标记 $PROJ/envs/.cgy_openpi.<步骤>.done
#
# 用法 (服务器, tmux):
#   tmux new -d -s cgy_t3_openpi "bash ~/workspace/chenguangyu/code/scripts/setup_t3_openpi.sh 2>&1 | tee -a ~/workspace/chenguangyu/runs/fast_manipulation/t3_setup_openpi.log"
set -uo pipefail
PS1="${PS1:-}"
source "$HOME/workspace/chenguangyu/env.sh"

LS="$THIRD_PARTY/lehome_solution"
LS_COMMIT="ca73828d82b61ad6cf60a0069f67892359a902d7"   # lehome_solution main, 2026-08-16
VENV="$PROJ/envs/$ENV_OPENPI"
MARK="$PROJ/envs/.$ENV_OPENPI"

export UV_PYTHON_PREFERENCE=only-managed
export UV_HTTP_TIMEOUT=600
export UV_CONCURRENT_DOWNLOADS=8
export GIT_LFS_SKIP_SMUDGE=1

step() { echo; echo "==== [$(date '+%F %T')] $*"; }
done_or() { [ -f "$MARK.$1.done" ]; }
mark() { touch "$MARK.$1.done"; echo "  -> $1 完成"; }
die() { echo "!! [$(date '+%F %T')] $*" >&2; exit 1; }

# 1. 源码 + 子模块 (按父仓库记录的提交)
if ! done_or clone; then
    step "1/4 clone lehome_solution + 子模块 (openpi / lehome-challenge fork)"
    [ -d "$LS/.git" ] || git clone -q https://github.com/IliaLarchenko/lehome_solution.git "$LS" || die "clone"
    git -C "$LS" checkout -q "$LS_COMMIT" || die "checkout"
    git -C "$LS" submodule sync -q
    git -C "$LS" submodule update --init -q openpi lehome-challenge || die "submodule"
    for s in openpi lehome-challenge; do
        echo "  $s: $(git -C "$LS/$s" log -1 --format='%h %ad %s' --date=short)"
    done
    # openpi 自己的子模块 (third_party/aloha, libero 等) 推理用不到, 不拉
    mark clone
fi

# 2. uv sync (不装 dev extra)
if ! done_or sync; then
    step "2/4 uv sync -> $VENV (jax 0.5.3 / torch 2.7.1 cu126 / openpi editable)"
    cd "$LS" || die "cd $LS"
    UV_PROJECT_ENVIRONMENT="$VENV" uv sync --python 3.11 || die "uv sync"
    mark sync
fi

venv_on "$ENV_OPENPI" || die "激活 $VENV 失败"
case "$(command -v python)" in "$PROJ"/*) ;; *) die "python 不在 \$PROJ 下: $(command -v python)" ;; esac
# 以后往这个环境里装东西都带上约束, 防止把 numpy / jax / torch 顶掉
CONS="$PROJ/envs/.$ENV_OPENPI.constraints.txt"
printf '%s\n' "numpy==1.26.4" "pyarrow==23.0.0" "jax==0.5.3" "flax==0.10.2" "torch==2.7.1" > "$CONS"
export UV_CONSTRAINT="$CONS"

# 2b. pyarrow: 仓库没有 uv.lock, 现解析会拉到最新的 pyarrow (2026-10 是 26.0.0), 它要 numpy>=2,
#     而 pyproject 钉了 numpy<2 -> import 即崩。钉成 LeHome uv.lock 里的 23.0.0 (cgy_lehome 实测和 numpy 1.26 共存)
if ! done_or pins; then
    step "2b/4 钉 pyarrow==23.0.0 (配 numpy 1.26)"
    uv pip install "pyarrow==23.0.0" || die "pyarrow"
    mark pins
fi

# 3. lehome 包 (不带依赖, 和原 setup.sh 一样; 只为复用它的工具函数)
if ! done_or lehome; then
    step "3/4 uv pip install --no-deps -e lehome-challenge/source/lehome"
    uv pip install toml || die "toml"
    uv pip install --no-deps --editable "$LS/lehome-challenge/source/lehome" || die "lehome"
    mark lehome
fi

# 4. 验证: 版本 + JAX 能看到 GPU + 关键模块能 import
if ! done_or verify; then
    step "4/4 验证"
    python -I -c "import sys, jax, flax, torch, numpy, orbax.checkpoint as oc; print('python', sys.version.split()[0], '| jax', jax.__version__, '| flax', flax.__version__, '| torch', torch.__version__, '| numpy', numpy.__version__)" || die "import"
    g=$(claim_gpu t3_openpi_verify 8000 60) || true
    if [ -n "${g:-}" ]; then
        CUDA_VISIBLE_DEVICES="$g" XLA_PYTHON_CLIENT_PREALLOCATE=false python -I -c "import jax; print('jax devices on GPU $g:', jax.devices())" || die "jax 看不到 GPU"
        release_gpu t3_openpi_verify
    else
        echo "  (没空卡, 跳过 JAX GPU 检查)"
    fi
    python -I -c "import openpi, lehome_solution; from lehome_solution.shared.eval_wrapper import LeHomePolicyWrapper; from lehome_solution.policies import policy_config; print('openpi', openpi.__file__); print('lehome_solution OK')" || die "lehome_solution import"
    uv pip check || echo "!! uv pip check 报了冲突 (见上)"
    echo "-- \$HOME 下 (workspace 以外) 比参照时间新的文件 (同账号别人的也会出现):"
    find "$HOME" -maxdepth 3 -newer "$RUNS/fast_manipulation/.t3_leakcheck_ref" -not -path "*/workspace/*" -not -path "*/.nvidia-omniverse/*" -not -path "*/.codex*" 2>/dev/null | head -30
    mark verify
fi

touch "$PROJ/envs/.$ENV_OPENPI.done"
echo "__DONE__ [$(date '+%F %T')] cgy_openpi 装好: $VENV"
