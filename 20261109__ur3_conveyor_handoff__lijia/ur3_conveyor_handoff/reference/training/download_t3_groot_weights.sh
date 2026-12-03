#!/usr/bin/env bash
# T3 C3: 下载 GR00T N1.7 微调要的两个模型到项目 HF 缓存 ($PROJ/.cache/huggingface, env.sh 的 HF_HOME)。
#   nvidia/GR00T-N1.7-3B (6.93 GB, 公开) + nvidia/Cosmos-Reason2-2B (4.89 GB, 受限: 同意许可后自动放行, 项目令牌已有权限)。
#   GR00T 建模型时先 from_pretrained 整个 Cosmos-Reason2-2B 当视觉语言底座, 再加载 GR00T 的权重, 所以两个都要。
#   用户 10-21 同意下载 ("可以下载 nvidia/GR00T-N1.7-3B 和 nvidia/Cosmos-Reason2-2B 到 65 号机项目缓存，用项目的 HF 令牌")。
#   令牌从 $PROJ/.hf_token 读, 不打印。断了重跑会续传。
# 用法 (65 号机): tmux new -d -s cgy_t3_groot_dl 'bash ~/workspace/chenguangyu/code/scripts/download_t3_groot_weights.sh'
set -uo pipefail
PS1="${PS1:-}"
source "$HOME/workspace/chenguangyu/env.sh"
LOG="$RUNS/fast_manipulation/groot/download_weights.log"
mkdir -p "$(dirname "$LOG")"
echo "==== [$(date '+%F %T')] 下载到 $HF_HOME" | tee -a "$LOG"
"$PROJ/envs/$ENV_GROOT/bin/python" -I - <<'PY' 2>&1 | grep -v -i "token" | tee -a "$LOG"
import os
from huggingface_hub import snapshot_download
tok = open(os.path.join(os.environ["PROJ"], ".hf_token")).read().strip()
for repo in ("nvidia/GR00T-N1.7-3B", "nvidia/Cosmos-Reason2-2B"):
    path = snapshot_download(repo, token=tok, max_workers=8)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
    print(f"{repo} -> {path} ({size / 1e9:.2f} GB)", flush=True)
PY
echo "__DONE__ [$(date '+%F %T')]" | tee -a "$LOG"
