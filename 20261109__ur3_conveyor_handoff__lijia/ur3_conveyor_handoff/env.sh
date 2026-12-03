#!/usr/bin/env bash
# 交接包的路径变量（所有脚本第一行 source 它）。用法：
#   export E15_PKG=/你解压的地方/ur3_conveyor_handoff      # 交接包根目录（README.md 所在的目录）
#   export E15_PY=/你的 Isaac Sim 6.1 环境/bin/python      # 装好 isaacsim 6.1.0.0 的 Python 3.12（见 环境安装与注意事项.md）
#   source $E15_PKG/env.sh
# 变量名和我们服务器上的一样（PROJ / CODE_ROOT / T3 / T3_DATA / RUNS），脚本不用改。所有缓存都放在包里的 .cache/，不往家目录写。
: "${E15_PKG:?先 export E15_PKG=<交接包根目录>}"
export PROJ="$E15_PKG"
export CODE_ROOT="$PROJ/code"
export DATA_ROOT="$PROJ/data"
export RUNS="$PROJ/runs"
export T3="$CODE_ROOT/fast_manipulation"
export T3_DATA="$DATA_ROOT/fast_manipulation"
export E15_PY="${E15_PY:-$PROJ/envs/cgy_isaac61/bin/python}"   # 默认找包里的 envs/cgy_isaac61（如果你把环境装在那儿）
[ -x "$E15_PY" ] || echo "[env.sh] 提醒：E15_PY=$E15_PY 不存在，跑仿真前先装好 Isaac Sim 6.1 并 export E15_PY" >&2

# Isaac Sim / Kit 的缓存和日志（海量小文件，放本地盘，别放 NFS）
export OMNI_KIT_ACCEPT_EULA=YES
export OMNI_CACHE_ROOT="$PROJ/.cache/omni"
export XDG_CACHE_HOME="$PROJ/.cache/xdg"
export OMNI_CONFIG_PATH="$PROJ/.config/omni"
if [ ! -f "$OMNI_CONFIG_PATH/omniverse.toml" ]; then
    mkdir -p "$OMNI_CONFIG_PATH" "$PROJ/.cache/omni_logs"
    printf '[paths]\nlogs_root = "%s"\n' "$PROJ/.cache/omni_logs" > "$OMNI_CONFIG_PATH/omniverse.toml"
fi
export PIP_CACHE_DIR="$PROJ/.cache/pip"
export TORCH_HOME="$PROJ/.cache/torch"
export CUDA_CACHE_PATH="$PROJ/.cache/nv"
# 不让 ~/.local 里的包盖过 Isaac 环境里的版本（我们在共用账号上踩过：别人装的 psutil 7.x 把 isaacsim 要的 5.9.8 顶掉了）
export PYTHONNOUSERSITE=1
# 检查网页只扫动作 B 和动作 C（video_gallery.py；我们服务器上那份还扫别的实验，包里没有）
export GAL_ONLY="${GAL_ONLY:-e15b,e15c}"
