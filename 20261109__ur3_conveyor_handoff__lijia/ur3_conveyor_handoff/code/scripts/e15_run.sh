#!/usr/bin/env bash
# （交接包版：路径改成用 $E15_PKG/env.sh 和 $E15_PY，别的和我们服务器上的一样；注释里的 61–65 号机、65 号机、登记表是我们集群的规矩，不用管）
# E15（UR3 传送带衣服展平）：用 cgy_isaac61（Isaac Sim 6.1）跑 fm/e15/ 下的脚本。
#   环境变量照场景包的 runtime/run.sh 设：
#     Isaac Lab 用场景包里的快照（PYTHONPATH 加 runtime/ 和快照的 source/*）；
#     接受 EULA、关遥测；Vulkan / EGL 指到 NVIDIA；预载 torch 自带的 libgomp。
#   GPU：CUDA 卡号（必须给）。只在 61–65 号机上用。65 号机上用的话，先看登记表 $RUNS/.gpu_claim_*，再登记自己用的卡。
# 用法（在要跑的那台机器上）：
#   GPU=2 bash ~/workspace/chenguangyu/code/scripts/e15_run.sh e15_env.py --layout <布局 json> --out <输出目录> --headless
set -uo pipefail
"${BASH_SOURCE[0]%/*}/../../.venvs/pi05_train/bin/python" "${BASH_SOURCE[0]%/*}/../tools/experiment_guard.py" || exit 78
PS1="${PS1:-}"
source "${E15_PKG:?先 export E15_PKG=<交接包根目录>}/env.sh" >/dev/null
GPU="${GPU:?要给 GPU（CUDA 卡号）}"
if [[ "$GPU" != 2 && "$GPU" != 3 ]]; then
  echo 'This project is restricted to physical GPUs 2 and 3 by the user.' >&2
  exit 64
fi
PY="$E15_PY"
RT="$CODE_ROOT/UR3_Conveyor_Scene/runtime"
export ISAACLAB_PATH="$RT/vendor/IsaacLab"
pp="$RT"
for d in "$ISAACLAB_PATH"/source/*; do [ -d "$d" ] && pp="$pp:$d"; done
export PYTHONPATH="$pp:$T3/fm/e15${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ACCEPT_EULA=YES OMNI_KIT_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ] && export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] && export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"
gomp="$("$PY" -c 'import importlib.util,pathlib; s=importlib.util.find_spec("torch"); print(pathlib.Path(s.origin).parent/"lib/libgomp.so.1" if s and s.origin else "")' 2>/dev/null || true)"
[ -f "$gomp" ] && export LD_PRELOAD="$gomp${LD_PRELOAD:+:$LD_PRELOAD}"
if [[ -n "${UR3_RECOVERY_ID:-}" ]]; then
  if [[ "$GPU" == 2 ]]; then export CUDA_VISIBLE_DEVICES="${UR3_GPU2_UUID:?}"; else export CUDA_VISIBLE_DEVICES="${UR3_GPU3_UUID:?}"; fi
else
  export CUDA_VISIBLE_DEVICES="$GPU"
fi
script="$1"; shift
# 和场景包的 portable_launch.py 一样：--viz kit（不给的话，物理的位姿不会同步到渲染，画面里机械臂和衣服一直是初始样子，10-27 踩过）、
# 关直播、RTX 用实时光照（不做反射、间接光、AO），快很多
KIT='--kit_args=--/rtx/rendermode=RaytracedLighting --/rtx/post/dlss/execMode=2 --/rtx/reflections/enabled=false --/rtx/indirectDiffuse/enabled=false --/rtx/ambientOcclusion/enabled=false'
exec "$PY" "$T3/fm/e15/$script" --viz kit --livestream 0 "$KIT${E15_KIT_EXTRA:+ $E15_KIT_EXTRA}" "$@"
