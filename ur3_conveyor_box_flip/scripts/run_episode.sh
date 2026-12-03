#!/usr/bin/env bash
# Run a single UR3 conveyor express-box flipping episode cleanly on a chosen physical GPU.
# Usage:
#   GPU=1 bash ur3_conveyor_box_flip/scripts/run_episode.sh --out ur3_conveyor_box_flip/runs/smoke_s0 --box-id kraft_std_m --qr-init bottom --seed 0 --headless
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../env.sh"

GPU="${GPU:-1}"
PY="$BOX_ISAAC_PY"
RT="$UR3_SCENE_RUNTIME"
export ISAACLAB_PATH="$RT/vendor/IsaacLab"

pp="$RT:$BOX_PROJ/src"
for d in "$ISAACLAB_PATH"/source/*; do
    [ -d "$d" ] && pp="$pp:$d"
done
export PYTHONPATH="$pp${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ] && export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] && export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"

gomp="$("$PY" -c 'import importlib.util,pathlib; s=importlib.util.find_spec("torch"); print(pathlib.Path(s.origin).parent/"lib/libgomp.so.1" if s and s.origin else "")' 2>/dev/null || true)"
[ -f "$gomp" ] && export LD_PRELOAD="$gomp${LD_PRELOAD:+:$LD_PRELOAD}"

export CUDA_VISIBLE_DEVICES="$GPU"

mkdir -p "$BOX_PROJ/.cache/kit_portable" "$BOX_PROJ/.cache/omni_logs"
KIT_ARGS="--kit_args=--portable-root $BOX_PROJ/.cache/kit_portable --/log/file=$BOX_PROJ/.cache/omni_logs/kit_$$.log --/rtx/rendermode=RaytracedLighting --/rtx/post/dlss/execMode=2 --/rtx/reflections/enabled=false --/rtx/indirectDiffuse/enabled=false --/rtx/ambientOcclusion/enabled=false --/renderer/multiGpu/enabled=false --/renderer/multiGpu/activeCudaGpus=0, --/plugins/carb.tasking.plugin/threadCount=6"

exec "$PY" "$BOX_PROJ/src/box_flip_env.py" \
    --viz kit \
    --livestream 0 \
    --device cuda:0 \
    "$KIT_ARGS" \
    "$@"
