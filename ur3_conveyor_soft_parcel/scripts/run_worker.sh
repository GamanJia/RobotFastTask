#!/usr/bin/env bash
# Run a persistent Isaac Sim 6.1 FEM soft-parcel worker on a chosen GPU with isolated Kit cache.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../env.sh"

GPU="${GPU:-1}"
KIT_DIR="${KIT_DIR:-$SOFT_PROJ/.cache/kit_portable}"
THREADS="${THREADS:-6}"
ENTRY="${ENTRY:-$SOFT_PROJ/src/soft_parcel_env.py}"
PY="$SOFT_ISAAC_PY"
RT="$UR3_SCENE_RUNTIME"
export ISAACLAB_PATH="$RT/vendor/IsaacLab"

pp="$RT:$SOFT_PROJ/src"
for d in "$ISAACLAB_PATH"/source/*; do
    [ -d "$d" ] && pp="$pp:$d"
done
export PYTHONPATH="$pp${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$THREADS"
[ -f /usr/share/vulkan/icd.d/nvidia_icd.json ] && export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] && export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"

gomp="$("$PY" -c 'import importlib.util,pathlib; s=importlib.util.find_spec("torch"); print(pathlib.Path(s.origin).parent/"lib/libgomp.so.1" if s and s.origin else "")' 2>/dev/null || true)"
[ -f "$gomp" ] && export LD_PRELOAD="$gomp${LD_PRELOAD:+:$LD_PRELOAD}"

export CUDA_VISIBLE_DEVICES="$GPU"

mkdir -p "$KIT_DIR" "$SOFT_PROJ/.cache/omni_logs"
KIT_ARGS="--kit_args=--portable-root $KIT_DIR --/log/file=$SOFT_PROJ/.cache/omni_logs/kit_${GPU}_$$.log --/rtx/rendermode=RaytracedLighting --/rtx/post/dlss/execMode=2 --/rtx/reflections/enabled=false --/rtx/indirectDiffuse/enabled=false --/rtx/ambientOcclusion/enabled=false --/renderer/multiGpu/enabled=false --/renderer/multiGpu/activeCudaGpus=0, --/plugins/carb.tasking.plugin/threadCount=$THREADS"

if [ -n "${CPUS:-}" ]; then
    exec taskset -c "$CPUS" "$PY" "$ENTRY" \
        --viz kit \
        --livestream 0 \
        --device cuda:0 \
        "$KIT_ARGS" \
        "$@"
else
    exec "$PY" "$ENTRY" \
        --viz kit \
        --livestream 0 \
        --device cuda:0 \
        "$KIT_ARGS" \
        "$@"
fi
