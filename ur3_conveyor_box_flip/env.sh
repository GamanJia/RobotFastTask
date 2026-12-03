#!/usr/bin/env bash
# Environment configuration for ur3_conveyor_box_flip (100% self-contained caches/logs).
# Usage: source /data1/zw/robotics/llj/ur3_conveyor_box_flip/env.sh

BOX_PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export BOX_PROJ
export BOX_WORKSPACE_ROOT="$(cd "$BOX_PROJ/.." && pwd)"

# Read-only reference to shared UR3 robot + conveyor runtime (never written to)
export UR3_SCENE_RUNTIME="${UR3_SCENE_RUNTIME:-$BOX_WORKSPACE_ROOT/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/code/UR3_Conveyor_Scene/runtime}"

# Default Isaac Sim 6.1 Python interpreter (prefer full IsaacLab venv)
if [ -z "${BOX_ISAAC_PY:-}" ]; then
    if [ -x "$BOX_WORKSPACE_ROOT/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/.venvs/isaac61/bin/python" ]; then
        export BOX_ISAAC_PY="$BOX_WORKSPACE_ROOT/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/.venvs/isaac61/bin/python"
    elif [ -x "$BOX_WORKSPACE_ROOT/.venv-isaac61/bin/python" ]; then
        export BOX_ISAAC_PY="$BOX_WORKSPACE_ROOT/.venv-isaac61/bin/python"
    else
        export BOX_ISAAC_PY="python3"
    fi
fi

# Isolate ALL Isaac Sim / Kit / XDG / CUDA caches and logs inside BOX_PROJ/.cache
export OMNI_KIT_ACCEPT_EULA=YES
export OMNI_KIT_DISABLE_TELEMETRY=1
export OMNI_CACHE_ROOT="$BOX_PROJ/.cache/omni"
export XDG_CACHE_HOME="$BOX_PROJ/.cache/xdg"
export OMNI_CONFIG_PATH="$BOX_PROJ/.config/omni"
export CUDA_CACHE_PATH="$BOX_PROJ/.cache/nv"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "$OMNI_CACHE_ROOT" "$XDG_CACHE_HOME" "$OMNI_CONFIG_PATH" "$BOX_PROJ/.cache/omni_logs" "$CUDA_CACHE_PATH"
if [ ! -f "$OMNI_CONFIG_PATH/omniverse.toml" ]; then
    printf '[paths]\nlogs_root = "%s"\n' "$BOX_PROJ/.cache/omni_logs" > "$OMNI_CONFIG_PATH/omniverse.toml"
fi
