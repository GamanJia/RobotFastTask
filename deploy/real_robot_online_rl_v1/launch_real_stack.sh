#!/usr/bin/env bash
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${KIT_DIR}/../.." && pwd)"

_pick_py() {
  for cand in "$@"; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then
      echo "${cand}"
      return 0
    fi
  done
  command -v python3
}

JEV_PY="$(_pick_py "${JEV_PY:-}" "${PROJ_ROOT}/.venvs/fasttask/bin/python" "${PROJ_ROOT}/.venvs/visual_jev/bin/python" "${PROJ_ROOT}/runtime/venvs/visual_jev/bin/python")"
RL_PY="$(_pick_py "${RL_PY:-}" "${PROJ_ROOT}/.venvs/fasttask/bin/python" "${PROJ_ROOT}/.venvs/real_rl/bin/python" "${PROJ_ROOT}/runtime/venvs/imagewam/bin/python")"
JEV_SOCK="${JEV_SOCK:-/tmp/ur3_real_jev.sock}"
RL_SOCK="${RL_SOCK:-/tmp/ur3_real_online_rl.sock}"
RL_DEVICE="${RL_DEVICE:-auto}"
SAVE_DIR="${SAVE_DIR:-${KIT_DIR}/live_heads}"

# Override with real-site adapted weights once ready (auto-picks live_heads if USE_LIVE_HEADS=1)
JEV_LORA_DIR="${JEV_LORA_DIR:-${PROJ_ROOT}/models/offline/visual_jev_2b_v22/best_lora}"
CLOTH_HEAD="${CLOTH_HEAD:-${PROJ_ROOT}/runs/unified_bayes_exp/bayes_heads/ub_inv_core10_ls30.pt}"
PARCEL_HEAD="${PARCEL_HEAD:-${PROJ_ROOT}/models/rl/parcel_v3/parcel_v3_champion.pt}"
if [[ "${USE_LIVE_HEADS:-0}" == "1" ]]; then
  [[ -f "${SAVE_DIR}/cloth_real_online.pt" ]] && CLOTH_HEAD="${SAVE_DIR}/cloth_real_online.pt"
  [[ -f "${SAVE_DIR}/parcel_real_online.pt" ]] && PARCEL_HEAD="${SAVE_DIR}/parcel_real_online.pt"
fi

JEV_GPU="${JEV_GPU:-0}"
RL_GPU="${RL_GPU:-0}"

echo "[1/2] Starting Visual Jev-2B Router (${JEV_LORA_DIR}) on ${JEV_SOCK} (GPU=${JEV_GPU})..."
CUDA_VISIBLE_DEVICES="${JEV_GPU}" "${JEV_PY}" -u "${PROJ_ROOT}/src/visual_jev/jev_policy_server.py" \
  --lora-dir "${JEV_LORA_DIR}" \
  --base-model "${PROJ_ROOT}/models/pretrained_base/Jev-Vision-2B" \
  --socket "${JEV_SOCK}" &
JEV_PID=$!

echo "[2/2] Starting Unified Real Online RL Server on ${RL_SOCK} (GPU=${RL_GPU})..."
echo "      cloth_head=${CLOTH_HEAD}"
echo "      parcel_head=${PARCEL_HEAD}"
CUDA_VISIBLE_DEVICES="${RL_GPU}" "${RL_PY}" -u "${KIT_DIR}/real_online_rl_server.py" \
  --socket "${RL_SOCK}" \
  --device "${RL_DEVICE}" \
  --cloth-head "${CLOTH_HEAD}" \
  --parcel-head "${PARCEL_HEAD}" \
  --save-dir "${SAVE_DIR}" &
RL_PID=$!

trap 'echo "Stopping real-robot services..."; kill ${JEV_PID} ${RL_PID} 2>/dev/null || true' EXIT INT TERM
echo "[READY] Services running: jev_socket=${JEV_SOCK}  rl_socket=${RL_SOCK}"
wait
