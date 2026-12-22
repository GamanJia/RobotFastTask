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

RL_PY="$(_pick_py "${RL_PY:-}" "${PROJ_ROOT}/.venvs/fasttask/bin/python" "${PROJ_ROOT}/.venvs/real_rl/bin/python" "${PROJ_ROOT}/runtime/venvs/imagewam/bin/python")"
CALIB="${CALIB:-${KIT_DIR}/workstation_calib.json}"
[[ -f "${CALIB}" ]] || CALIB="${KIT_DIR}/default_workstation_calib.json"
LEFT_IP="${LEFT_IP:-192.168.1.101}"
RIGHT_IP="${RIGHT_IP:-192.168.1.102}"
JEV_SOCK="${JEV_SOCK:-/tmp/ur3_real_jev.sock}"
RL_SOCK="${RL_SOCK:-/tmp/ur3_real_online_rl.sock}"
RL_GPU="${RL_GPU:-0}"

MODE="${1:-help}"
shift || true

case "${MODE}" in
  # ===== PRIMARY: STATIC TABLETOP MIXED CLOTH + PARCEL WITH VISUAL JEV-2B =====
  stack)
    exec "${KIT_DIR}/launch_real_stack.sh" "$@"
    ;;
  tabletop-mixed-adapt)
    START_MODE="${1:-cold_online}"
    echo "[TABLETOP JEV+RL] Manual Stacked-Cloth & Parcel Online RL (start_mode=${START_MODE}, Visual Jev auto-routing)..."
    exec "${RL_PY}" -u "${KIT_DIR}/static_tabletop_rl.py" \
      --calib "${CALIB}" --jev-socket "${JEV_SOCK}" --rl-socket "${RL_SOCK}" \
      --left-ip "${LEFT_IP}" --right-ip "${RIGHT_IP}" \
      --live --adapt --start-mode "${START_MODE}"
    ;;
  tabletop-mixed-demo)
    echo "[TABLETOP JEV+LCB] Locked Conservative deploy_lcb Mixed Cloth & Parcel Tabletop Demo..."
    exec "${RL_PY}" -u "${KIT_DIR}/static_tabletop_rl.py" \
      --calib "${CALIB}" --jev-socket "${JEV_SOCK}" --rl-socket "${RL_SOCK}" \
      --left-ip "${LEFT_IP}" --right-ip "${RIGHT_IP}" \
      --live --deploy-lcb
    ;;
  tabletop-shadow)
    MEDIA="${1:?Usage: ./run_real_demo.sh tabletop-shadow <tabletop_image.jpg|video.mp4> [cloth_long|soft_down|hard_down]}"
    ROUTE="${2:-cloth_long}"
    exec env CUDA_VISIBLE_DEVICES="${RL_GPU}" "${RL_PY}" -u "${KIT_DIR}/static_tabletop_rl.py" \
      --calib "${CALIB}" --shadow-media "${MEDIA}" --deploy-lcb --force-route "${ROUTE}" --one-shot
    ;;
  tabletop-adapt)
    GARMENT="${1:-long}"
    START_MODE="${2:-cold_online}"
    exec env CUDA_VISIBLE_DEVICES="${RL_GPU}" "${RL_PY}" -u "${KIT_DIR}/static_tabletop_rl.py" \
      --calib "${CALIB}" --left-ip "${LEFT_IP}" --right-ip "${RIGHT_IP}" \
      --live --adapt --start-mode "${START_MODE}" --garment "${GARMENT}"
    ;;
  tabletop-demo)
    GARMENT="${1:-long}"
    exec env CUDA_VISIBLE_DEVICES="${RL_GPU}" "${RL_PY}" -u "${KIT_DIR}/static_tabletop_rl.py" \
      --calib "${CALIB}" --left-ip "${LEFT_IP}" --right-ip "${RIGHT_IP}" \
      --live --deploy-lcb --garment "${GARMENT}"
    ;;
  stack-cloth)
    CLOTH_HEAD="${CLOTH_HEAD:-${PROJ_ROOT}/runs/unified_bayes_exp/bayes_heads/ub_inv_core10_ls30.pt}"
    if [[ "${USE_LIVE_HEADS:-0}" == "1" && -f "${KIT_DIR}/live_heads/cloth_real_online.pt" ]]; then
      CLOTH_HEAD="${KIT_DIR}/live_heads/cloth_real_online.pt"
    fi
    exec env CUDA_VISIBLE_DEVICES="${RL_GPU}" "${RL_PY}" -u "${KIT_DIR}/real_online_rl_server.py" \
      --socket "${RL_SOCK}" --cloth-head "${CLOTH_HEAD}" --save-dir "${KIT_DIR}/live_heads"
    ;;
  plot)
    exec "${RL_PY}" "${KIT_DIR}/plot_real_rl_curve.py" "$@"
    ;;
  rollback)
    TASK="${1:-cloth}"
    "${RL_PY}" -c "
from multiprocessing.connection import Client
c = Client('${RL_SOCK}', family='AF_UNIX', authkey=b'real-online-rl-v1')
c.send({'cmd': 'rollback_last_update', 'task': '${TASK}'})
print(c.recv())
c.close()
"
    ;;

  # ===== OPTIONAL: MOVING CONVEYOR BELT MODE =====
  shadow)
    VID="${1:?Usage: ./run_real_demo.sh shadow <recorded_video.mp4>}"
    exec "${RL_PY}" -u "${KIT_DIR}/real_mixed_controller.py" \
      --calib "${CALIB}" --jev-socket "${JEV_SOCK}" --rl-socket "${RL_SOCK}" \
      --shadow-video "${VID}"
    ;;
  adapt-mixed)
    exec "${RL_PY}" -u "${KIT_DIR}/real_mixed_controller.py" \
      --calib "${CALIB}" --jev-socket "${JEV_SOCK}" --rl-socket "${RL_SOCK}" \
      --left-ip "${LEFT_IP}" --right-ip "${RIGHT_IP}" \
      --live --adapt
    ;;
  deploy)
    exec "${RL_PY}" -u "${KIT_DIR}/real_mixed_controller.py" \
      --calib "${CALIB}" --jev-socket "${JEV_SOCK}" --rl-socket "${RL_SOCK}" \
      --left-ip "${LEFT_IP}" --right-ip "${RIGHT_IP}" \
      --live --deploy-lcb
    ;;
  *)
    cat <<USAGE
Usage: ./run_real_demo.sh <mode> [args]

--- Primary: Static Tabletop (No Conveyor) + Visual Jev-2B Mixed Cloth & Parcel Online RL ---
  stack                                      Launch Visual Jev-2B Router + Unified Online RL Server (< 6 GB VRAM)
  tabletop-mixed-adapt [cold_online|real_adapt]  Interactive Jev-routed Cloth & Parcel live Online RL demo!
  tabletop-mixed-demo                        Locked deploy_lcb Jev-routed Cloth & Parcel demo (use USE_LIVE_HEADS=1 stack)
  tabletop-shadow <img|mp4> [cloth_long|soft_down|hard_down]  Safe zero-motion tabletop dry-run + debug_snaps/
  plot                                       Show Early->Late Cloth Unfolding % & Parcel Sort % + render PNG
  rollback [cloth|parcel]                    Undo last online RL update on running server

--- Lightweight Cloth-Only Tabletop (Zero Visual Jev, < 0.6 GB VRAM) ---
  tabletop-adapt [long|short] [cold_online|real_adapt]
  tabletop-demo  [long|short]

--- Optional: Moving Conveyor Belt Mode ---
  shadow <video.mp4> | adapt-mixed | deploy
USAGE
    ;;
esac
