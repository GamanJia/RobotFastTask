#!/usr/bin/env bash
# Collect a diverse batch of express-box flipping expert demonstrations (multiple box types & orientations),
# then automatically audit, filter, and compose visual demo strips.
# Usage:
#   GPU=1 bash ur3_conveyor_box_flip/scripts/run_batch.sh <out_dir> [start_seed] [count] [box_mode] [qr_init]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../env.sh"

GPU="${GPU:-1}"
OUT_DIR="${1:?Usage: run_batch.sh <out_dir> [start_seed] [count] [box_mode] [qr_init]}"
START_SEED="${2:-100}"
COUNT="${3:-12}"
BOX_MODE="${4:-cycle_seen}"
QR_INIT="${5:-need_flip}"

mkdir -p "$OUT_DIR"

SEEN_BOXES=(
    kraft_std_m
    kraft_cube_s
    white_mailer_flat
    yellow_parcel_m
    kraft_long_slim
    dark_kraft_tall
    blue_ecom_m
    charcoal_premium
    kraft_mini_s
    cream_boutique_m
)

for ((i = 0; i < COUNT; i++)); do
    seed=$((START_SEED + i))
    if [ "$BOX_MODE" = "cycle_seen" ]; then
        box_id="${SEEN_BOXES[$((i % ${#SEEN_BOXES[@]}))]}"
    else
        box_id="$BOX_MODE"
    fi
    ep_dir="$OUT_DIR/ep_${seed}_${box_id}"
    if [ -f "$ep_dir/report.json" ]; then
        echo "[skip] $ep_dir already complete"
        continue
    fi
    echo "=== [$((i+1))/$COUNT] seed=$seed box=$box_id qr_init=$QR_INIT ==="
    GPU="$GPU" bash "$SCRIPT_DIR/run_episode.sh" \
        --out "$ep_dir" \
        --box-id "$box_id" \
        --qr-init "$QR_INIT" \
        --seed "$seed" \
        --headless \
        > "$ep_dir.log" 2>&1 || echo "[warn] episode $ep_dir exited nonzero (see $ep_dir.log)"
    if [ -f "$ep_dir/report.json" ]; then
        "$BOX_ISAAC_PY" "$BOX_PROJ/src/make_demo_video.py" "$ep_dir" >/dev/null 2>&1 || true
        grep -E "^BOX_FLIP_RESULT" "$ep_dir.log" | tail -n 1 || true
    fi
done

"$BOX_ISAAC_PY" "$BOX_PROJ/src/label_and_filter.py" "$OUT_DIR" --out-dir "$OUT_DIR/_audit"
echo "__BATCH_DONE__"
