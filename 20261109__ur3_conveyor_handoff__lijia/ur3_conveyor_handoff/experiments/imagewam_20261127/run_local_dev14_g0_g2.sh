#!/usr/bin/env bash
# Runs expert6 on Local GPU 0 and hard8 on Local GPU 2 in parallel (STRICTLY forbids GPUs 1 & 3!).
set -euo pipefail
TAG="$1"
RUN_DIR="$2"
CKPT="$3"
shift 3
EXTRA_ARGS=("$@")

REPO="/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff"
PY="$REPO/.venvs/isaac61/bin/python"
JEV_V2="$REPO/experiments/visual_jev_20261130/jev_2b_3task_v2_frame0_wave2_bub_lora/best_lora"
OUT_BASE="$REPO/experiments/imagewam_20261127/local_eval_20261202/${TAG}"
mkdir -p "$OUT_BASE"

for g in 0 2; do
  MEM=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d " ")
  APPS=$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d " " | { grep -E "^[0-9]+$" || true; } | wc -l)
  if [ "$MEM" -ge 500 ] || [ "$APPS" -gt 0 ]; then
    echo "ABORT: Local GPU $g occupied (mem=${MEM}MiB apps=${APPS})!" >&2
    exit 1
  fi
done

"$PY" -u "$REPO/experiments/imagewam_20261127/eval_jev_adaptive_cloth.py" \
  --run-dir "$RUN_DIR" \
  --checkpoint "$CKPT" \
  --jev-lora-dir "$JEV_V2" \
  --panel expert6 \
  --gpu-id 0 \
  --short-exec 2 --short-seam 5 --short-num-steps 6 \
  --long-exec 5 --long-seam 8 --long-num-steps 4 \
  --early-stop-threshold 0.85 --early-stop-min-t 4.5 \
  --out "$OUT_BASE/expert6" --label "${TAG}_expert6" \
  "${EXTRA_ARGS[@]}" > "$OUT_BASE/expert6.log" 2>&1 &
PID_A=$!

"$PY" -u "$REPO/experiments/imagewam_20261127/eval_jev_adaptive_cloth.py" \
  --run-dir "$RUN_DIR" \
  --checkpoint "$CKPT" \
  --jev-lora-dir "$JEV_V2" \
  --panel hard8 \
  --gpu-id 2 \
  --short-exec 2 --short-seam 5 --short-num-steps 6 \
  --long-exec 5 --long-seam 8 --long-num-steps 4 \
  --early-stop-threshold 0.85 --early-stop-min-t 4.5 \
  --out "$OUT_BASE/hard8" --label "${TAG}_hard8" \
  "${EXTRA_ARGS[@]}" > "$OUT_BASE/hard8.log" 2>&1 &
PID_B=$!

wait $PID_A; RC_A=$?
wait $PID_B; RC_B=$?
echo "DONE LOCAL $TAG expert6_rc=$RC_A hard8_rc=$RC_B"

python3 - "$OUT_BASE" << 'EOF'
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
print(f"\n==================== LOCAL {base.name} ====================")
comb_b = comb_w = short_b = long_b = 0.0
comb_p = comb_s = comb_r = 0
for panel in ("expert6", "hard8"):
    sf = base / panel / "summary.json"
    if not sf.is_file():
        print(f"  [{panel}] MISSING")
        continue
    d = json.loads(sf.read_text())
    g = d["groups"]
    m, sh, lo = g["mixed"], g["short"], g["long"]
    print(
        f"  [{panel:7s}] body={m['end_body_mean']*100:5.2f}% whole={m['end_whole_mean']*100:5.2f}% "
        f"pass={m['passes']}/{m['count']} R_att={m['right_attached']}/{m['count']} stops={m['safety_stops']} "
        f"| short={sh['end_body_mean']*100:5.2f}% ({sh['passes']}/{sh['count']}) "
        f"long={lo['end_body_mean']*100:5.2f}% ({lo['passes']}/{lo['count']})"
    )
    comb_b += m["end_body_mean"] * m["count"]
    comb_w += m["end_whole_mean"] * m["count"]
    comb_p += m["passes"]
    comb_s += m["safety_stops"]
    comb_r += m["right_attached"]
    short_b += sh["end_body_mean"] * sh["count"]
    long_b += lo["end_body_mean"] * lo["count"]
print(
    f"  >>> LOCAL DEV-14 (14 eps): body={comb_b/14*100:.2f}% whole={comb_w/14*100:.2f}% "
    f"pass={comb_p}/14 R_att={comb_r}/14 stops={comb_s}/14 "
    f"| SHORT={short_b/7*100:.2f}% LONG={long_b/7*100:.2f}%"
)
EOF
exit $((RC_A | RC_B))
