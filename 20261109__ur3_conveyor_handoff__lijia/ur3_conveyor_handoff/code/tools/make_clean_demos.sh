#!/bin/bash
# （交接包版：路径改成用 $E15_PKG/env.sh 和 $E15_PY，别的和我们服务器上的一样；注释里的 61–65 号机、65 号机、登记表是我们集群的规矩，不用管）
# 11-08: demo videos clean_<shirt>_s<seed> (e15c/demos, shown in the gallery) for every run in a clean list written by pick_clean.py;
# demos already made are skipped, so it can be rerun after each new batch.  CPU only (ffmpeg).
# usage (node 65): bash make_clean_demos.sh <clean .tsv>   (run paths in the list may be relative to $RUNS/fast_manipulation)
source "${E15_PKG:?先 export E15_PKG=<交接包根目录>}/env.sh" >/dev/null
export E15_DEMOS=$RUNS/fast_manipulation/e15c/demos
L=$(realpath "$1")
cd $RUNS/fast_manipulation || exit 1
made=0; failed=0
while IFS=$'\t' read -r run shirt seed body done_s rel; do
  [ "$run" = run ] && continue
  n=clean_${shirt}_s$seed
  [ -f "$E15_DEMOS/$n/demo.mp4" ] && continue
  if bash $CODE_ROOT/scripts/e15_make_demo.sh "$(realpath "$run")" "$n" < /dev/null > /dev/null 2>&1; then
    made=$((made + 1)); echo "made $n"
  else
    failed=$((failed + 1)); echo "FAILED $n ($run)"
  fi
done < "$L"
echo "__DEMOS_DONE__ made $made failed $failed"
