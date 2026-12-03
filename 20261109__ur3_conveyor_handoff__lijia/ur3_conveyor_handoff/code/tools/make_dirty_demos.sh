#!/bin/bash
# （交接包版：路径改成用 $E15_PKG/env.sh 和 $E15_PY，别的和我们服务器上的一样；注释里的 61–65 号机、65 号机、登记表是我们集群的规矩，不用管）
# 11-09（交接用）：给清洗时要扔掉的典型回合做录像 dirty_<标签>_<衣服>_s<种子>（e15c/demos，浏览页里和 clean_* 放在一起看），
# 说明文字开头加上 label_runs.py 打的标签和原因。做过的跳过。CPU 就行（ffmpeg）。
# 用法（65 号机）：bash make_dirty_demos.sh <labels .tsv> <回合目录（相对 $RUNS/fast_manipulation）> ...
source "${E15_PKG:?先 export E15_PKG=<交接包根目录>}/env.sh" >/dev/null
export E15_DEMOS=$RUNS/fast_manipulation/e15c/demos
L=$(realpath "$1"); shift
cd $RUNS/fast_manipulation || exit 1
for run in "$@"; do
  line=$(awk -F'\t' -v r="$run" '$1 == r' "$L")
  [ -n "$line" ] || { echo "not in labels: $run"; continue; }
  label=$(echo "$line" | cut -f4); shirt=$(echo "$line" | cut -f2); seed=$(echo "$line" | cut -f3); reason=$(echo "$line" | cut -f5)
  n=dirty_${label}_${shirt}_s$seed
  [ -f "$E15_DEMOS/$n/demo.mp4" ] && { echo "exists $n"; continue; }
  bash $CODE_ROOT/scripts/e15_make_demo.sh "$(realpath "$run")" "$n" < /dev/null > /dev/null 2>&1 || { echo "FAILED $n"; continue; }
  python3 - "$E15_DEMOS/$n/info.json" "$label" "$reason" <<'EOF'
import json, sys
f, label, reason = sys.argv[1:4]
i = json.load(open(f))
i["note"] = f"清洗标签 {label}（训练时不用）：{reason}。" + i["note"]
i["success"] = False
json.dump(i, open(f, "w"), ensure_ascii=False, indent=1)
EOF
  echo "made $n"
done
python3 $CODE_ROOT/scripts/video_gallery.py build 2>&1 | tail -n 1
echo __DIRTY_DONE__
