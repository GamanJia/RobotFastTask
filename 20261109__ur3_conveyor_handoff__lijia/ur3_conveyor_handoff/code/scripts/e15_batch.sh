#!/usr/bin/env bash
# （交接包版：路径改成用 $E15_PKG/env.sh 和 $E15_PY，别的和我们服务器上的一样；注释里的 61–65 号机、65 号机、登记表是我们集群的规矩，不用管）
# E15：按任务清单在一张卡上并行跑若干个 e15_env.py 回合。清单每行：<输出名> <e15_env.py 的参数...>（# 开头是注释）。
# 已经有 report.json 的跳过，所以中途停了可以接着跑。每个回合的日志在 <输出目录>/<输出名>/run.log。
# 用法（在要跑的那台机器上）：GPU=2 PAR=3 bash ~/workspace/chenguangyu/code/scripts/e15_batch.sh <清单> <输出目录>
#   PAR：同时跑几个（L40S 上 3 个各约 10 步/秒）。只在 61–65 号机上用。
set -uo pipefail
PS1="${PS1:-}"
source "${E15_PKG:?先 export E15_PKG=<交接包根目录>}/env.sh" >/dev/null
LIST="$1"; OUT="$2"; PAR="${PAR:-3}"; GPU="${GPU:?要给 GPU（CUDA 卡号）}"
mkdir -p "$OUT"
run_one() {
  local name="$1"; shift
  mkdir -p "$OUT/$name"
  GPU="$GPU" bash "$CODE_ROOT/scripts/e15_run.sh" e15_env.py --out "$OUT/$name" "$@" > "$OUT/$name/run.log" 2>&1
  echo "__EXIT__ $?" >> "$OUT/$name/run.log"
}
while read -r name args; do
  { [ -z "$name" ] || [ "${name:0:1}" = "#" ]; } && continue
  [ -f "$OUT/$name/report.json" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 5; done
  # shellcheck disable=SC2086
  run_one "$name" $args &
  sleep 20                 # 错开启动：Kit 启动的头二十秒很占 CPU
done < "$LIST"
wait
echo "__BATCH_DONE__ $(date +%F_%T)"
