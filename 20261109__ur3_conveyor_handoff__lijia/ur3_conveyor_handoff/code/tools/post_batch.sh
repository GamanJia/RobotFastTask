#!/bin/bash
# 一批（或几批）动作 C 跑完以后的整套处理，照我们 11-07～11-09 的做法：
#   1. 衣身展平率 body.json（e15b_body.py）
#   2. 清洗标签 labels_<版本>.tsv（label_runs.py：clean / stall / not_flat / slow / grasp_fail / sim_error，每条写原因）
#   3. clean 分成 Seen 训练/验证和 Unseen 专家参考；训练、验证按全局种子哈希互斥
#   4. 给名单里的回合做录像 clean_<衣服>_s<种子>（做过的跳过），重建检查网页（只含 B 和 C）
# 用法：source $E15_PKG/env.sh; bash post_batch.sh <版本，如 v2> <批次目录（相对 $RUNS/fast_manipulation）> ...
#   例：bash post_batch.sh v2 e15c/c03 e15c/c04 e15c/d01 e15c/d02 e15c/l01      # 旧的几批一起算，名单就是全部的
# 结果：$RUNS/fast_manipulation/e15c/labels_v2.tsv、train_clean_v2.tsv；网页 $RUNS/video_gallery/（serve 的用法见 README）
set -eo pipefail
source "${E15_PKG:?先 export E15_PKG=<交接包根目录>}/env.sh"
V=${1:?版本}; shift
[ $# -gt 0 ] || { echo "至少给一个批次目录"; exit 1; }
cd $RUNS/fast_manipulation
T=$CODE_ROOT/tools
for b in "$@"; do
  n=$(ls -d $b/*_s*/ 2>/dev/null | wc -l); m=$(ls $b/*_s*/body.json 2>/dev/null | wc -l)
  if [ "$m" -lt "$n" ]; then echo "== 展平率 $b（$m/$n 已有）"; "$E15_PY" $T/e15b_body.py $b > $b/_body.txt 2>&1; tail -n 2 $b/_body.txt; fi
done
echo "== 清洗标签"
"$E15_PY" $T/label_runs.py e15c/labels_$V.tsv "$@"
"$E15_PY" $T/split_c_clean_labels.py e15c/labels_$V.tsv --output-dir e15c --version "$V"
echo "训练名单 e15c/train_clean_$V.tsv：$(( $(wc -l < e15c/train_clean_$V.tsv) - 1 )) 条"
echo "== 录像"
bash $T/make_clean_demos.sh e15c/clean_all_$V.tsv | tail -n 1
GAL_ONLY=e15b,e15c "$E15_PY" $CODE_ROOT/scripts/video_gallery.py build 2>&1 | tail -n 1
