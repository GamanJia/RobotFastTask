#!/usr/bin/env bash
# （交接包版：路径改成用 $E15_PKG/env.sh 和 $E15_PY，别的和我们服务器上的一样；注释里的 61–65 号机、65 号机、登记表是我们集群的规矩，不用管）
# E15：把一次 e15_env.py 运行做成录像浏览页里的一条 demo：主视角 | 旁观（上排）+ 右腕 | 左腕（下排）拼成一个 mp4，写 info.json，重建索引。
# 用法（65 号机）：bash ~/workspace/chenguangyu/code/scripts/e15_make_demo.sh <运行目录> <demo 名字>
#   结果在 $RUNS/fast_manipulation/e15/demos/<demo 名字>/{demo.mp4, info.json}
#   demo 名字照 fling<编号>_<回合>。ffmpeg 加了 -nostdin：放在 while read 循环里也不会吃掉循环的名单
set -euo pipefail
PS1="${PS1:-}"
source "${E15_PKG:?先 export E15_PKG=<交接包根目录>}/env.sh" >/dev/null
S="$1"; D="${E15_DEMOS:-$RUNS/fast_manipulation/e15/demos}/$2"     # E15_DEMOS：B 的放 $RUNS/fast_manipulation/e15b/demos
mkdir -p "$D"
ffmpeg -nostdin -v error -y -i "$S/main.mp4" -i "$S/overview.mp4" -i "$S/wrist_right.mp4" -i "$S/wrist_left.mp4" -filter_complex \
  "[1:v]scale=854:480[ov];[0:v][ov]hstack=inputs=2[top];[2:v]scale=320:240[wr];[3:v]scale=320:240[wl];[wr][wl]hstack=inputs=2[wrs];[wrs]pad=1494:240:0:0:color=0x202020[bot];[top][bot]vstack=inputs=2[v]" \
  -map "[v]" -c:v libx264 -crf 23 -pix_fmt yuv420p -movflags +faststart "$D/demo.mp4"
dur="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$D/demo.mp4")"
python3 "$T3/fm/e15/e15_demo_info.py" "$S" "$D" "$dur"
python3 "$CODE_ROOT/scripts/video_gallery.py" build 2>&1 | tail -1
