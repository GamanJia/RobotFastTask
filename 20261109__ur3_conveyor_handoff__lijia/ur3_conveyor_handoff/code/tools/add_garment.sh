#!/bin/bash
# 加一件新衣服（LeHome 的衣服 → 这个仿真能用的面状可变形体），照我们 11-03 转 6 件衣服的做法（e15b/diag/garments_1103_prep.sh + b26_chain.sh）：
#   1. e15b_make_garment.py：网格 × LeHome 配置里的缩放、合并重合点，写 garment.usdc、keypoints.json（6 个角 + 领口 / 腰口一圈 + 下摆两角）、
#      rest_world.npz（静止形状平放、领口 / 腰头朝 +y）
#   2. e15b_texture.py（可选）：换成 LeHome 的布料贴图（Color_Texture/<布料>_1K-JPG）
#   3. rest_belt.npz = rest_world 往 +y 挪 0.37 m（放到带子中间）
#   4. 平铺模板 flat.npz（要 GPU，约 1 分钟）：静止形状放到不动的带子上落 3 s，拿终态当"平铺"——展平率 = 终态俯视面积 ÷ 它
# 用法：source $E15_PKG/env.sh; GPU=0 bash add_garment.sh <短名目录名> <LeHome 衣服目录> [布料，如 Fabric072] [top|pant|auto] [中文名]
#   例：GPU=0 bash add_garment.sh top_short_004 $T3_DATA/lehome/asset_challenge/objects/Challenge_Garment/Release/Top_Short/Top_Short_Seen_2 Fabric079
#   输出：$T3_DATA/e15b/<短名目录名>/；之后 make_jobs.py --new <短名>:$T3_DATA/e15b/<短名目录名>:<top|pant>
# 注意：带宽 0.38 m，衣长（领口 / 腰头到下摆 / 裤脚）超过约 0.36 m 的放不下（第 1 步打印的 rest extent 第二个数）。
set -eo pipefail
source "${E15_PKG:?先 export E15_PKG=<交接包根目录>}/env.sh"
NAME=${1:?短名目录名}; SRC=${2:?LeHome 衣服目录}; FAB=${3:-}; KIND=${4:-auto}; LABEL=${5:-}
GPU=${GPU:?要给 GPU（CUDA 卡号），第 4 步做平铺模板用}
G=$T3_DATA/e15b/$NAME
C=$T3_DATA/lehome/asset_challenge/objects/Challenge_Garment/Release/Color_Texture
[ -e "$G/garment.usdc" ] && { echo "$G 已经有了，换个名字"; exit 1; }
echo "== 1. 转网格 $SRC -> $G"
"$E15_PY" $T3/fm/e15/e15b_make_garment.py "$SRC" "$G" --kind "$KIND" ${LABEL:+--label "$LABEL"} < /dev/null 2>&1 | tail -n 6
if [ -n "$FAB" ]; then
  echo "== 2. 布料贴图 $FAB"
  "$E15_PY" $T3/fm/e15/e15b_texture.py "$G" "$C/${FAB}_1K-JPG" --scale 4 --tint 1,1,1 < /dev/null 2>&1 | tail -n 1
fi
echo "== 3. rest_belt.npz"
"$E15_PY" - "$G" <<'PYEOF'
import json, sys, numpy as np
g = sys.argv[1]
w = np.load(g + "/rest_world.npz")["positions"]
np.savez_compressed(g + "/rest_belt.npz", positions=(w + np.array([0, 0.37, 0], np.float32)).astype(np.float32))
kp = json.load(open(g + "/keypoints.json"))
if float(np.ptp(w, axis=0)[1]) > 0.36:
    raise SystemExit("衣长超过0.36m，停止：请选其他衣服，不自动缩放")
print(f"  {kp.get('label')}  kind {kp.get('kind')}  {len(w)} 个点  rest extent (m) {np.ptp(w, 0).round(3).tolist()}")
PYEOF
echo "== 4. 平铺模板（GPU $GPU）"
F=$RUNS/fast_manipulation/e15b/flat_new/flat_$NAME
mkdir -p "$F"
GPU=$GPU bash $CODE_ROOT/scripts/e15_run.sh e15_env.py --out "$F" --mode transport --layout $T3_DATA/e15/e15_layout_camA2.json \
  --home $T3_DATA/e15/e15_home.json --headless --garment-dir "$G" --start-npz "$G/rest_belt.npz" --speed 0 --settle 3.0 --seconds 0.5 \
  --bend-k 20 > "$F/run.log" 2>&1 || true
[ -f "$F/final_cloth.npz" ] || { echo "平铺模板没出来，看 $F/run.log"; exit 1; }
cp "$F/final_cloth.npz" "$G/flat.npz"
"$E15_PY" - "$G" <<'PYEOF'
import sys, numpy as np
g = sys.argv[1]
p = np.load(g + "/flat.npz")["positions"]
cells = len({(int(x // 0.01), int(y // 0.01)) for x, y in p[:, :2]})
print(f"  flat.npz：{np.ptp(p[:, 0]):.2f} × {np.ptp(p[:, 1]):.2f} m，{cells} 个 1 cm 格，最高离带面 {p[:, 2].max() - 1.02:.3f} m，"
      f"{(np.abs(p[:, 1] - 0.37) < 0.19).mean():.1%} 在带宽里")
PYEOF
echo "好了：$G（看一眼 $F/main_final.png，衣服应该平平地躺在带上）"
