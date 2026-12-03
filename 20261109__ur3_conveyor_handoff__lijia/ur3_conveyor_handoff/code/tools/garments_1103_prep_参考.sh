#!/bin/bash
# E15-B 11-03 evening (user: 0.9 is fine now; make more examples like LeHome's garments — long sleeve, long pants, ...): convert six more LeHome
# garments so each of LeHome's four types has two: long pants PL_Pants095 / PL_053, short pants PS_050 / PS_M1_089, long sleeve TNLC_010,
# short sleeve Tshirt3 (all fit the 0.38 m belt: length 0.30–0.35 m). Fabric = LeHome's own where it is cloth-like, else a LeHome Fabric
# texture picked by eye (diag/_sheets/fabrics.jpg). rest_belt = rest_world + 0.37 m in y (same as long0). CPU only; flats need the GPU.
source ~/workspace/chenguangyu/env.sh >/dev/null 2>&1
PY=$PROJ/envs/cgy_isaac61/bin/python
R=$T3_DATA/lehome/asset_challenge/objects/Challenge_Garment/Release
C=$R/Color_Texture
set -eo pipefail
while read -r name src fabric; do
  G=$T3_DATA/e15b/$name
  echo "######## $name <- $src ($fabric)"
  $PY $T3/fm/e15/e15b_make_garment.py $R/$src $G < /dev/null 2>&1 | tail -6
  $PY $T3/fm/e15/e15b_texture.py $G $C/${fabric}_1K-JPG --scale 4 --tint 1,1,1 < /dev/null 2>&1 | tail -1
  $PY - <<PYEOF
import json, numpy as np
g = "$G"
w = np.load(g + "/rest_world.npz")["positions"]
np.savez_compressed(g + "/rest_belt.npz", positions=(w + np.array([0, 0.37, 0], np.float32)).astype(np.float32))
kp = json.load(open(g + "/keypoints.json"))
fc = w[:, :2] - w[:, :2].mean(0)
n = kp["names"]
print(f"  {kp['label']}  kind {kp['kind']}  vertices {len(w)}  rest extent {np.ptp(w, 0).round(3).tolist()}")
for k, i in n.items():
    print(f"    {k:15s} x {fc[i, 0]:+.3f} y {fc[i, 1]:+.3f}")
yc = fc[:, 1]
for nm, band in (("top 5 cm", yc > yc.max() - 0.05), ("bottom 5 cm", yc < yc.min() + 0.05)):
    print(f"  half-width of the {nm} band: {np.percentile(np.abs(fc[band, 0]), 99):.3f}")
PYEOF
done <<'LIST'
pant_long_095 Pant_Long/Pant_Long_Seen_6 Fabric022
pant_long_053 Pant_Long/Pant_Long_Seen_4 Fabric027
pant_short_050 Pant_Short/Pant_Short_Seen_3 Fabric034
pant_short_089 Pant_Short/Pant_Short_Seen_6 Fabric053
top_long_010 Top_Long/Top_Long_Seen_6 Fabric076
top_short_tshirt3 Top_Short/Top_Short_Seen_8 Fabric072
LIST
# labels for the two garments converted before 11-03 (the captions read keypoints.json "label" / "kind")
$PY - <<PYEOF
import json
for g, label in (("tshirt231tx", "短袖 T 恤（LeHome Top231）"), ("long0", "长袖（LeHome TCLC_002）")):
    f = "$T3_DATA/e15b/" + g + "/keypoints.json"
    kp = json.load(open(f))
    kp.setdefault("kind", "top")
    kp.setdefault("label", label)
    open(f, "w").write(json.dumps(kp, indent=1, ensure_ascii=False) + "\n")
    print(g, "->", kp["label"])
PYEOF
