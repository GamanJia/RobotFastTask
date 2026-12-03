"""E15-B: body flatness (衣身展平率; user 11-03: sleeves don't matter, keep the speed, the garment body must lie flat) =
1 cm top-view cells covered by the body vertices in the final state / the same for the flat template. Body = |x| <= body_hw in the centred
flat template; body_hw = keypoints.json "body_hw" if given (pants: 1.0, the whole garment), else the mean |x| of the hem loop's two corners
(hem_corner_l / _r, tops converted from 11-03 evening), else the half-width of the flat template's bottom 5 cm (hem band; short tee 0.091).
Writes <run>/body.json (read by e15_demo_info.py for the captions) and prints one line per run + a per-variant table (name before _s<seed>).
usage (node 65): python e15b_body.py <batch dir or run dir> ..."""
import glob, json, os, sys
from collections import defaultdict
import numpy as np


def cells(p):
    return len(np.unique(np.floor(p[:, :2] / 0.01).astype(np.int64), axis=0))


garments = {}


def garment(g):
    if g not in garments:
        flat = np.load(g + "/flat.npz")["positions"]
        fc = flat[:, :2] - flat[:, :2].mean(0)
        kp = json.load(open(g + "/keypoints.json"))
        n = kp["names"]
        if kp.get("body_hw"):                     # pants: 1.0 = the whole garment
            hw = kp["body_hw"]
        elif "hem_corner_l" in n and "hem_corner_r" in n:   # tops converted from 11-03 evening: the hem loop's two corners
            hw = float(np.mean([abs(fc[n["hem_corner_l"], 0]), abs(fc[n["hem_corner_r"], 0])]))
        else:                                     # tshirt231tx / long0: half-width of the flat template's bottom 5 cm
            hw = float(np.percentile(np.abs(fc[fc[:, 1] < fc[:, 1].min() + 0.05, 0]), 99))
        garments[g] = (flat, np.abs(fc[:, 0]) <= hw, hw)
    return garments[g]


for B in sys.argv[1:]:
    runs = [os.path.dirname(p) for p in sorted(glob.glob(os.path.join(B, "*/report.json")))] or [B]
    var = defaultdict(list)
    for run in runs:
        r = json.load(open(run + "/report.json"))
        flat, body, hw = garment(r["garment"])
        fin = np.load(run + "/final_cloth.npz")["positions"]
        bc = cells(fin[body]) / cells(flat[body])
        done = next((e["t_s"] for e in r["expert_log"] if e.get("phase") == "done"), None)
        json.dump({"body_hw_m": round(float(hw), 4), "body_coverage": round(float(bc), 4), "whole_coverage": r["final_coverage"],
                   "done_s": done}, open(run + "/body.json", "w"), indent=1)
        name = os.path.basename(run)
        var[name.rsplit("_s", 1)[0]].append((bc, r["final_coverage"], done))
        print(f"{os.path.basename(os.path.dirname(run))}/{name:9s} body {bc:.3f} (hw {hw:.3f})  whole {r['final_coverage']:.3f}  done {done}")
    for k, v in sorted(var.items()):
        d = [x for x in v if x[2] is not None]
        if len(v) > 1:
            print(f"   == {os.path.basename(B)} {k:6s} done {len(d)}/{len(v)}  body (done) "
                  f"{np.mean([x[0] for x in d]) if d else float('nan'):.3f} [{min([x[0] for x in d], default=0):.2f}-{max([x[0] for x in d], default=0):.2f}]"
                  f"  whole (done) {np.mean([x[1] for x in d]) if d else float('nan'):.3f}  t {[x[2] for x in d]}")
