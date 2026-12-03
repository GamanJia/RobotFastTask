"""E15-C: pick the clean demos (user 11-07: plain C, two short sleeves from a pile; clean = done <= 5.5 s and body flatness >= 0.8)
from batch dirs and write the list (tab-separated: run dir, shirt, seed, body flatness, done s, first release s).  Runs with the q_drag
switch on (c05 / c06) are left out: the demos must all be the same motion.  Run e15b/diag/e15b_body.py on new batches first.
usage (node 65): python pick_clean.py <out .tsv> <batch dir> ...   (prints the counts per shirt)"""
import glob, json, os, sys

out, rows, seen = sys.argv[1], [], 0
for B in sys.argv[2:]:
    for d in sorted(glob.glob(os.path.join(B, "*_s*"))):
        if not os.path.exists(d + "/report.json"):
            continue
        seen += 1
        P = json.load(open(d + "/expert_params.json"))
        if P.get("q_drag_vx") or P.get("q_drag_vy") or not P.get("q_back"):
            continue
        r = json.load(open(d + "/report.json"))
        if r.get("final_phase") != "done" or r.get("crumple", {}).get("flat"):
            continue
        ph = {e["phase"]: e["t_s"] for e in r["expert_log"] if "phase" in e}
        try:
            body = json.load(open(d + "/body.json"))["body_coverage"]
        except OSError:
            print("no body.json:", d)
            continue
        if ph["done"] <= 5.5 and body >= 0.8:
            det = sorted(e["t_s"] for e in r.get("attach_log", []) if e.get("event") == "detach" and e["t_s"] >= ph.get("fling", 0))
            g, s = os.path.basename(d).rsplit("_s", 1)
            rows.append((d, g[:-1], int(s), round(body, 3), round(ph["done"], 3), round(det[0], 3) if det else None))
with open(out, "w") as f:
    f.write("run\tshirt\tseed\tbody_flatness\tdone_s\trelease_s\n")
    for x in rows:
        f.write("\t".join(str(v) for v in x) + "\n")
by = {}
for x in rows:
    by[x[1]] = by.get(x[1], 0) + 1
print(f"checked {seen} runs -> {len(rows)} clean {by}  -> {out}")
