"""E15-C pilot check (also the fast-B runs of e15b/b39): per run body flatness, done time and the put-down timeline
(fling / toss start -> drop start -> first release -> done), how far the real hands lagged their targets between the fling start and the
release (trace.json, 10 Hz), the lowest real hand height in that stretch (B's fling dips), the hang fold at the fling start
(hangF >= 0.4 = folded), IK failures by state; then a per-variant table (letter before _s<seed>; flat-start and pile-start runs
of the same letter are kept apart: X·flat, X·pile).
Run e15b_body.py on the batch first (writes body.json).  usage (node 65): python e15c_pilot.py <batch dir> ..."""
import collections, glob, json, os, sys

import numpy as np

src = open(os.path.expanduser("~/workspace/chenguangyu/runs/fast_manipulation/e15b/diag/e15b_gatecmp.py")).read()
exec(src.split("LAB = {")[0])          # G, garment(), hang_fold()
tab = collections.defaultdict(list)
quiet = "-q" in sys.argv
for B in [a for a in sys.argv[1:] if not a.startswith("-")]:
    for d in sorted(glob.glob(os.path.join(B, "*/"))):
        d = d.rstrip("/")
        name = os.path.basename(d)
        if name.startswith("_"):            # b39/_split, b39/_pile: symlink folders, not runs
            continue
        v = name.rsplit("_s", 1)[0]
        g, var = (v, "") if v in G else (v[:-1], v[-1])
        if g not in G:
            continue
        if not os.path.exists(d + "/report.json"):
            if os.path.exists(d + "/error.json"):
                print(f"{name:13s} ERROR {json.load(open(d + '/error.json'))['error'][:160]}")
            continue
        r = json.load(open(d + "/report.json"))
        ph = {e["phase"]: e for e in r["expert_log"] if "phase" in e}
        try:
            body = json.load(open(d + "/body.json"))["body_coverage"]
        except OSError:
            body = None
        tf = ph.get("fling", {}).get("t_s")
        td = (ph.get("cdrop") or ph.get("drop") or {}).get("t_s")
        dn = ph.get("done", {}).get("t_s")
        det = sorted(e["t_s"] for e in r.get("attach_log", []) if e.get("event") == "detach" and tf is not None and e["t_s"] >= tf)
        trel = det[0] if det else None
        lag = dip = None
        if tf is not None and trel is not None and os.path.exists(d + "/trace.json"):
            bt = r["belt_top_world_z_m"]
            tr = [x for x in json.load(open(d + "/trace.json")) if tf <= x["t"] <= trel]
            if tr:
                lag = max(float(np.linalg.norm(np.array(x[s][1]) - np.array(x[s][2]))) for x in tr for s in "LR")
                dip = min(float(x[s][2][2] - bt) for x in tr for s in "LR")
        hf = hang_fold(d, r, ph) if ("fling" in ph and "spread" in ph) else None
        row = dict(g=g, var=var, body=body, done=dn, put=None if (tf is None or trel is None) else trel - tf,
                   post=None if (dn is None or trel is None) else dn - trel, fold=None if hf is None else hf >= 0.4,
                   lag=lag, dip=dip, final=r.get("final_phase"))
        tab[var + ("·flat" if r.get("crumple", {}).get("flat") else "·pile")].append(row)
        if not quiet:
            f = lambda x, k="%.2f": "-" if x is None else k % x
            print(f"{name:13s} body {f(body, '%.3f')}  done {f(dn)}  fling {f(tf)} drop {f(td)} release {f(trel)}  "
                  f"put-down {f(row['put'])} s  after-release {f(row['post'])} s  max lag {f(lag, '%.3f')} m  lowest hand {f(dip, '%.3f')} m  "
                  f"hangF {f(hf)}  final {r.get('final_phase')}  ik {r.get('ik_failures_by_state')}")
print(f"\n{'var':7s} {'runs':>4s} {'done':>4s} {'>=0.9':>5s} {'body':>6s} {'body(not folded)':>16s} {'folded':>6s} {'done s':>6s} "
      f"{'fling->release':>14s} {'release->done':>13s} {'max lag':>7s}")
for var in sorted(tab):
    L = tab[var]
    D = [x for x in L if x["done"] is not None and x["body"] is not None]
    nf = [x["body"] for x in D if x["fold"] is False]
    m = lambda xs: "-" if not xs else "%.2f" % np.mean(xs)
    print(f"{var or '-':7s} {len(L):4d} {len(D):4d} {sum(x['body'] >= 0.9 for x in D):5d} {m([x['body'] for x in D]):>6s} "
          f"{m(nf):>10s} ({len(nf):2d}) {sum(bool(x['fold']) for x in D):6d} {m([x['done'] for x in D]):>6s} "
          f"{m([x['put'] for x in D if x['put'] is not None]):>14s} {m([x['post'] for x in D if x['post'] is not None]):>13s} "
          f"{m([x['lag'] for x in D if x['lag'] is not None]):>7s}")
