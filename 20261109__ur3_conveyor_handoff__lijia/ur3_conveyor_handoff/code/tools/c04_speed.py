"""E15-C c03/c04: speed and flatness of the T-shirt pile runs with action C (toss back + sweep out).  Per run: final phase, body flatness
(body.json; run e15b/diag/e15b_body.py first), when each step ended (left hand closed, right hand closed (last attach), spread start, toss
start, first release, done), how many tries the right hand needed (grasp2 phases) and whether the left hand had to hand over (grasp3),
then the done-time spread, flatness bars and where slow runs lost their time.  usage (node 65): python c04_speed.py <batch dir> ..."""
import glob, json, os, sys

import numpy as np

rows = []
for B in sys.argv[1:]:
    for d in sorted(glob.glob(os.path.join(B, "*_s*"))):
        if not os.path.exists(d + "/report.json"):
            continue
        r = json.load(open(d + "/report.json"))
        log = r["expert_log"]
        ph = {}
        for e in log:
            if "phase" in e:
                ph.setdefault(e["phase"], e["t_s"])
        n2 = sum(1 for e in log if e.get("phase") == "grasp2")
        n3 = sum(1 for e in log if e.get("phase") == "grasp3")
        att = r.get("attach_log", [])
        tL = [e["t_s"] for e in att if e.get("event") == "attach" and e.get("arm") == "Left"]
        tR = [e["t_s"] for e in att if e.get("event") == "attach" and e.get("arm") == "Right"]
        tf = ph.get("fling")
        rel = sorted(e["t_s"] for e in att if e.get("event") == "detach" and tf is not None and e["t_s"] >= tf)
        try:
            body = json.load(open(d + "/body.json"))["body_coverage"]
        except OSError:
            body = None
        rows.append(dict(name="/".join(d.split("/")[-2:]), g=os.path.basename(d).rsplit("_s", 1)[0][:-1], final=r.get("final_phase"),
                         body=body, done=ph.get("done") if r.get("final_phase") == "done" else None, tL=tL[-1] if tL else None,
                         tR=tR[-1] if tR else None, ts=ph.get("spread"), tf=tf, trel=rel[0] if rel else None, n2=n2, n3=n3,
                         nL=len(tL), nR=len(tR)))
f = lambda x, k="%.2f": "-" if x is None else k % x
print(f"{'run':20s} {'final':20s} {'body':>5s} {'done':>5s} | {'L close':>7s} {'R close':>7s} {'spread':>6s} {'toss':>5s} {'release':>7s} | tries R/L-hand")
for x in rows:
    print(f"{x['name']:20s} {x['final']:20s} {f(x['body'], '%.3f'):>5s} {f(x['done']):>5s} | {f(x['tL']):>7s} {f(x['tR']):>7s} {f(x['ts']):>6s} "
          f"{f(x['tf']):>5s} {f(x['trel']):>7s} | {x['n2']}{' +handover' if x['n3'] else ''}")

D = [x for x in rows if x["done"] is not None and x["body"] is not None]
dn = np.array([x["done"] for x in D])
bd = np.array([x["body"] for x in D])
print(f"\nall {len(rows)} runs, done {len(D)}; done time median {np.median(dn):.2f} s, p75 {np.percentile(dn, 75):.2f}, p90 {np.percentile(dn, 90):.2f}, max {dn.max():.2f}")
for tcap in (5.0, 5.5, 6.2):
    for bcap in (0.9, 0.8, 0.7):
        k = int(((dn <= tcap) & (bd >= bcap)).sum())
        print(f"   done <= {tcap:.1f} s and flatness >= {bcap:.1f}: {k:2d} / {len(rows)} runs ({100 * k / len(rows):.0f}%)")
print(f"   flatness >= 0.9: {(bd >= 0.9).sum()}, >= 0.8: {(bd >= 0.8).sum()}, >= 0.7: {(bd >= 0.7).sum()}  (of {len(D)} done)")
print(f"   not done: {len(rows) - len(D)}  ({', '.join(x['final'] for x in rows if x['done'] is None)})")

fast = [x for x in D if x["done"] <= 5.5]
slow = [x for x in D if x["done"] > 5.5]
for lab, L in (("fast (<= 5.5 s)", fast), ("slow (> 5.5 s)", slow)):
    if not L:
        continue
    m = lambda k: np.mean([x[k] for x in L if x[k] is not None])
    print(f"{lab:16s} n {len(L):2d}  right hand closed {m('tR'):.2f} s, spread {m('ts'):.2f}, toss {m('tf'):.2f}, release {m('trel'):.2f}, "
          f"done {m('done'):.2f}; right-hand tries {np.mean([x['n2'] for x in L]):.1f}, handovers {sum(x['n3'] > 0 for x in L)}")
print("\nfrom the right hand's close: spread starts +%.2f s, toss +%.2f s, release +%.2f s, done +%.2f s (mean of done runs)" % (
    np.mean([x["ts"] - x["tR"] for x in D]), np.mean([x["tf"] - x["tR"] for x in D]), np.mean([x["trel"] - x["tR"] for x in D]),
    np.mean([x["done"] - x["tR"] for x in D])))
