"""E15-B/C: why does the two-hand hang come out folded?  Per pile-start run (done or not, as long as it reached the fling / toss):
- state of the one-hand hang when the right hand closes (B's e15b_opentime.py rule: body centroid >= 7 cm from the corner line A-B and on
  the side that does not have to flip over the top edge, (R s).z < 0): good_at_attach / good_before (was open, bunched back) / never;
- gripper tilt at the fling / toss start (B spreads at 60 deg so it can reach the fling top, C at 35 deg);
- fold share at the fling / toss start (hangF >= 0.4 = folded, e15b_gatecmp.hang_fold); spread separation / flat distance; held keypoints.
Prints one line per run and fold rates by group x hang state.  usage (node 65): python fold_cause.py <label>=<glob> ...
e.g. "B60=$R/e15b/b3[78]/*w_s*" "B60=$R/e15b/b39/*P_s15?" "C35=$R/e15c/c03/*F_s*"   (-g as,ts3: only these garments)"""
import collections, glob, json, os, sys

import numpy as np

G = {}


def garment(g):                     # same as e15b_opentime.py
    if g not in G:
        flat = np.load(g + "/flat.npz")["positions"]
        kp = json.load(open(g + "/keypoints.json"))
        fc = flat[:, :2] - flat[:, :2].mean(0)
        n = kp["names"]
        if kp.get("body_hw"):
            hw = kp["body_hw"]
        elif "hem_corner_l" in n and "hem_corner_r" in n:
            hw = float(np.mean([abs(fc[n["hem_corner_l"], 0]), abs(fc[n["hem_corner_r"], 0])]))
        else:
            hw = float(np.percentile(np.abs(fc[fc[:, 1] < fc[:, 1].min() + 0.05, 0]), 99))
        G[g] = (flat, fc, np.abs(fc[:, 0]) <= hw)
    return G[g]


def rot_to(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


def near(arr_t, t):
    return int(np.argmin(np.abs(np.asarray(arr_t) - t)))


GONLY, args, it = None, [], iter(sys.argv[1:])
for a in it:
    if a == "-g":
        GONLY = set(next(it).split(","))
    else:
        args.append(a)


def one(run):
    r = json.load(open(run + "/report.json"))
    if r.get("crumple", {}).get("flat"):
        return None
    ph = {e["phase"]: e for e in r["expert_log"] if "phase" in e}
    if "fling" not in ph or "spread" not in ph:
        return None
    att = [e for e in r.get("attach_log", []) if e.get("event") == "attach" and e["arm"] == "Right"]
    latt = [e for e in r.get("attach_log", []) if e.get("event") == "attach" and e["arm"] == "Left"]
    if not att or not latt:
        return None
    flat, fc, body = garment(r["garment"])
    bt = r["belt_top_world_z_m"]
    z = np.load(run + "/cloth_track.npz")
    st = int(z["stride"]) if z["stride"].shape == () else 1
    sub = np.arange(0, len(flat), st)[:z["positions"].shape[1]]
    fs, bsub = fc[sub], body[sub]
    nl, nr = ph["spread"]["left_node"], ph["spread"]["right_node"]
    il = np.argmin(np.linalg.norm(fs - fc[nl], axis=1))
    ir = np.argmin(np.linalg.norm(fs - fc[nr], axis=1))
    v = float(np.mean([fc[nl, 1], fc[nr, 1]])) - fs[:, 1]
    below = bsub & (v > 0.02)
    t_l, t_r = latt[-1]["t_s"], att[-1]["t_s"]
    good = []
    for k, t in enumerate(z["t_belt_s"]):
        if t < t_l or t > t_r + 0.2:
            continue
        x = z["positions"][k].astype(np.float64)
        e = x[ir] - x[il]
        if np.linalg.norm(e) < 1e-3:
            continue
        c = x[bsub & (v > 0.06)].mean(0)
        u = e / np.linalg.norm(e)
        s = (c - x[il]) - ((c - x[il]) @ u) * u
        rsz = float((rot_to(e, np.array([1.0, 0, 0])) @ s)[2] / max(np.linalg.norm(s), 1e-9))
        if np.linalg.norm(s) >= 0.07 and rsz < 0:
            good.append(t)
    key = "open_at_close" if any(abs(t - t_r) < 0.2 for t in good) else ("open_before" if any(t < t_r - 0.2 for t in good) else "never_open")
    tz = np.asarray(z["t_belt_s"])
    if os.environ.get("BEFORE"):             # last cloth_track sample at or before the fling / toss start (B and C move differently after it)
        kf = int(np.where(tz <= ph["fling"]["t_s"] + 1e-6)[0][-1])
    else:
        kf = near(tz, ph["fling"]["t_s"])
    dtf = float(tz[kf] - ph["fling"]["t_s"])
    xf = z["positions"][kf].astype(np.float64)
    zg = 0.5 * (xf[il, 2] + xf[ir, 2]) - bt
    hf = float(((xf[:, 2] - bt) - np.maximum(zg - v, 0.0))[below].__gt__(0.04).mean())
    # swing-proof fold share (11-07): a flat sheet hanging from the top edge, even when it swings about that edge, keeps every vertex about
    # as far from the edge line A-B as it is below the top edge in the flat template (v).  A doubled-back / bunched body comes back up
    # towards the edge line.  Only vertices that would hang clear of the belt in a straight hang (zg - v > 3 cm) count.
    e = xf[ir] - xf[il]
    u = e / max(np.linalg.norm(e), 1e-9)
    w = xf - xf[il]
    dline = np.linalg.norm(w - np.outer(w @ u, u), axis=1)
    free = below & (zg - v > 0.03)
    hf2 = float((dline[free] < v[free] - 0.04).mean()) if free.any() else float("nan")
    tr = json.load(open(run + "/trace.json"))
    xt = min(tr, key=lambda e: abs(e["t"] - (ph["fling"]["t_s"] - 0.05)))
    sp = ph["spread"]
    try:
        bodyc = json.load(open(run + "/body.json"))["body_coverage"]
    except OSError:
        bodyc = None
    return dict(key=key, hf=hf, hf2=hf2, dtf=dtf, tilt=max(xt["L"][4], xt["R"][4]), sep=sp.get("separation_m"), fd=sp.get("flat_distance_m"),
                held=sp.get("held"), t_r=t_r, body=bodyc, done="done" in ph)


rows = []
for a in args:
    lab, pat = a.split("=", 1)
    for run in sorted(glob.glob(pat)):
        if not os.path.exists(run + "/report.json"):
            continue
        g = os.path.basename(run).rsplit("_s", 1)[0][:-1]
        if GONLY and g not in GONLY:
            continue
        x = one(run)
        if x is None:
            continue
        x.update(lab=lab, g=g, name="/".join(run.split("/")[-2:]))
        rows.append(x)
        print(f"{lab:4s} {x['name']:20s} {x['key']:13s} hangF {x['hf']:.2f} {'FOLD ' if x['hf'] >= 0.4 else 'clean'} fold2 {x['hf2']:.2f} "
              f"dt {x['dtf']:+.2f} tilt {x['tilt']:4.0f}  "
              f"sep {x['sep']:.3f} / flat {x['fd']:.3f}  held {x['held']}  body {x['body'] if x['body'] is None else round(x['body'], 3)}")
TH2 = float(os.environ.get("TH2", 0.3))
print()
for lab in sorted({r["lab"] for r in rows}):
    L = [r for r in rows if r["lab"] == lab]
    print(f"{lab}: n {len(L)}  folded (hangF >= 0.4) {sum(r['hf'] >= 0.4 for r in L)} ({100 * np.mean([r['hf'] >= 0.4 for r in L]):.0f}%)"
          f"  folded (fold2 >= {TH2}) {sum(r['hf2'] >= TH2 for r in L)} ({100 * np.mean([r['hf2'] >= TH2 for r in L]):.0f}%)")
    for key in ("open_at_close", "open_before", "never_open"):
        K = [r for r in L if r["key"] == key]
        if K:
            print(f"   {key:13s} n {len(K):3d}  hangF-folded {sum(r['hf'] >= 0.4 for r in K):3d} ({100 * np.mean([r['hf'] >= 0.4 for r in K]):3.0f}%)"
                  f"  fold2-folded {sum(r['hf2'] >= TH2 for r in K):3d} ({100 * np.mean([r['hf2'] >= TH2 for r in K]):3.0f}%)")
    D = [r for r in L if r["done"] and r["body"] is not None]
    for m, th in (("hf", 0.4), ("hf2", TH2)):
        F = [r["body"] for r in D if r[m] >= th]
        C_ = [r["body"] for r in D if r[m] < th]
        mm = lambda xs: "-" if not xs else "%.2f" % np.mean(xs)
        print(f"   done, split by {m} >= {th}: folded n {len(F):3d} body {mm(F)} (>=0.9: {sum(b >= 0.9 for b in F)})  |  "
              f"clean n {len(C_):3d} body {mm(C_)} (>=0.9: {sum(b >= 0.9 for b in C_)})")
