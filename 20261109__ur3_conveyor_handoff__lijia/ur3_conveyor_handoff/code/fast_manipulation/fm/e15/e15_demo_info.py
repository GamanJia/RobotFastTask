"""E15：给一个 demo 目录写 info.json（录像浏览页读它）。参数：<源运行目录> <demo 目录> <录像秒数>。由 scripts/e15_make_demo.sh 调用。
note 按专家策略写：lift（10-28 起，参考录像的做法：拎起来、垂下来、两手拉开靠重力展平）；flag / pull 是之前作废的做法。
录像里的时间 = 带子开动后的时间 + 开头揉团的时间（settle_s）。"""
import json
import math
import os
import sys

S, D, dur = sys.argv[1], sys.argv[2], float(sys.argv[3])
r = json.load(open(S + "/report.json"))
P = json.load(open(S + "/expert_params.json"))
strategy = P.get("strategy", "flag")
off = 0.0 if r.get("hide_settle") else float(r["settle_s"])     # E15B --hide-settle：揉团那几秒没录，录像从带子开动开始
log = r["expert_log"]
cov = sorted((s["t_belt_s"], s["coverage"]) for s in r["samples"])


def ev(pred):
    return next((e for e in log if pred(e)), None)


def v(t):                       # 带子开动后的时间 → 录像里的秒数
    return f"{t + off:.1f}"


g = 2 if r["gravity_m_s2"] > 15 else 1
FLAT_ON_BELT = 0.883     # 平铺的衣服原样放到带上自己就只有 0.883（batch_flat/flat_ride）：fling2 按"相对平铺在带上"= 覆盖率 ÷ 0.883 判
# E15B（quick）的覆盖率本来就是除以"这件 T 恤平放到带上落平"算的（e15b_make_garment / flat.npz），不再除 0.883
rel = r["final_coverage"] if strategy == "quick" else r["final_coverage"] / FLAT_ON_BELT
goal = {"fling2": 0.95, "quick": 0.98}.get(strategy, 0.8)   # 10-28 起用户的硬要求：0.95 以上（fling2 按相对的算）；B（quick）用户 11-01 定的 0.98–1.0
ok = (rel if strategy == "fling2" else r["final_coverage"]) >= goal
# B 11-03 用户："两个袖子没有叠的很好也无所谓……保证速度的同时，保证衣服主体的展平率是够的就行"：
# 有 body.json（e15b/diag/e15b_body.py 写的衣身展平率，不算袖子）就按衣身判，暂按 ≥ 0.90 算够
try:
    bj = json.load(open(S + "/body.json"))
except (OSError, ValueError):
    bj = None
if strategy == "quick" and bj is not None:
    goal = 0.8 if P.get("q_back") else 0.90
    ok = bj["body_coverage"] >= goal
# 11-08 clean_* demo（E15-C 挑给训练集的干净示教）按用户 11-07 定的标准写：5.5 s 内做完、衣身展平率 ≥ 0.8
clean = os.path.basename(os.path.normpath(D)).startswith("clean_")
try:                           # 11-03 起 e15b_make_garment.py 在 keypoints.json 里写 kind（top / pant）和 label（中文名）
    gkp = json.load(open(str(r.get("garment", "")) + "/keypoints.json"))
except (OSError, ValueError):
    gkp = {}
is_pant = gkp.get("kind") == "pant"
kind_g = gkp.get("label") or ("长袖" if "long" in str(r.get("garment", "")) else "短袖 T 恤")
lay = ev(lambda e: e.get("phase") in ("lay", "lay3", "drop"))
start_ev = ev(lambda e: e.get("phase") in ("grasp_top", "grasp", "grasp2", "grasp1"))
c0 = next((c for t, c in cov if start_ev and t >= start_ev["t_s"]), cov[0][1])
c_rel = max((c for t, c in cov if lay and lay["t_s"] <= t <= lay["t_s"] + 2.5), default=None)
if strategy == "quick":
    dn = ev(lambda e: e.get("phase") == "done")
    if clean and bj is not None:
        goal = 0.8
        ok = bj["body_coverage"] >= goal and dn is not None and dn["t_s"] <= 5.5
    start_txt =("录像一开始衣服平铺在带上（平铺开局：只看衣服挂得干净时最好能铺多平，不算任务数据）" if r.get("crumple", {}).get("flat")
                 else "录像一开始衣服团已经在带上")
    ad = r.get("air_drag")             # 11-04 b38：e15_env.py --air-drag（布料加了空气阻力，和之前的仿真不一样）
    head = (f"种子 {r['seed']} · {g} g · 带速 {r['belt_speed_m_s']:g} m/s · {kind_g} · {start_txt} · "
            + (f"布料加了空气阻力（C_d {ad['cd']:g}，之前的 demo 没有） · " if ad else "")
            + (f"做完一件用 {v(dn['t_s'])} s · " if dn else ""))
    if bj is not None and is_pant:
        head += (f"裤子展平率 {bj['body_coverage']:.3f}（整条裤子；1.0 = 和这条裤子平放到带上一样；衣身展平阈值 ≥ {goal:g} 算够，{'够' if ok else '不够'}），"
                 f"覆盖率 {c0:.2f} → {r['final_coverage']:.3f}。")
    elif bj is not None:
        bar = (f"干净示教的标准是 5.5 s 内做完、衣身展平率 ≥ 0.8（用户 11-07 定），{'达标' if ok else '没达标'}" if clean
               else f"衣身展平阈值 ≥ {goal:g} 算够，{'够' if ok else '不够'}")
        head += (f"衣身展平率 {bj['body_coverage']:.3f}（不算两只袖子；1.0 = 和这件衣服平放到带上一样；{bar}），"
                 f"整件覆盖率 {c0:.2f} → {r['final_coverage']:.3f}。")
    else:
        head += f"覆盖率 {c0:.2f} → 最终 {r['final_coverage']:.3f}（1.0 = 和这件 T 恤平放到带上一样；标准 ≥ {goal:g}，{'达到' if ok else '没到'}）。"
elif strategy == "fling2":
    head = (f"种子 {r['seed']} · {g} g · 带速 {r['belt_speed_m_s']:g} m/s · 覆盖率 {c0:.2f} → 最终 {r['final_coverage']:.3f}，"
            f"相对平铺在带上 {rel:.3f}（标准：相对 ≥ {goal:g}，{'达到' if ok else '没到'}）。")
else:
    head = (f"种子 {r['seed']} · {g} g · 带速 {r['belt_speed_m_s']:g} m/s · 覆盖率 {c0:.2f} → 最终 {r['final_coverage']:.2f}"
            f"（标准 {goal:g}，{'达到' if ok else '没到'}）。")
if strategy == "fling2":
    pair = [e for e in log if e.get("phase") == "grasp2"]
    lays = [e for e in log if e.get("phase") in ("wait2", "fix") and "body_residual_m" in e]   # 每铺完一次记一条
    slay = [e for e in log if e.get("event") == "sleeve_lay"]
    fixes = [e for e in log if e.get("event") == "fix"]
    what = "两个下摆角（找不到再找两个肩）" if P.get("hem_first") else "两个肩"      # hem_first（10-30 M 批）：先抓两个下摆角倒着挂
    pre = (f"衣服团上找不到{'两个下摆角、也找不到两个肩' if P.get('hem_first') else '两个肩'}，先左手拎起来、右手抓垂下来的那一截、拉开、铺下去，"
           f"再在带上找{what}；" if ev(lambda e: e.get("event") == "no_pair_on_pile") else "")
    body = pre

    def hang(e):                # 这一次两只手抓的：两个肩，或者两个下摆角（hem_pair / hem_first，倒着挂，衣身从领口那头开始铺）
        return "两个下摆角" if e.get("pair") == "hem" else "两个肩"

    if pair:
        hem0 = pair[0].get("pair") == "hem"
        body += (f"录像 {v(pair[0]['t_s'])} s 两只手同时去抓{hang(pair[0])}，提起来挂开（两手隔 {pair[0]['separation_m']:.2f} m）"
                 f"{'、衣服倒着垂下来' if hem0 else ''}、扬一下，竖直往下放到衣服碰到带面，再沿 45° 斜线往机械臂这边收、往下放，"
                 f"衣身从{'领口那头' if hem0 else '下摆'}开始铺在带上")
    if len(lays) > 1:
        seq = " → ".join("%.2f" % e["coverage"] for e in lays)
        rest = pair[1:]
        if rest and any(e.get("pair") != pair[0].get("pair") for e in rest):
            body += f"；铺完不够平就再挂再铺，后面 {len(rest)} 次抓的是{'、'.join(dict.fromkeys(hang(e) for e in rest))}"
            h1 = next((e for e in rest if e.get("pair") == "hem"), None)
            if h1 is not None and pair[0].get("pair") != "hem":
                body += f"（倒着挂，两手隔 {h1['separation_m']:.2f} m，衣身从领口那头开始铺）"
            body += f"，一共铺了 {len(lays)} 次（覆盖率 {seq}）"
        else:
            body += f"；铺完不够平就重新抓{hang(pair[0]) if pair else '两个肩'}再挂再铺，一共铺了 {len(lays)} 次（覆盖率 {seq}）"
        if pair and pair[-1].get("pair") == "hem":
            body += "，铺完下摆朝机械臂、领口朝外"
    elif lays:
        body += f"（铺完 {lays[0]['coverage']:.2f}）"
    if slay:
        body += f"；{v(slay[0]['t_s'])} s 起两只手各抓一只袖口，提到肩正上方再斜着放下，把袖子铺直"
    if fixes:
        body += (f"；再补救 {len(fixes)} 次：把露在上面、离平铺时该在的地方最远的点（{sum(e['sleeve'] for e in fixes)} 次是袖子）"
                 f"抓起来贴着带面拉过去")
    unf = [e for e in log if e.get("event") == "unfold"]
    if unf:
        body += f"；{v(unf[0]['t_s'])} s 起把对折的袖子横着拉开 {len(unf)} 次"
    pr = [e for e in log if e.get("event") == "press"]
    if pr:
        who = "两只手" if len(pr) == 2 else ("左手" if pr[0]["arm"] == "Left" else "右手")
        body += (f"；{v(pr[0]['t_s'])} s 起{who}合上夹爪，沿两只袖子从肩到袖口每 2 cm 压一下（一共 {sum(e['points'] for e in pr)} 下），"
                 f"把鼓着的袖管压扁（压之前 {pr[0]['coverage']:.3f}）")
    body += f"，最终 {r['final_coverage']:.3f}（相对 {rel:.3f}）。"
elif strategy == "quick":         # E15B：揪起来 → 抓领口、袖口两个点 → 往前扬一下 → 直接铺到带上
    kind = {"collar": "领口", "sleeve": "袖口", "top": "衣服团最高处", "shoulder_l": "左肩", "shoulder_r": "右肩", "shoulder_tip_l": "左肩外端", "shoulder_tip_r": "右肩外端",
            "sleeve_top_l": "左袖口上角", "sleeve_top_r": "右袖口上角", "cuff_l": "左袖口", "cuff_r": "右袖口",
            "body_top_l": "衣身左上角", "body_top_r": "衣身右上角",
            "waist_l": "腰头左边", "waist_r": "腰头右边", "waist_corner_l": "腰头左角", "waist_corner_r": "腰头右角"}
    if is_pant:                   # 裤子的 body_top_l / _r（q_hw_band=waist）就是腰头两个角
        kind.update(body_top_l="腰头左角", body_top_r="腰头右角", top="裤子团最高处")
    who = {"Left": "左手", "Right": "右手"}
    g1 = ev(lambda e: e.get("phase") == "grasp1")
    closed = [e for e in log if e.get("event") == "closed"]
    g2 = [e for e in log if e.get("phase") == "grasp2"]
    g3 = [e for e in log if e.get("phase") == "grasp3"]
    hand = ev(lambda e: e.get("phase") == "handover")
    spread = ev(lambda e: e.get("phase") == "spread")
    fling = ev(lambda e: e.get("phase") == "fling")
    diag = ev(lambda e: e.get("phase") == "diag")
    done = ev(lambda e: e.get("phase") == "done")
    c_left = next((e for e in closed if e["arm"] == "Left"), None)
    what = "平铺的衣服" if r.get("crumple", {}).get("flat") else "衣服团"
    body = f"录像 {v(c_left['t_s'] if c_left else g1['t_s'])} s 左手揪住{what}（{kind.get(g1.get('kind'), '?')}）拎起来，衣服整件垂下来"
    if g2 and g2[0].get("early"):     # q_early：左手一拎，右手同时出发（11-02 用户的第 1 点）
        body += (f"；左手一往上拎，右手就同时出发去抓{kind.get(g2[-1]['kind'], '?')}"
                 f"{'（第 %d 次才抓住）' % len(g2) if len(g2) > 1 else ''}")
    elif g2:
        body += (f"；{v(g2[-1]['t_s'])} s 右手认出垂着的衣服上的{kind.get(g2[-1]['kind'], '?')}、过去抓住"
                 f"{'（第 %d 次才抓住）' % len(g2) if len(g2) > 1 else ''}")
    ds = ev(lambda e: e.get("event") == "drag_start")     # 11-07 c05 q_drag：左手拎到位以后接着慢慢拖，等右手抓住再停
    if ds:
        dz = ev(lambda e: e.get("event") == "drag_stop")
        dd = (sum((a - b) ** 2 for a, b in zip(dz["hold_m"], ds["from_m"])) ** 0.5) if dz else None
        vx, vy = ds["v_m_s"]
        way = "往下游" if abs(vx) >= abs(vy) and vx > 0 else ("往上游" if abs(vx) >= abs(vy) else ("往外" if vy > 0 else "往机械臂这边"))
        body += (f"；{v(ds['t_s'])} s 左手拎到位以后不停，接着{way}慢慢拖（{(vx * vx + vy * vy) ** 0.5:g} m/s），衣服下半截在带上一直被拖着"
                 + (f"，{v(dz['t_s'])} s {'右手抓住第二个角' if dz.get('why') == 'right_closed' else '拖满了'}才停（拖了 {100 * dd:.0f} cm）"
                    if dz else ""))
    if hand and g3:
        body += (f"；左手第一下抓的不是要抓的点：{v(hand['t_s'])} s 右手先拎住，左手松开、再去抓{kind.get(g3[-1]['kind'], '?')}"
                 f"{'（第 %d 次才抓住）' % len(g3) if len(g3) > 1 else ''}")
    via = ev(lambda e: e.get("phase") == "via")     # 11-04 b38 q_via：右手先绕到左手旁边再拉开
    if via and (via.get("via") or {}).get("dir"):
        body += (f"；{v(via['t_s'])} s 右手先绕到左手旁边（{'往机械臂那边' if via['via']['dir'] == '-y' else '往外'}"
                 f"挪 {(P.get('q_via_d', 0.0) or via['separation_m']):.2f} m），免得拉开时把衣身兜到上沿上面")
    if spread:
        body += f"；{v(spread['t_s'])} s 两只手拉开 {spread['separation_m']:.2f} m"
    cdrop = ev(lambda e: e.get("phase") == "cdrop")    # C（11-05 q_back）：往里往上扬，再快速往下放
    if fling and P.get("q_back"):
        det = [e for e in r.get("attach_log", []) if e.get("event") == "detach" and e["t_s"] >= fling["t_s"]]
        y_top = P.get("q_y_spread", 0.4) - P.get("toss_dy", 0.0)
        d2 = P.get("toss_dy2", 0.0)
        if d2 >= 0:                   # 放下的同时往里收（最多收到 y_min_lay）
            how = (f"同时再往机械臂这边收 {100 * min(d2, max(y_top - P.get('y_min_lay', 0.21), 0.0)):.0f} cm"
                   if min(d2, max(y_top - P.get("y_min_lay", 0.21), 0.0)) > 0.005 else "竖直往下")
        else:                         # c01 D/F/G：放下的同时往外扫（最多扫到 y_max_lay），衣服从近侧铺到远侧
            how = (f"同时往外（远离机械臂）扫 {100 * min(-d2, max(P.get('y_max_lay', 0.5) - y_top, 0.0)):.0f} cm，"
                   f"衣服从近侧铺到远侧")
        track = ""                    # 11-06 c02：手臂跟不上时录像里的手不走计划的那条线（trace.json 10 Hz），照实际走的写
        if cdrop and det and os.path.exists(S + "/trace.json"):
            tr = [x for x in json.load(open(S + "/trace.json")) if cdrop["t_s"] <= x["t"] <= min(e["t_s"] for e in det)]
            lag = max((math.dist(x[s][1], x[s][2]) for x in tr for s in "LR"), default=0.0)   # [1] 目标、[2] 实际 TCP
            if len(tr) >= 3 and lag > 0.08:
                nm, parts = {"L": "左", "R": "右"}, []
                rise = {s: max(x[s][2][2] for x in tr) - tr[0][s][2][2] for s in "LR"}
                if any(rise[s] > 0.03 for s in "LR"):
                    parts.append("、".join(f"{nm[s]}手先往上抬了 {100 * rise[s]:.0f} cm" for s in "LR" if rise[s] > 0.03))
                if d2 > 0:            # 往里收的那段：手往下落到一半的时候，往里收的是不是已经收完了九成
                    first = []
                    for s in "LR":
                        y0, y1 = tr[0][s][2][1], tr[-1][s][2][1]
                        k = max(range(len(tr)), key=lambda i: tr[i][s][2][2])      # 这只手最高的那一刻
                        zt, z1 = tr[k][s][2][2], tr[-1][s][2][2]
                        if y0 - y1 > 0.03 and zt - z1 > 0.05:
                            h = next(x for x in tr[k:] if x[s][2][2] <= 0.5 * (zt + z1))
                            first.append((s, (y0 - h[s][2][1]) / (y0 - y1) >= 0.9))
                    if first and all(f for _, f in first):
                        parts.append("手先往机械臂这边收完、再往下落")
                    elif any(f for _, f in first):
                        parts.append("、".join(nm[s] for s, f in first if f) + "手先往机械臂这边收完、再往下落")
                track = f"——机械臂跟不上（实际的手最多落后目标 {100 * lag:.0f} cm）" + ("：" + "，".join(parts) if parts else "")
        body += (f"，{v(fling['t_s'])} s 往里往上扬一下（往机械臂那边 {100 * P.get('toss_dy', 0.0):.0f} cm、往上 {100 * P.get('toss_h', 0.0):.0f} cm，"
                 f"{P.get('t_toss', 0.0):g} s）")
        if cdrop:
            body += (f"；{v(cdrop['t_s'])} s 起快速往下放到带面（最快 {P.get('toss_v', 0.0):g} m/s，{how}）{track}，"
                     + ("手真的到了带面再" if P.get("toss_tol", 0.0) > 0 else "")
                     + (f"松手（{v(min(e['t_s'] for e in det))} s）" if det else "松手"))
    elif fling:
        body += (f"，{v(fling['t_s'])} s 往前往上扬一下（往前 {100 * P.get('dy_fling', 0.0):.0f} cm、"
                 f"往上 {100 * P.get('h_fling', 0.0):.0f} cm）")
        top = ev(lambda e: e.get("event") == "fling_top")
        if top and top["lag_m"] > 0.05:      # 11-03 b20：故意让扬快过手臂（肘关节跟不上），手先往下一沉、把衣服按到带上再扬起来
            body += f"——扬得比手臂快，手先往下一沉、再扬起来，等 {top['waited_s']:.1f} s 时还差 {100 * top['lag_m']:.0f} cm 没到最高点就往下放"
    if diag:
        det = [e for e in r.get("attach_log", []) if e.get("event") == "detach" and e["t_s"] >= diag["t_s"]]
        rel_t = [min(e["t_s"] for e in det if e["arm"] == s_) for s_ in {e["arm"] for e in det}]   # 每只手铺完的那一下（不算后面铺袖子的）
        how = ("顺着四分之一圆弧往机械臂这边铺（衣服绕着已经着地的下摆倒下去，最后一段手竖直往下）" if diag.get("arc")
               else "沿 45° 斜线往机械臂这边铺")
        body += (f"，竖直放下（{P.get('v_drop', 0.0):g} m/s）、衣服碰到带面以后{how}"
                 f"（{v(diag['t_s'])} s 起，{P.get('v_diag', 0.0):g} m/s），"
                 + (f"{v(max(rel_t))} s 松手" if rel_t else "松手"))
    if done:
        body += f"；{v(done['t_s'])} s 两只手抬起来停住，做完"
    else:
        body += f"；没做完（{r.get('final_phase')}）"
    body += f"，最终覆盖率 {r['final_coverage']:.3f}，{100 * r.get('on_belt_fraction', 1.0):.1f}% 的布在带面上。"
elif strategy == "lift":
    top = ev(lambda e: e.get("phase") == "grasp_top")
    cl = {e["arm"]: e["t_s"] for e in log if e.get("event") == "closed"}
    bot = ev(lambda e: e.get("phase") == "grasp_bottom")
    spread = ev(lambda e: e.get("phase") == "spread")
    corner = {"cuff_l": "左袖口", "cuff_r": "右袖口", "shoulder_l": "左肩", "shoulder_r": "右肩",
              "hem_l": "下摆左角", "hem_r": "下摆右角"}.get(top.get("corner"), "最高处")
    body = (f"录像 {v(cl['Left'])} s 左臂抓住衣服团（{corner}）拎起来，衣服垂下来、下端被带子拖出一截；"
            f"{v(bot['t_s'])} s 右臂去抓那一截的末端（{v(cl['Right'])} s 合爪）；"
            f"两手提起、拉开 {spread['separation_m']:.2f} m，衣服靠重力垂开；"
            f"{v(lay['t_s'])} s 起一边往下放一边往机械臂这边收，平铺到带上松手。")
else:
    body = "（作废的旧策略）"
info = {"run": S, "strategy": strategy, "crumple": r.get("crumple", {}).get("mode", "rotate"), "seed": r["seed"],
        "gravity_m_s2": r["gravity_m_s2"], "belt_speed_m_s": r["belt_speed_m_s"], "coverage_start": c0,
        "coverage_at_release": c_rel, "coverage_final": r["final_coverage"], "coverage_final_rel": round(rel, 4),
        "success": ok, "duration_s": dur,
        "note": head + body + (f"（开头 {off:g} s 是揉团：捏住一点挂起来、放下）" if off else "")}
json.dump(info, open(D + "/info.json", "w"), ensure_ascii=False, indent=1)
print(info["note"])
