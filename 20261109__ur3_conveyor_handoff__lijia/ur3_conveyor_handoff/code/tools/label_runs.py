"""E15-C 回合清洗标注（11-09，交接用）：给动作 C 的每条回合打一个标签、写明原因，写成 tsv。
干净示教的标准和 pick_clean.py 一样（用户 11-07 定）：不拖的普通 C、衣服团开局、做完、5.5 s 内、衣身展平率 ≥ 0.8；
这里另外查"卡顿"：任务中间两只手同时停住、过一会儿又接着动。

标签（label，按这个先后判，先中先算）：
  sim_error   仿真没跑完：没有 report.json（多半是启动时渲染初始化报错 vkCreateRayTracingPipelinesKHR，或者进程被结束了）
  grasp_fail  没做完：有一只手两次都没抓住，专家放弃（final_phase = *_missed_done / *_none_done）
  slow        做完了，但超过 5.5 s（右手抓空了重抓，或者走了换手那条路）
  not_flat    5.5 s 内做完，但衣身展平率 < 0.8（多数是拉开时衣服挂成对折）
  stall       5.5 s 内做完、展平率也够，但中间两只手同时停住超过 0.2 s（卡顿）
  clean       干净
其余几列：retries（抓空后重抓的次数）、handover（1 = 走了换手那条路）、stall_s（任务里两只手同时停住、之后又动起来的最长一段，秒）、
tail_s（做完以后录像还在录的时长，转成训练数据时要剪掉）、done_s、body（衣身展平率）、final_phase。
"停住" = 两只手 12 个臂关节的角速度都低于 0.05 rad/s（joints.npz 里每帧的关节角，30 帧/s）。

用法：python label_runs.py <输出 .tsv> <批次目录> ...   （在 $RUNS/fast_manipulation 下跑；先用 e15b_body.py 算好 body.json）
只看名字是 <衣服>F_s<种子> 的回合（c03、c04、d01、d02 里普通 C 都这样起名），开了 q_drag 的、平铺开局的跳过。要 numpy。"""
import glob
import json
import os
import sys

import numpy as np

STILL, STALL_MIN, T_MAX, BODY_MIN = 0.05, 0.2, 5.5, 0.8


def read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def stall_and_tail(d, t_end):
    """任务里最长的一次"停住又接着动"（秒）和做完以后还录了多久（秒）。"""
    z = np.load(d + "/joints.npz")
    q = z["q"][:, :, :6]
    t = (z["frame_tick"] - z["frame_tick"][0]) * float(z["dt_s"])
    sp = (np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None, None]).max(axis=(1, 2))
    moved, best, s0 = False, 0.0, None
    for i, s in enumerate(sp):
        if t[i] > t_end:
            break
        if s >= STILL:
            if s0 is not None:
                best = max(best, t[i] - s0)
            moved, s0 = True, None
        elif moved and s0 is None:
            s0 = t[i]
    return round(float(best), 2), round(float(max(t[-1] - t_end, 0.0)), 2)


def label_one(d):
    name = os.path.basename(d)
    g, s = name.rsplit("_s", 1)
    row = {"run": d, "shirt": g[:-1], "seed": int(s), "label": "", "reason": "", "done_s": "", "body": "", "retries": "",
           "handover": "", "stall_s": "", "tail_s": "", "final_phase": ""}
    P = read(d + "/expert_params.json")
    if P is not None and (P.get("q_drag_vx") or P.get("q_drag_vy") or not P.get("q_back")):
        return None
    # A report can still be written after PhysX exhausts a GPU contact buffer.
    # Such output cannot establish a physically valid clean demonstration.
    log_path = os.path.join(d, "run.log")
    if os.path.exists(log_path):
        with open(log_path, errors="replace") as f:
            runtime_log = f.read()
        fatal_markers = ("Deformable surface contact buffer overflow", "CUDA error:", "CUDA out of memory")
        fatal = next((marker for marker in fatal_markers if marker in runtime_log), None)
        if fatal:
            row.update(label="sim_error", reason=f"运行时物理或 GPU 错误：{fatal}；禁止进入训练集")
            return row
    r = read(d + "/report.json")
    if r is None:
        row.update(label="sim_error", reason="没有 report.json：仿真没跑完（看 run.log）")
        return row
    if r.get("replay_actions"):
        return None  # Acceptance replay is never an additional expert demonstration.
    if r.get("crumple", {}).get("flat"):
        return None
    log = r["expert_log"]
    ph = {e["phase"]: e["t_s"] for e in log if "phase" in e}
    fin = r["final_phase"]
    retries = sum(1 for e in log if e.get("event") == "missed_retry" or e.get("phase") == "regrasp")
    handover = int(any(e.get("phase") == "handover" for e in log))
    t_end = ph.get("done", ph.get(fin, max(e["t_s"] for e in log)))
    stall, tail = stall_and_tail(d, t_end)
    bj = read(d + "/body.json")
    body = bj["body_coverage"] if bj else None
    row.update(done_s=ph.get("done", ""), body=round(body, 3) if body is not None else "", retries=retries, handover=handover,
               stall_s=stall, tail_s=tail, final_phase=fin)
    if fin != "done":
        row.update(label="grasp_fail", reason=f"没做完（{fin}）：有一只手两次都没抓住，{t_end:.1f} s 放弃")
    elif ph["done"] > T_MAX:
        why = "走了换手那条路" if handover else (f"右手抓空 {retries} 次、重抓" if retries else "中间等得久")
        row.update(label="slow", reason=f"{why}，{ph['done']:.2f} s 才做完（要 ≤ {T_MAX} s）")
    elif body is None:
        row.update(label="not_flat", reason="没有 body.json（先跑 e15b_body.py）")
    elif body < BODY_MIN:
        row.update(label="not_flat", reason=f"衣身展平率 {body:.2f}（要 ≥ {BODY_MIN}），多数是拉开时挂成对折")
    elif stall > STALL_MIN:
        row.update(label="stall", reason=f"中间两只手同时停住 {stall:.2f} s 又接着动（卡顿）")
    else:
        row.update(label="clean", reason=f"{ph['done']:.2f} s 做完，衣身展平率 {body:.2f}")
    return row


def main():
    out, rows = sys.argv[1], []
    for B in sys.argv[2:]:
        for d in sorted(glob.glob(os.path.join(B, "*F_s*"))):
            if os.path.isdir(d):
                row = label_one(d)
                if row:
                    rows.append(row)
    cols = list(rows[0]) if rows else []
    with open(out, "w") as f:
        f.write("\t".join(cols) + "\n")
        for x in rows:
            f.write("\t".join(str(x[c]) for c in cols) + "\n")
    order = ["clean", "stall", "not_flat", "slow", "grasp_fail", "sim_error"]
    shirts = sorted({x["shirt"] for x in rows})
    print(f"{len(rows)} 条 -> {out}")
    print("标签".ljust(12) + "".join(s.rjust(8) for s in shirts) + "合计".rjust(8))
    for lb in order:
        n = [sum(1 for x in rows if x["label"] == lb and x["shirt"] == s) for s in shirts]
        print(lb.ljust(12) + "".join(str(v).rjust(8) for v in n) + str(sum(n)).rjust(8))
    st = [x for x in rows if x["label"] not in ("sim_error",) and x["stall_s"] != "" and x["stall_s"] > STALL_MIN]
    print(f"中间卡顿 > {STALL_MIN} s 的（不管别的标签）：{len(st)} 条；其中标签是 slow {sum(1 for x in st if x['label'] == 'slow')}、"
          f"grasp_fail {sum(1 for x in st if x['label'] == 'grasp_fail')}、not_flat {sum(1 for x in st if x['label'] == 'not_flat')}")


if __name__ == "__main__":
    main()
