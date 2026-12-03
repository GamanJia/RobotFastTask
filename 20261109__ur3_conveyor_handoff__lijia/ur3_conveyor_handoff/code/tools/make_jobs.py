#!/usr/bin/env python3
"""生成 e15_batch.sh 的任务清单：每行 = <名字> <e15_env.py 的参数>。参数照我们真正跑过的那几行（job_templates.json，
打包时从我们的清单里抽出来并逐字核对过）：动作 B = 11-05 b39 P（最好的快 B），动作 C = B + 一串 C 参数（11-07 c03 F，
60 条干净示教就是它）。名字 = <衣服短名><字母>_s<种子>，C 用字母 F、B 用字母 P（pick_clean.py / label_runs.py 按 F 认 C）。

  source $E15_PKG/env.sh
  # 8 件衣服的短名：ts3 as（短袖）tl010 al（长袖）pl053 pl095（长裤）ps050 ps089（短裤）
  python3 $CODE_ROOT/tools/make_jobs.py --action C --garments ts3,as --seeds 400-495 --lists 4 --out $RUNS/fast_manipulation/e15c/l01
  # 新衣服（add_garment.sh 转好的目录；kind 决定备用抓点：上衣两肩，裤子腰头两点 + q_hw_band=waist）
  python3 $CODE_ROOT/tools/make_jobs.py --action C --new tsn1:$T3_DATA/e15b/top_short_new1:top --seeds 400-447 --lists 2 --out ...
每个种子把所有衣服各排一条，再按种子顺序平均分成 --lists 个清单（jobs_a.txt、jobs_b.txt ...），一张卡跑一个清单。
同一个种子在不同衣服上是不同的衣服团；同一个种子重跑，衣服团也不完全一样（物理不完全可复现），比较时按组比，不要按种子配对。"""
import argparse
import json
import os
import string
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def seeds_of(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--action", choices=["B", "C"], required=True)
    ap.add_argument("--garments", default="", help="job_templates.json 里的短名，逗号分开")
    ap.add_argument("--new", action="append", default=[], help="新衣服：短名:衣服目录:top|pant（可以给多次）")
    ap.add_argument("--seeds", required=True, help="如 400-495 或 400,402,410-420")
    ap.add_argument("--lists", type=int, default=1)
    ap.add_argument("--out", required=True, help="批次目录（清单写在这里，回合也输出到这里）")
    ap.add_argument("--templates", default=os.path.join(HERE, "job_templates.json"))
    a = ap.parse_args()
    T = json.load(open(a.templates))
    data = os.environ.get("T3_DATA") or sys.exit("先 source $E15_PKG/env.sh（要 $T3_DATA）")
    gs = []
    for g in [x for x in a.garments.split(",") if x]:
        if g not in T["garments"]:
            sys.exit(f"没有这件衣服：{g}（有 {', '.join(T['garments'])}）")
        v = T["garments"][g]
        gs.append((g, f"{data}/{v['dir']}", v["expert_B"]))
    for x in a.new:
        g, d, kind = x.split(":")
        if kind not in T["expert_by_kind"]:
            sys.exit(f"kind 只能是 top / pant：{x}")
        if not os.path.exists(os.path.join(d, "garment.usdc")):
            sys.exit(f"{d} 里没有 garment.usdc（先跑 add_garment.sh）")
        gs.append((g, os.path.abspath(d), T["expert_by_kind"][kind]))
    if not gs:
        sys.exit("至少给一件衣服（--garments 或 --new）")
    letter, add = ("F", T["C_addition"]) if a.action == "C" else ("P", "")
    seeds = seeds_of(a.seeds)
    tags = string.ascii_lowercase[:a.lists]
    os.makedirs(a.out, exist_ok=True)
    lines = {t: [] for t in tags}
    for k, s in enumerate(seeds):
        t = tags[k * a.lists // len(seeds)]
        for g, gd, ex in gs:
            args = T["args"].format(DATA=data, GARMENT=gd, SEED=s, EXPERT=ex + add)
            lines[t].append(f"{g}{letter}_s{s} {args}")
    for t in tags:
        p = os.path.join(a.out, f"jobs_{t}.txt")
        if os.path.exists(p):
            sys.exit(f"{p} 已经有了，换一个 --out（不覆盖已有的清单）")
    for t in tags:
        with open(os.path.join(a.out, f"jobs_{t}.txt"), "w") as f:
            f.write("\n".join(lines[t]) + "\n")
        print(f"jobs_{t}.txt: {len(lines[t])} 条（{lines[t][0].split()[0]} … {lines[t][-1].split()[0]}）")
    print(f"动作 {a.action}，{len(gs)} 件衣服 × {len(seeds)} 个种子 = {len(gs) * len(seeds)} 条 -> {a.out}")


if __name__ == "__main__":
    main()
