"""E15：把一个批次目录（e15_batch.sh 的输出）里每个回合的结果列成表，再按变体（输出名去掉 _s<种子>）汇总。
覆盖率：开始 = 右臂出发那一刻；松手 = 放下以后 1 s 内的最大值；最终 = 回合结束（松手约 2 s 后）。
成功（方案里的标准）：最终覆盖率 ≥ 0.8、衣服全在带面上、两只手都抓住过。开局衣服就不全在带面上的回合不算（作废）。
用法：python e15_summarize.py <批次目录> [--md 输出的 markdown 表]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def one(run: Path) -> dict | None:
    try:
        r = json.loads((run / "report.json").read_text())
    except (OSError, ValueError):
        return None
    log = r.get("expert_log", [])
    cov = sorted((s.get("t_belt_s", s["t_s"] - r.get("settle_s", 2.0)), s["coverage"]) for s in r["samples"])
    t_go = next((e["t_s"] for e in log if e.get("phase") == "grasp"), None)
    t_lay = next((e["t_s"] for e in log if e.get("phase") == "lay"), None)
    c0 = next((c for t, c in cov if t_go is not None and t >= t_go), cov[0][1] if cov else None)
    c_rel = max((c for t, c in cov if t_lay is not None and t_lay <= t <= t_lay + 1.0), default=None)
    att = {e["arm"]: e["nodes"] for e in r.get("attach_log", []) if e["event"] == "attach"}
    both = all(att.get(s, 0) >= 3 for s in ("Left", "Right"))
    retry = sum(1 for e in log if e.get("event") == "missed_retry")
    ok = (not r.get("bad_start")) and both and r["final_coverage"] >= 0.8 and r.get("on_belt_fraction", 0) >= 0.99
    return {"name": run.name, "seed": r["seed"], "bad_start": bool(r.get("bad_start")), "phase": r.get("final_phase"),
            "cov0": c0, "cov_release": c_rel, "cov_final": r["final_coverage"], "on_belt": r.get("on_belt_fraction"),
            "attach_R": att.get("Right", 0), "attach_L": att.get("Left", 0), "retry": retry, "both": both,
            "ik": sum(r.get("ik_failures", {}).values()), "success": ok}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", type=Path)
    ap.add_argument("--md", type=Path, default=None)
    a = ap.parse_args()
    rows = [x for x in (one(p) for p in sorted(a.batch.iterdir()) if p.is_dir()) if x]
    f = lambda v: "-" if v is None else f"{v:.2f}"
    lines = ["| 回合 | 种子 | 开局 | 结束阶段 | 覆盖率 开始 → 松手 → 最终 | 绑住的顶点 右 / 左 | 左手重抓 | IK 失败 | 成功 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        lines.append(f"| {x['name']} | {x['seed']} | {'作废' if x['bad_start'] else '正常'} | {x['phase']} | "
                     f"{f(x['cov0'])} → {f(x['cov_release'])} → {f(x['cov_final'])} | {x['attach_R']} / {x['attach_L']} | "
                     f"{x['retry']} | {x['ik']} | {'是' if x['success'] else '否'} |")
    groups = defaultdict(list)
    for x in rows:
        groups[re.sub(r"_s\d+$", "", x["name"])].append(x)
    lines += ["", "| 变体 | 有效回合 | 两手都抓住 | 成功 | 最终覆盖率均值 | 松手时均值 |", "|---|---|---|---|---|---|"]
    for g, xs in sorted(groups.items()):
        v = [x for x in xs if not x["bad_start"]]
        n = len(v)
        mean = lambda k: sum(x[k] for x in v if x[k] is not None) / max(1, sum(1 for x in v if x[k] is not None))
        lines.append(f"| {g} | {n} | {sum(x['both'] for x in v)}/{n} | {sum(x['success'] for x in v)}/{n} | "
                     f"{mean('cov_final'):.2f} | {mean('cov_release'):.2f} |")
    text = "\n".join(lines)
    print(text)
    if a.md:
        a.md.write_text(text + "\n")


if __name__ == "__main__":
    main()
