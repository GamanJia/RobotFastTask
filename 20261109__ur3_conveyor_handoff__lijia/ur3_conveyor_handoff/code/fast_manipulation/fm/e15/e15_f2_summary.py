"""E15 fling2 批次的一行一回合小结（覆盖率后面括号里是"相对平铺在带上"的：÷ FLAT_ON_BELT）：开局 → 抓两个肩前 → 铺完 → 每次补救以后 → 最终的覆盖率，有没有先走 lift，抓空、IK 失败。
用法：python e15_f2_summary.py <批次目录>
"""
import json
import sys
from pathlib import Path

# 平铺状态（参照）直接放到带子上、不碰它，自己就只有 0.883（10-28 batch_flat/flat_ride，12 s 里 0.880–0.889）：
# 布料的静止形状是立体的衣服，压平以后边缘翘起来，轮廓一圈往里收约 1 cm。"相对覆盖率" = 覆盖率 ÷ 这个数
FLAT_ON_BELT = 0.883

for run in sorted(p for p in Path(sys.argv[1]).iterdir() if p.is_dir()):
    try:
        r = json.loads((run / "report.json").read_text())
    except (OSError, ValueError):
        err = run / "error.json"
        print(f"{run.name:10s} 没跑完" + (f"：{json.loads(err.read_text())['error'][:80]}" if err.exists() else ""))
        continue
    if r.get("bad_start"):
        print(f"{run.name:10s} 开局作废（带面上 {r.get('start_on_belt_fraction')}）")
        continue
    log = r.get("expert_log", [])
    ph = {e["phase"]: e for e in log if "phase" in e}
    stage0 = any(e.get("event") == "no_pair_on_pile" for e in log)
    fixes = [e for e in log if e.get("event") == "fix"]
    missed = [e.get("event") for e in log if e.get("event") in ("pair_missed", "fix_missed", "missed_retry")]
    covs = [f"{ph[k]['coverage']:.2f}" if k in ph and "coverage" in ph[k] else "-" for k in ("grasp2", "fix", "finish")]
    lays = [f"{e['coverage']:.2f}/{e['body_residual_m'] * 100:.0f}cm" for e in log
            if e.get("phase") in ("wait2", "fix") and "body_residual_m" in e]           # 每次铺完：覆盖率 / 衣身配准误差
    att = [str(a.get("nodes")) for a in r.get("attach_log", []) if a["event"] == "attach"]
    ik = r.get("ik_failures_by_state", {})
    ik_s = ",".join(f"{k}:{v}" for k, v in sorted(ik.items(), key=lambda kv: -kv[1])[:3])
    print(f"{run.name:10s} 最终 {r['final_coverage']:.3f}（{r['final_coverage'] / FLAT_ON_BELT:.3f}） | 抓肩前 {covs[0]} 铺完 {covs[1]} 补完 {covs[2]} | "
          f"铺完 [{' '.join(lays)}] 绑 [{' '.join(att)}] | {'先 lift ' if stage0 else ''}补救 {len(fixes)} 次（袖 {sum(e.get('sleeve', False) for e in fixes)}）"
          f"{' 抓空 ' + '/'.join(missed) if missed else ''} | 结束 {r.get('final_phase')} t={max((e['t_s'] for e in log), default=0):.1f}"
          f" | IK 失败 {ik_s or 0} | 带面上 {r.get('on_belt_fraction')}")
