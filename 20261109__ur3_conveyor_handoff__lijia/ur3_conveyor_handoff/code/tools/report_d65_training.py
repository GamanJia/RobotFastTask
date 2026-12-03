"""Read-only training observer; writes a reviewable report, never starts a model."""
import argparse
import datetime
import html
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/fast_manipulation/pi05_d65_new52_20261112'
NAME = 'full_new52_cov65_s42_lr1e5_bs3_fsdp3'
EXP = OUT / 'experiments' / NAME
CHECKPOINTS = OUT / 'checkpoints/pi05_ur3_d_full' / NAME


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def lines(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            # The writer may be appending the final line right now.
            continue
    return result


def atomic(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def checkpoint(path):
    metadata = read(path / '_CHECKPOINT_METADATA', {})
    files = list(path.rglob('*')) if path.is_dir() else []
    sizes = []
    for p in files:
        try:
            if p.is_file():
                sizes.append(p.stat().st_size)
        except FileNotFoundError:
            pass
    trees = all((path / tree / '_METADATA').is_file() and
                (path / tree / 'manifest.ocdbt').is_file() for tree in ('params', 'train_state'))
    return dict(path=str(path), committed=bool(metadata.get('commit_timestamp_nsecs')),
                tree_metadata_present=trees, bytes=sum(sizes), files=len(sizes),
                structurally_valid=bool(metadata.get('commit_timestamp_nsecs')) and trees and sum(sizes) > 1024**3)


def snapshot():
    authorization = read(ROOT / 'EXPERIMENT_RECOVERY.json', {})
    recovery_id = authorization.get('id')
    records = lines(EXP / 'metrics.jsonl')
    current = [r for r in records if r.get('recovery_id') == recovery_id and 'loss' in r]
    progress = read(EXP / 'progress.json', {})
    if progress.get('recovery_id') != recovery_id:
        progress = {}
    resume_step = authorization.get('resume_step', 0)
    step = max([resume_step, progress.get('step', 0)] + [r['step'] for r in current])
    # Discard optimizer steps beyond the recovery point from failed attempts.
    trajectory = {r['step']: r for r in records if 'loss' in r and r['step'] <= resume_step}
    trajectory.update({r['step']: r for r in current})
    base = next((r for r in records if r.get('event') == 'base_validation'), None)
    validations = {r['step']: r for r in records + lines(EXP / 'validation_metrics.jsonl')
                   if 'validation_loss' in r and
                   (r['step'] <= resume_step or r.get('recovery_id') == recovery_id)}
    best = read(EXP / 'best_checkpoint.json')
    final = read(EXP / 'final_full_validation.json')
    complete = read(EXP / 'training_complete.json')
    saved = {int(p.name): checkpoint(p) for p in CHECKPOINTS.iterdir() if p.is_dir() and p.name.isdigit()}
    valid = sorted(s for s, c in saved.items() if c['structurally_valid'])
    artifacts_verified = bool(complete and complete.get('step') == 2000 and 2000 in valid and
                    best and best.get('step') in valid and final and
                    final.get('full_validation') is True and final.get('validation_samples') == 1004 and
                    math.isfinite(final.get('validation_loss', float('nan'))))
    completion = read(OUT / 'completion.json', {})
    audit = read(OUT / 'training_report/model_artifact_audit.json', {})
    audit_passed = audit.get('status') == 'PASS' and audit.get('recovery_id') == recovery_id
    verified = artifacts_verified and audit_passed and completion.get('status') == 'COMPLETE' and authorization.get('status') == 'COMPLETED_AUTHORIZATION_CLOSED'
    supervisor = read(OUT / 'supervision_status.json', {})
    service = supervisor.get('service') or {}
    wall = [r['step_wall_s'] for r in current[-100:] if r.get('step_wall_s', 0) > 0]
    median_step = statistics.median(wall) if wall else None
    # Lower bound only: excludes data loading, validation, and checkpoint I/O.
    remaining_optimizer_seconds = (2000 - step) * median_step if median_step else None
    report = dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  status='VERIFIED_COMPLETE' if verified else authorization.get('status', 'UNKNOWN'),
                  recovery_id=recovery_id, optimizer_step=step, target_steps=2000,
                  phase=progress.get('phase', supervisor.get('stage')), progress=progress,
                  current_attempt_metric_rows=len(current), committed_checkpoints=valid,
                  baseline=base, best_checkpoint=best, final_full_validation=final,
                  training_complete=complete, supervisor_completion=completion,
                  model_artifact_audit=audit,
                  artifacts_verified=artifacts_verified, verified_complete=verified, checkpoints=saved,
                  validation_history=[validations[s] for s in sorted(validations)],
                  recent_training_loss_mean=statistics.mean(r['loss'] for r in current[-20:]) if current else None,
                  median_step_wall_s=median_step, remaining_optimizer_seconds_lower_bound=remaining_optimizer_seconds,
                  service=service, gpus=supervisor.get('gpus'),
                  failure=read(OUT / 'supervisor_failure.json'), hardware_stop=read(OUT / 'hardware_stop.json'),
                  configuration=read(EXP / 'experiment.json'),
                  limitations=['Offline loss does not establish closed-loop garment task success.',
                               'Best checkpoint uses the fixed 96-frame sampled validation; final full validation uses 1004 frames.',
                               'Final model audit stream-reads every inference parameter on CPU; it does not repeat GPU inference or rescan optimizer moment arrays.',
                               'Hardware remains unrepaired; CPU32-39/NUMA1 and GPU0/2/3 isolation retained.'])
    if base and best:
        report['sampled_validation_loss_reduction_percent'] = 100 * (1 - best['validation_loss'] / base['validation_loss'])
    return report, [trajectory[s] for s in sorted(trajectory)]


def write_report(report, trajectory):
    destination = OUT / 'training_report'
    destination.mkdir(exist_ok=True)
    atomic(destination / 'results.json', json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].plot([r['step'] for r in trajectory], [r['loss'] for r in trajectory], alpha=.3, lw=.7)
    if trajectory:
        axes[0].plot([r['step'] for r in trajectory],
                     [statistics.mean(v['loss'] for v in trajectory[max(0, i-19):i+1]) for i in range(len(trajectory))], lw=1.4)
    axes[0].set(title='Training loss (20-step mean)', xlabel='Optimizer step', ylabel='Loss')
    values = report['validation_history']
    axes[1].plot([r['step'] for r in values], [r['validation_loss'] for r in values], 'o-')
    axes[1].set(title='Fixed sampled validation (96 frames)', xlabel='Optimizer step', ylabel='Loss')
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(destination / 'loss_curve.tmp.png', dpi=160)
    plt.close(fig)
    (destination / 'loss_curve.tmp.png').replace(destination / 'loss_curve.png')
    best = report['best_checkpoint'] or {}
    final = report['final_full_validation'] or {}
    rows = [('状态', report['status']), ('当前阶段', report['phase']),
            ('当前优化步数', f"{report['optimizer_step']} / 2000"),
            ('完整检查点', ', '.join(map(str, report['committed_checkpoints'])) or '无'),
            ('最佳检查点', best.get('step')), ('最佳抽样验证 loss', best.get('validation_loss')),
            ('最终全量验证 loss', final.get('validation_loss')), ('全量验证帧数', final.get('validation_samples')),
            ('最近20步平均训练 loss', report['recent_training_loss_mean']),
            ('模型文件逐块读取核验', report['model_artifact_audit'].get('status', '等待训练完成')),
            ('最终产物核验通过', report['verified_complete'])]
    table = ''.join(f'<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>' for k, v in rows)
    failure = html.escape(json.dumps(report['failure'], ensure_ascii=False, indent=2)) if report['failure'] else '无'
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>UR3 新52条训练结果</title><style>
body{{font:16px/1.65 system-ui,sans-serif;max-width:1100px;margin:35px auto;padding:0 20px;color:#172333}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:8px 14px;border-bottom:1px solid #ddd;text-align:left}}
th{{width:34%}}img{{width:100%}}pre{{white-space:pre-wrap;background:#f3f5f8;padding:12px}}
</style><h1>UR3 新52条 π0.5 全参数训练</h1>
<p>更新时间：{html.escape(report['updated_utc'])} UTC。52条训练、6条独立验证；batch 3，seed 42，学习率 1e-5。</p>
<table>{table}</table><img src="loss_curve.png" alt="训练和抽样验证loss曲线">
<p>最佳检查点按固定96帧抽样验证选择。最终1004帧全量验证使用不同样本范围，单独报告。
离线loss下降不能证明实际传送带任务成功；本轮未增加闭环测试。曲线排除了恢复点之后被丢弃的旧尝试步数。</p>
<p>CPU32–39 / NUMA1；GPU0、2、3；主机内存软80 GiB / 硬96 GiB；禁swap。硬件尚未维修。</p>
<p><a href="results.json">完整指标、模型路径和检查点核验</a> · <a href="../training.log">训练日志</a></p>
<h2>本次失败记录</h2><pre>{failure}</pre></html>'''
    atomic(destination / 'index.html', document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    recovery_id = read(ROOT / 'EXPERIMENT_RECOVERY.json', {}).get('id')
    while True:
        report, trajectory = snapshot()
        if (report['artifacts_verified'] and report['status'] == 'COMPLETED_AUTHORIZATION_CLOSED'
                and not report['model_artifact_audit']):
            write_report(report, trajectory)
            try:
                subprocess.run([sys.executable, str(ROOT / 'code/tools/audit_d65_artifacts.py')], timeout=1800, check=True)
            except (OSError, subprocess.SubprocessError) as error:
                audit_path = OUT / 'training_report/model_artifact_audit.json'
                audit = read(audit_path, {})
                audit.update(status='FAIL', observer_error=repr(error))
                atomic(audit_path, json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
            report, trajectory = snapshot()
        write_report(report, trajectory)
        print(json.dumps({k: report[k] for k in ('updated_utc', 'status', 'optimizer_step', 'phase', 'verified_complete')}), flush=True)
        if not args.watch or report['status'] != 'ACTIVE' or report['recovery_id'] != recovery_id:
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
