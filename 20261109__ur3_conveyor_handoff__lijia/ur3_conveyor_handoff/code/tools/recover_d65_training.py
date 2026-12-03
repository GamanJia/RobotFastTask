"""One explicitly authorized resume, preserving failed output and resource guards."""
import datetime
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from supervise_d65_training import FAULT, command, sel

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'runs/fast_manipulation/pi05_d65_new52_20261112'
ATTEMPT = OUT/'attempts/resume250_20261112'
EXPERIMENT = 'full_new52_cov65_s42_lr1e5_bs3_fsdp3'


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    os.chown(path, 1002, 1003)


def numa_memory_budget(meminfo):
    values = {line.split()[2].rstrip(':'): int(line.split()[3]) for line in meminfo.splitlines()}
    free = values['MemFree']
    clean_inactive = max(0, values['Inactive(file)'] - values['Dirty'] - values['Writeback'] - values['Shmem'])
    conservative_available = free + clean_inactive // 2
    assert free >= 96*1024**2, 'NUMA1 free memory cannot immediately contain the 96 GiB cap'
    assert conservative_available >= 128*1024**2, 'NUMA1 lacks conservative 32 GiB headroom'
    return dict(free_kib=free, clean_inactive_file_kib=clean_inactive,
                conservative_available_kib=conservative_available,
                note='Count only half of clean inactive file cache; no cache drop or global memory changes.')


def main():
    global ATTEMPT
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', type=Path, default=ATTEMPT)
    args = parser.parse_args()
    ATTEMPT = args.attempt.resolve()
    assert ATTEMPT.parent == (OUT/'attempts').resolve(), 'Attempt must be directly within this run'
    assert os.geteuid() == 0, 'Run this reviewed launcher using sudo; do not bypass cgroup isolation'
    prepared = json.loads((ATTEMPT/'ready.json').read_text())
    assert prepared['status'] == 'READY' and prepared['cpu_test_passed'] and prepared['supervisor_test_passed']
    old = json.loads((ROOT/'EXPERIMENT_RECOVERY.json').read_text())
    assert old['status'] == 'FAILED_AUTHORIZATION_CLOSED'
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert boot == old['boot_id'] == prepared['boot_id']
    assert not (ATTEMPT/'launched.json').exists(), 'This recovery attempt was already used; no automatic retry'
    for name, digest in prepared['fingerprints'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, f'Prepared input changed: {name}'
    for unit in ['ur3-pi05-d65-train-20261112.service', 'ur3-pi05-d65-monitor-20261112.service']:
        assert command(['systemctl','show',unit,'--property=MainPID','--value']).strip() in ('', '0')
    kernel = command(['journalctl','-k','-b','--since','2026-11-12 08:35:00 UTC','--no-pager','-o','short-iso'])
    bmc = sel()
    assert not FAULT.search(kernel), 'New kernel fault blocks recovery'
    assert bmc.strip() == (OUT/'bmc_before_training.txt').read_text().strip(), 'New BMC event blocks recovery'
    memory_budget = numa_memory_budget(Path('/sys/devices/system/node/node1/meminfo').read_text())
    save(ATTEMPT/'memory_preflight.json', memory_budget)
    checkpoint = OUT/'checkpoints/pi05_ur3_d_full'/EXPERIMENT/'250'
    assert json.loads((checkpoint/'_CHECKPOINT_METADATA').read_text())['commit_timestamp_nsecs']
    for child in ('params', 'train_state'):
        assert (checkpoint/child/'_METADATA').is_file() and (checkpoint/child/'manifest.ocdbt').is_file()
    (ATTEMPT/'kernel_before_resume.log').write_text(kernel)
    (ATTEMPT/'bmc_before_resume.txt').write_text(bmc)
    archive = ATTEMPT/'failed_run'; archive.mkdir(exist_ok=False)
    for name in ('training.log','supervisor.log','kernel_during_training.log','supervision_status.json',
                 'supervisor_failure.json','final_supervisor_status.json','hardware_stop.json',
                 'completion.json','resource_history.jsonl'):
        source = OUT/name
        if source.exists(): source.rename(archive/name)
    for name in ('training_plan.json','launch_fingerprints.json','training_launch.json','training_isolation_preflight.json'):
        if (OUT/name).exists(): shutil.copy2(OUT/name, archive/name)
    shutil.copy2(ROOT/'EXPERIMENT_RECOVERY.json', archive/'EXPERIMENT_RECOVERY.json')
    for p in checkpoint.parent.glob('*.orbax-checkpoint-tmp-*'):
        p.rename(archive/p.name)
    now = datetime.datetime.now(datetime.timezone.utc)
    recovery = dict(old)
    recovery.pop('completed_utc', None)
    recovery.update(id=prepared['recovery_id'], status='ACTIVE',
                    authorized_utc=now.isoformat(), expires_utc=(now+datetime.timedelta(hours=24)).isoformat(),
                    memory_high_gib=80, memory_max_gib=96, resume_step=250,
                    authorization='User explicitly requested 尝试恢复训练 and raising the memory limit after checkpoint500 stalled; this is one manual resume only. Hardware is not repaired.',
                    scope='Resume checkpoint250 once to 2000 steps; GPU0/2/3, CPU32-39, NUMA1, memory high80GiB/max96GiB, no swap. Probe checkpoint260. Stop on new hardware faults or no phase progress; no automatic retry.')
    if prepared.get('manual_software_correction'):
        recovery['manual_software_correction'] = prepared['manual_software_correction']
    plan = json.loads((OUT/'training_plan.json').read_text())
    argv = plan['training_command_argv']
    if '--initial-validation-cache' in argv:
        index = argv.index('--initial-validation-cache'); del argv[index:index+2]
    for flag in ('--resume', '--bounded-checkpoint-io'):
        if flag not in argv: argv.append(flag)
    for flag, value in (('--resume-step', '250'), ('--checkpoint-probe-step', '260')):
        if flag in argv: argv[argv.index(flag)+1] = value
        else: argv += [flag, value]
    plan.update(status='RESUME_QUEUED', training_command_argv=argv, authorization=recovery,
                initialization='Resume committed checkpoint250 including optimizer; deterministic loader cursor replay',
                resume_attempt=str(ATTEMPT), resume_step=250, checkpoint_probe_step=260)
    plan['proposed_training_isolation'].update(memory_high_gib=80, memory_max_gib=96)
    save(ROOT/'EXPERIMENT_RECOVERY.json', recovery)
    save(OUT/'training_plan.json', plan)
    save(OUT/'launch_fingerprints.json', prepared['fingerprints'])
    save(ATTEMPT/'launched.json', dict(utc=now.isoformat(), authorization=recovery, command=argv))
    try:
        subprocess.run(['/usr/bin/python3',str(ROOT/'code/tools/launch_d65_monitor.py')], check=True)
    except BaseException:
        recovery['status'] = 'FAILED_AUTHORIZATION_CLOSED'
        save(ROOT/'EXPERIMENT_RECOVERY.json', recovery)
        raise
    print('RECOVERY_MONITOR_STARTED', recovery['id'], flush=True)


if __name__ == '__main__':
    main()
