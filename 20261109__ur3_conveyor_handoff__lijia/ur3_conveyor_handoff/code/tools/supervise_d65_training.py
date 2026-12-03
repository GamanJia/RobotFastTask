"""Monitor the authorized training queue and its one-shot isolated service."""
import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/fast_manipulation/pi05_d65_new52_20261112'
FAULT = re.compile(r'\[Hardware Error\]|uncorrectable|fatal machine check|machine check exception|soft lockup|softlockup|hard lockup|hardlockup|kernel panic|blocked for more than|NVRM: Xid', re.I)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(name, value):
    target = OUT / name
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    os.chown(temporary, 1002, 1003)
    temporary.replace(target)


def command(args, **kwargs):
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=20, **kwargs).stdout


def sel():
    base = ROOT / 'env/diagnostics/ipmitool/usr'
    return command([str(base / 'bin/ipmitool'), '-I', 'open', 'sel', 'elist', 'last', '8'],
                   env=dict(os.environ, LD_LIBRARY_PATH=str(base / 'lib/x86_64-linux-gnu')))


def gpu_status():
    raw = command(['nvidia-smi', '-i', '0,2,3', '--query-gpu=index,uuid,memory.free,temperature.gpu', '--format=csv,noheader,nounits'])
    rows = []
    for line in raw.splitlines():
        index, uuid, free, temperature = map(str.strip, line.split(','))
        rows.append(dict(index=int(index), uuid=uuid, free_mib=int(free), temperature=int(temperature)))
    assert [r['index'] for r in rows] == [0, 2, 3]
    return rows


def checkpoint_file_marker(checkpoint_path, step):
    """Sample files that Orbax may rename or remove while committing."""
    size = newest = 0
    for directory in checkpoint_path.parent.glob(checkpoint_path.name + '*'):
        for root, _, files in os.walk(directory):
            for name in files:
                try:
                    stat = (Path(root) / name).stat()
                except FileNotFoundError:
                    continue
                size += stat.st_size
                newest = max(newest, stat.st_mtime_ns)
    return step, size, newest


def launch(plan):
    maximum = plan.get('memory_max_gib', 64)
    high = plan.get('memory_high_gib', 56)
    assert (maximum, high) in ((64, 56), (96, 80)), 'Unreviewed memory budget'
    cmd = ['systemd-run', '--quiet', '--unit='+plan['unit'], '--uid=llj', '--gid=llj', '--working-directory='+str(ROOT)]
    props = ['AllowedCPUs=32-39', 'AllowedMemoryNodes=1', 'NUMAPolicy=bind', 'NUMAMask=1', 'CPUAffinity=32-39',
             f'MemoryMax={maximum}G', f'MemoryHigh={high}G', 'MemorySwapMax=0', 'TasksMax=512', 'CPUQuota=800%',
             'RuntimeMaxSec=18h', 'Restart=no', 'KillMode=control-group', 'TimeoutStopSec=20', 'RemainAfterExit=yes',
             'BindsTo=ur3-pi05-d65-monitor-20261112.service', 'After=ur3-pi05-d65-monitor-20261112.service',
             'DevicePolicy=closed', 'StandardOutput=append:'+str(OUT/'training.log'),
             'StandardError=append:'+str(OUT/'training.log')]
    for device in ['/dev/nvidia0', '/dev/nvidia2', '/dev/nvidia3', '/dev/nvidiactl', '/dev/nvidia-uvm', '/dev/nvidia-uvm-tools']:
        assert Path(device).exists(), device
        props.append('DeviceAllow='+device+' rw')
    for prop in props: cmd.append('--property='+prop)
    env = dict(UR3_RECOVERY_ID=plan['id'], UR3_GPU2_UUID=plan['gpu_uuids']['2'], UR3_GPU3_UUID=plan['gpu_uuids']['3'],
        CUDA_VISIBLE_DEVICES=','.join(plan['gpu_uuids'][str(i)] for i in plan['physical_gpus']), CUDA_DEVICE_ORDER='PCI_BUS_ID',
        JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='true', XLA_PYTHON_CLIENT_MEM_FRACTION='0.85',
        OPENPI_DATA_HOME=str(ROOT/'.cache/openpi'), HF_LEROBOT_HOME=str(ROOT/'data/lerobot/openpi_loader_views'),
        JAX_COMPILATION_CACHE_DIR=str(ROOT/'.cache/jax_pi05_full'), PYTHONNOUSERSITE='1',
        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
        http_proxy='http://10.242.0.218:7897', https_proxy='http://10.242.0.218:7897')
    for key, value in env.items(): cmd.append('--setenv='+key+'='+value)
    python = str(ROOT/'.venvs/pi05_train/bin/python')
    cmd += [python, '-u', str(ROOT/'code/tools/run_pi05_controlled.py'), python, '-u', str(ROOT/'code/tools/run_d65_training.py')]
    save('training_launch.json', dict(utc=utc(), command=cmd, authorization=plan))
    command(cmd)


def main():
    assert os.geteuid() == 0
    plan = json.loads((ROOT/'EXPERIMENT_RECOVERY.json').read_text())
    assert plan['status'] == 'ACTIVE' and plan['operations'] == ['training']
    assert plan['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    baseline = sel()
    assert baseline.strip() == (OUT/'bmc_before_training.txt').read_text().strip(), 'BMC changed after preflight'
    kernel = command(['journalctl', '-k', '-b', '--since', '2026-11-12 08:35:00 UTC', '--no-pager', '-o', 'short-iso'])
    assert not FAULT.search(kernel), 'New kernel fault before launch'
    kernel_log_path = OUT/'kernel_during_training.log'
    kernel_stream = kernel_log_path.open('w'); os.chown(kernel_log_path, 1002, 1003)
    journal = subprocess.Popen(['journalctl', '-k', '-b', '-f', '-n', '0', '--no-pager', '-o', 'short-iso'], stdout=kernel_stream, stderr=subprocess.STDOUT)
    started = False; offset = 0; next_checks = 0; free_checks = 0; launched_at = None
    result = 'FAILED'
    next_resource_sample = 0
    checkpoint_marker = None
    checkpoint_activity = 0
    try:
        while True:
            if journal.poll() is not None: raise RuntimeError('Kernel monitor stopped')
            if datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime.fromisoformat(plan['expires_utc']):
                raise RuntimeError('Training authorization expired; no automatic extension')
            with kernel_log_path.open() as f:
                f.seek(offset); new = f.read(); offset = f.tell()
            if FAULT.search(new):
                save('hardware_stop.json', dict(utc=utc(), new_kernel_log=new))
                raise RuntimeError('New kernel hardware/lockup error')
            now = time.monotonic()
            if now >= next_checks:
                current = sel()
                if current.strip() != baseline.strip():
                    save('hardware_stop.json', dict(utc=utc(), previous=baseline, current=current))
                    raise RuntimeError('New BMC event')
                gpus = gpu_status()
                for gpu in gpus: assert gpu['uuid'] == plan['gpu_uuids'][str(gpu['index'])]
                if any(gpu['temperature'] >= 80 for gpu in gpus): raise RuntimeError('GPU temperature reached 80C')
                if not started:
                    export = json.loads((OUT/'export_status.json').read_text())
                    if export['status'] == 'failed': raise RuntimeError('Dataset preparation failed')
                    ready = export['status'] == 'ready_for_training'
                    enough = all(gpu['free_mib'] >= 41000 for gpu in gpus)
                    free_checks = free_checks+1 if ready and enough else 0
                    stage = 'WAITING_GPU_MEMORY' if ready else 'WAITING_DATASET'
                    save('supervision_status.json', dict(utc=utc(), stage=stage, gpus=gpus, required_free_mib=41000,
                        consecutive_free_checks=free_checks, training_started=False, other_collection_untouched=True))
                    if free_checks >= 2:
                        launch(plan); started = True; launched_at = time.time()
                        print('TRAINING_SERVICE_STARTED', plan['unit'], flush=True)
                next_checks = now+30
            if started:
                raw = command(['systemctl', 'show', plan['unit'], '--property=ActiveState,SubState,ExecMainStatus,Result,MainPID,MemoryCurrent,TasksCurrent'])
                state = dict(s.split('=', 1) for s in raw.splitlines() if '=' in s)
                metrics_path = OUT/'experiments/full_new52_cov65_s42_lr1e5_bs3_fsdp3/status.json'
                metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
                progress_path = metrics_path.with_name('progress.json')
                progress = json.loads(progress_path.read_text()) if progress_path.exists() else None
                if progress and (progress.get('recovery_id') != plan['id'] or
                                 str(progress.get('pid')) != state.get('MainPID')):
                    progress = None
                save('supervision_status.json', dict(utc=utc(), stage='TRAINING', training_started=True, service=state,
                                                     gpus=gpus, latest_training_metrics=metrics, progress=progress))
                if time.monotonic() >= next_resource_sample:
                    group = Path('/sys/fs/cgroup/system.slice') / plan['unit']
                    resource = dict(utc=utc(), service=state, progress=progress)
                    for name in ('memory.current', 'memory.peak', 'memory.events', 'memory.stat', 'memory.pressure', 'io.stat'):
                        p = group / name
                        if p.exists(): resource[name] = p.read_text().strip()
                    proc = Path('/proc') / state.get('MainPID', '0')
                    for name in ('status', 'smaps_rollup', 'io', 'wchan'):
                        try: resource['proc_' + name] = (proc / name).read_text()
                        except (FileNotFoundError, ProcessLookupError, PermissionError): pass
                    with (OUT / 'resource_history.jsonl').open('a') as resource_stream:
                        resource_stream.write(json.dumps(resource) + '\n')
                    os.chown(OUT / 'resource_history.jsonl', 1002, 1003)
                    next_resource_sample = time.monotonic() + 30
                if state.get('SubState') in ('exited','dead','failed') or state.get('ActiveState') in ('failed','inactive'):
                    if state.get('ExecMainStatus') != '0' or state.get('Result') != 'success':
                        raise RuntimeError('Training process failed; no automatic retry: '+str(state))
                    complete = OUT/'experiments/full_new52_cov65_s42_lr1e5_bs3_fsdp3/training_complete.json'
                    assert complete.exists() and json.loads(complete.read_text())['step'] == 2000
                    result = 'COMPLETE'
                    save('completion.json', dict(utc=utc(), status=result, service=state, training_result=json.loads(complete.read_text())))
                    print('TRAINING_COMPLETE', flush=True)
                    break
                # Old metrics from a previous PID must not expire a fresh resume.
                last_progress = max(launched_at, progress['time_unix'] if progress else launched_at)
                phase = progress.get('phase') if progress else 'initializing'
                if phase == 'checkpoint_save':
                    checkpoint_path = Path(progress['checkpoint'])
                    marker = checkpoint_file_marker(checkpoint_path, progress['step'])
                    if marker != checkpoint_marker:
                        checkpoint_marker = marker
                        checkpoint_activity = time.time()
                    last_progress = max(last_progress, checkpoint_activity)
                timeout = 45*60 if phase in ('initializing', 'restoring_checkpoint', 'compiling') else 10*60
                if time.time() - last_progress > timeout:
                    raise RuntimeError(f'No {phase} progress for {timeout // 60} minutes; stopping own service')
            time.sleep(5)
    except BaseException as exc:
        if started:
            try:
                raw_pid = command(['systemctl', 'show', plan['unit'], '--property=MainPID', '--value']).strip()
                progress_path = OUT / 'experiments/full_new52_cov65_s42_lr1e5_bs3_fsdp3/progress.json'
                p = json.loads(progress_path.read_text()) if progress_path.exists() else {}
                if p.get('recovery_id') == plan['id'] and str(p.get('pid')) == raw_pid and int(raw_pid) > 1:
                    os.kill(int(raw_pid), signal.SIGUSR1)
                    time.sleep(1)
            except (OSError, ValueError, subprocess.SubprocessError): pass
        save('supervisor_failure.json', dict(utc=utc(), error=repr(exc), training_started=started))
        raise
    finally:
        if started:
            subprocess.run(['systemctl','stop',plan['unit']], check=False, timeout=30)
        journal.terminate(); journal.wait(timeout=5); kernel_stream.close()
        save('final_supervisor_status.json', dict(utc=utc(), result=result, training_started=started))
        current_plan = json.loads((ROOT/'EXPERIMENT_RECOVERY.json').read_text())
        if current_plan['id'] == plan['id']:
            current_plan.update(status='COMPLETED_AUTHORIZATION_CLOSED' if result == 'COMPLETE' else 'FAILED_AUTHORIZATION_CLOSED', completed_utc=utc())
            (ROOT/'EXPERIMENT_RECOVERY.json').write_text(json.dumps(current_plan,indent=2)+'\n')
            os.chown(ROOT/'EXPERIMENT_RECOVERY.json',1002,1003)


if __name__ == '__main__':
    main()
