"""One authorized video run, with hardware monitoring and no automatic retry."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from supervise_d65_training import FAULT, command, sel

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'runs/fast_manipulation/pi05_d65_new52_20261112'
OUT = RUN / 'visualization_20261113'
UNIT = 'ur3-d65-video-20261113.service'
MONITOR = 'ur3-d65-video-monitor-20261113.service'


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.chown(temporary, 1002, 1003)
    temporary.replace(path)


def state():
    raw = command(['systemctl', 'show', UNIT,
                   '--property=MainPID,Result,ExecMainStatus,ActiveState,SubState,ControlGroup,MemoryCurrent'])
    return dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)


def preflight():
    proposal = json.loads((OUT / 'proposed_protocol.json').read_text())
    assert proposal['status'] == 'USER_CONFIRMED', 'Explicit reviewed-plan confirmation is required'
    assert not (OUT / 'launch.json').exists(), 'One-shot run already used; inspect instead of retrying'
    old = json.loads((ROOT / 'EXPERIMENT_RECOVERY.json').read_text())
    assert old['status'] == 'COMPLETED_AUTHORIZATION_CLOSED'
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert boot == old['boot_id']
    kernel = command(['journalctl', '-k', '-b', '--since', '2026-11-12 23:23:00 UTC', '--no-pager', '-o', 'short-iso'])
    baseline = sel()
    assert not FAULT.search(kernel), 'New hardware fault blocks model load'
    assert baseline.strip() == (RUN / 'bmc_before_training.txt').read_text().strip(), 'BMC changed'
    for name, digest in proposal['source_sha256'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    assert hashlib.sha256((OUT / '_source/e15_env.py').read_bytes()).hexdigest() == proposal['environment_snapshot_sha256']
    model = json.loads((RUN / 'training_report/model_artifact_audit.json').read_text())
    assert model['status'] == 'PASS' and model['models'][0]['checkpoint'] == proposal['model']['checkpoint']
    for unit in (UNIT,):
        assert command(['systemctl', 'show', unit, '--property=MainPID', '--value']).strip() in ('', '0')
    gpu = command(['nvidia-smi', '-i', '2,3', '--query-gpu=index,uuid,memory.free,temperature.gpu', '--format=csv,noheader,nounits'])
    for row in gpu.splitlines():
        index, uuid, free, temperature = map(str.strip, row.split(','))
        assert uuid == old['gpu_uuids'][index] and int(free) > 34000 and int(temperature) < 70
    topology = {}
    for cpu in range(32, 40):
        p = Path(f'/sys/devices/system/cpu/cpu{cpu}')
        assert (p / 'node1').exists() and (p / 'topology/physical_package_id').read_text().strip() == '1'
        topology[str(cpu)] = 1
    save(OUT / 'preflight.json', dict(status='PASS', boot_id=boot, kernel=kernel, bmc=baseline, gpus=gpu, topology=topology,
                                    utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    return proposal, old, baseline


def launch_monitor():
    preflight()
    assert command(['systemctl', 'show', MONITOR, '--property=MainPID', '--value']).strip() in ('', '0')
    args = ['systemd-run', '--quiet', '--unit=' + MONITOR, '--working-directory=' + str(ROOT)]
    for prop in ['AllowedCPUs=32-33', 'CPUAffinity=32-33', 'AllowedMemoryNodes=1', 'NUMAPolicy=bind', 'NUMAMask=1',
                 'MemoryMax=512M', 'MemorySwapMax=0', 'TasksMax=64', 'Restart=no', 'RuntimeMaxSec=8h',
                 'StandardOutput=append:' + str(OUT / 'supervisor.log'), 'StandardError=append:' + str(OUT / 'supervisor.log')]:
        args += ['--property=' + prop]
    args += ['/usr/bin/python3', '-u', str(Path(__file__).resolve())]
    subprocess.run(args, check=True, timeout=30)
    print('VIDEO_MONITOR_STARTED', flush=True)


def main():
    assert os.geteuid() == 0
    if '--launch' in sys.argv:
        return launch_monitor()
    proposal, old, baseline = preflight()
    now = datetime.datetime.now(datetime.timezone.utc)
    plan = dict(id='numa1-d65-video-20261113', unit=UNIT, boot_id=old['boot_id'], cpus=list(range(32, 40)),
                physical_gpus=[2, 3], gpu_uuids={i: old['gpu_uuids'][i] for i in ('2', '3')},
                status='ACTIVE', operations=['evaluation'], authorized_utc=now.isoformat(),
                expires_utc=(now + datetime.timedelta(hours=8)).isoformat(),
                authorization='User explicitly confirmed the reviewed six-case new52 step2000 video plan.',
                hardware_repaired=False, memory_high_gib=56, memory_max_gib=64,
                scope=str(OUT / 'proposed_protocol.json'), preflight=str(OUT / 'preflight.json'))
    save(OUT / 'previous_training_authorization.json', old)
    save(ROOT / 'EXPERIMENT_RECOVERY.json', plan)
    args = ['systemd-run', '--quiet', '--unit=' + UNIT, '--uid=llj', '--gid=llj', '--working-directory=' + str(ROOT)]
    props = ['AllowedCPUs=32-39', 'CPUAffinity=32-39', 'AllowedMemoryNodes=1', 'NUMAPolicy=bind', 'NUMAMask=1',
             'MemoryHigh=56G', 'MemoryMax=64G', 'MemorySwapMax=0', 'TasksMax=1024', 'CPUQuota=800%',
             'RuntimeMaxSec=7h', 'Restart=no', 'KillMode=control-group', 'TimeoutStopSec=20', 'RemainAfterExit=yes',
             'DevicePolicy=closed', 'StandardOutput=append:' + str(OUT / 'recording.log'),
             'StandardError=append:' + str(OUT / 'recording.log')]
    for name in ['nvidia2', 'nvidia3', 'nvidiactl', 'nvidia-uvm', 'nvidia-uvm-tools', 'nvidia-modeset',
                 'dri/renderD130', 'dri/renderD131', 'dri/card2', 'dri/card3']:
        p = Path('/dev') / name
        if p.exists():
            props += ['DeviceAllow=' + str(p) + ' rw']
    args += ['--property=' + p for p in props]
    env = dict(proposal['recording_environment'], UR3_RECOVERY_ID=plan['id'],
               CUDA_VISIBLE_DEVICES=','.join(plan['gpu_uuids'].values()), CUDA_DEVICE_ORDER='PCI_BUS_ID',
               PYTHONNOUSERSITE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    args += ['--setenv=' + k + '=' + v for k, v in env.items()]
    args += [str(ROOT / '.venvs/pi05_train/bin/python'), '-u', str(ROOT / 'code/tools/run_pi05_controlled.py')]
    args += proposal['recording_command']
    kernel_stream = (OUT / 'kernel_during_video.log').open('w')
    journal = subprocess.Popen(['journalctl', '-k', '-b', '-f', '-n', '0', '--no-pager', '-o', 'short-iso'],
                               stdout=kernel_stream, stderr=subprocess.STDOUT)
    successful = False
    launched = False
    try:
        save(OUT / 'launch.json', dict(command=args, authorization=plan))
        subprocess.run(args, check=True, timeout=30)
        launched = True
        offset = 0
        next_health = 0
        while True:
            if journal.poll() is not None:
                raise RuntimeError('Kernel monitor exited')
            with (OUT / 'kernel_during_video.log').open() as stream:
                stream.seek(offset)
                new = stream.read()
                offset = stream.tell()
            if FAULT.search(new):
                save(OUT / 'hardware_stop.json', dict(kernel=new))
                raise RuntimeError('New kernel fault')
            if time.monotonic() >= next_health:
                if sel().strip() != baseline.strip():
                    save(OUT / 'hardware_stop.json', dict(bmc=sel()))
                    raise RuntimeError('BMC changed')
                temps = command(['nvidia-smi', '-i', '2,3', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'])
                assert all(int(v) < 80 for v in temps.split()), 'GPU overtemperature'
                next_health = time.monotonic() + 30
            status = state()
            status['utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            group = status.get('ControlGroup')
            if group and (Path('/sys/fs/cgroup' + group) / 'memory.events').exists():
                status['memory_events'] = (Path('/sys/fs/cgroup' + group) / 'memory.events').read_text()
            save(OUT / 'service_status.json', status)
            if status.get('SubState') in ('exited', 'dead', 'failed') or status.get('ActiveState') in ('inactive', 'failed'):
                assert status['Result'] == 'success' and status['ExecMainStatus'] == '0', status
                successful = True
                save(OUT / 'completion.json', dict(status='COMPLETE', service=status))
                break
            time.sleep(5)
    except BaseException as error:
        save(OUT / 'failure.json', dict(error=repr(error), utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        raise
    finally:
        if launched:
            subprocess.run(['systemctl', 'stop', UNIT], check=False, timeout=30)
        journal.terminate()
        journal.wait(timeout=10)
        kernel_stream.close()
        plan.update(status='COMPLETED_AUTHORIZATION_CLOSED' if successful else 'FAILED_AUTHORIZATION_CLOSED',
                    completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        save(ROOT / 'EXPERIMENT_RECOVERY.json', plan)
        save(OUT / 'final_authorization.json', plan)
        for name in ('kernel_during_video.log', 'recording.log', 'supervisor.log'):
            if (OUT / name).exists():
                os.chown(OUT / name, 1002, 1003)


if __name__ == '__main__':
    main()
