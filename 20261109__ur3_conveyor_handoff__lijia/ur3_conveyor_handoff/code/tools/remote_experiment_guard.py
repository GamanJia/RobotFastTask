"""Separate boot/cgroup scope for the user's two-GPU remote resource grant."""
import ctypes
import datetime
import itertools
import json
import os
from pathlib import Path
import socket


def validate_remote_plan(plan):
    if plan.get('platform') != 'remote_10.242.6.9':
        raise ValueError('Unknown remote resource platform')
    if plan.get('physical_gpus') != [1, 2] or len(plan.get('gpu_uuids', {})) != 2:
        raise ValueError('Remote scope permits exactly the selected two GPUs1/2')
    if plan.get('numa_node') != 0 or plan.get('cpus') != list(range(16)):
        raise ValueError('Unexpected remote CPU/NUMA placement')
    if plan.get('memory_max_gib') != 96:
        raise ValueError('Unexpected remote memory limit')


def check_remote_access(root, operation):
    plan = json.loads((root / 'REMOTE_EXPERIMENT_SCOPE.json').read_text())
    validate_remote_plan(plan)
    if plan.get('status') != 'ACTIVE' or os.environ.get('UR3_RECOVERY_ID') != plan['id']:
        raise SystemExit('Remote experiment authorization is not active')
    if socket.gethostname() != plan['hostname']:
        raise SystemExit('Remote scope belongs to a different host')
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != plan['boot_id']:
        raise SystemExit('Remote scope expired after reboot')
    if datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime.fromisoformat(plan['expires_utc']):
        raise SystemExit('Remote experiment authorization expired')
    if operation is not None and operation not in plan['operations']:
        raise SystemExit('Operation is outside the remote experiment scope')
    relative = Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]
    if relative != '/system.slice/' + plan['unit']:
        raise SystemExit('Remote workload must use its reviewed system service')
    group = Path('/sys/fs/cgroup') / relative.lstrip('/')
    if (group / 'cpuset.cpus.effective').read_text().strip() != '0-15':
        raise SystemExit('Remote CPU cgroup differs from plan')
    if (group / 'cpuset.mems.effective').read_text().strip() != '0':
        raise SystemExit('Remote NUMA cgroup differs from plan')
    if int((group / 'memory.max').read_text()) > 96 * 1024 ** 3:
        raise SystemExit('Remote memory budget exceeded')
    if (group / 'memory.swap.max').read_text().strip() != '0':
        raise SystemExit('Remote experiment must prohibit swap')
    if not set(os.sched_getaffinity(0)) <= set(plan['cpus']):
        raise SystemExit('Remote CPU affinity escaped plan')
    mode, mask = ctypes.c_int(), ctypes.c_ulong()
    numa = ctypes.CDLL('libnuma.so.1', use_errno=True)
    if numa.get_mempolicy(ctypes.byref(mode), ctypes.byref(mask), 64, None, 0) != 0 or (mode.value, mask.value) != (2, 1):
        raise SystemExit('Remote NUMA0 memory binding is missing')
    expected = plan['gpu_uuids']
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    allowed = ['', *[','.join(expected[str(i)] for i in subset)
                    for count in [1, 2] for subset in itertools.combinations([1, 2], count)]]
    if visible not in allowed:
        raise SystemExit('Remote CUDA visibility is outside the two-card scope')


def main():
    import sys
    root = Path(__file__).resolve().parents[2]
    plan = json.loads((root / 'REMOTE_EXPERIMENT_SCOPE.json').read_text())
    validate_remote_plan(plan)
    os.sched_setaffinity(0, plan['cpus'])
    mask = ctypes.c_ulong(1)
    if ctypes.CDLL('libnuma.so.1').set_mempolicy(2, ctypes.byref(mask), 64) != 0:
        raise RuntimeError('Cannot apply remote NUMA0 memory binding')
    check_remote_access(root, None)
    devices = {}
    for index in range(5):
        try:
            fd = os.open(f'/dev/nvidia{index}', os.O_RDWR)
        except PermissionError:
            devices[index] = False
        else:
            os.close(fd)
            devices[index] = True
    if devices != {i: i in (1, 2) for i in range(5)}:
        raise RuntimeError('Device cgroup does not enforce the two-card restriction', devices)
    (Path(os.environ['UR3_REMOTE_RUN_DIR']) / 'runtime_constraints.json').write_text(json.dumps(
        dict(status='PASS', device_access=devices, cpus=plan['cpus'], numa_node=0,
             memory_max_gib=96, swap_disabled=True), indent=2) + '\n')
    if len(sys.argv) < 2:
        raise SystemExit('Provide one explicit reviewed remote workload')
    os.execvpe(sys.argv[1], sys.argv[1:], os.environ)


if __name__ == '__main__':
    main()
