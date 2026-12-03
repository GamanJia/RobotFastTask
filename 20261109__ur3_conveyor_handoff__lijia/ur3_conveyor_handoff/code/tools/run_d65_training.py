"""Verify the scoped training environment, then run the requested full fine-tune."""
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
import runpy
import sys

from experiment_guard import check_experiment_access

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/fast_manipulation/pi05_d65_new52_20261112'


def main():
    check_experiment_access(operation='training')
    assert sorted(os.sched_getaffinity(0)) == list(range(32, 40))
    assert json.loads((OUT / 'export_status.json').read_text())['status'] == 'ready_for_training'
    fingerprints = json.loads((OUT / 'launch_fingerprints.json').read_text())
    for name, digest in fingerprints.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, f'Prepared input/code changed: {name}'
    policy = json.loads((ROOT / 'EXPERIMENT_RECOVERY.json').read_text())
    devices = policy['physical_gpus']
    result = dict(boot_id=policy['boot_id'], physical_gpus=devices, cpus=list(range(32, 40)), numa_node=1)
    access = {}
    for gpu in range(4):
        try:
            fd = os.open(f'/dev/nvidia{gpu}', os.O_RDWR)
        except PermissionError:
            access[str(gpu)] = 'denied'
        else:
            os.close(fd); access[str(gpu)] = 'allowed'
    assert access == {str(i): 'allowed' if i in devices else 'denied' for i in range(4)}, access
    region = mmap.mmap(-1, 8*1024*1024, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    for i in range(0, len(region), 4096): region[i] = 19
    address = ctypes.addressof(ctypes.c_char.from_buffer(region))
    placement = next(s for s in Path('/proc/self/numa_maps').read_text().splitlines()
                     if int(s.split()[0], 16) == address)
    assert 'N1=2048' in placement and 'N0=' not in placement, placement
    region.close()
    lib = ctypes.CDLL('libcuda.so.1'); assert lib.cuInit(0) == 0
    count = ctypes.c_int(); assert lib.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value == len(devices)
    pci = []
    for i in range(len(devices)):
        value = ctypes.create_string_buffer(32)
        assert lib.cuDeviceGetPCIBusId(value, 32, i) == 0
        pci.append(value.value.decode().lower())
    expected = {0: '0000:31:00.0', 2: '0000:b1:00.0', 3: '0000:ca:00.0'}
    assert pci == [expected[i] for i in devices], pci
    result.update(device_access=access, allocation_numa_map=placement, pci=pci, status='PASS',
                  limitation='Resource isolation verified; hardware remains unrepaired.')
    (OUT / 'training_isolation_preflight.json').write_text(json.dumps(result, indent=2)+'\n')
    print('TRAINING_ISOLATION_PASS', json.dumps(result), flush=True)
    plan = json.loads((OUT / 'training_plan.json').read_text())
    args = plan['training_command_argv']
    assert args[2] == 'code/policies/train_d_pi05.py'
    sys.path.insert(0, str(ROOT / 'code/policies'))
    sys.argv = args[2:]
    runpy.run_path(str(ROOT / args[2]), run_name='__main__')


if __name__ == '__main__':
    main()
