"""Keep the incident pause, with a boot- and cgroup-scoped evaluation exception."""
import ctypes
import datetime
import json
import os
from pathlib import Path


def training_gpu_selection(plan, requested, device_count):
    permitted=plan['physical_gpus']
    selected=permitted if requested is None else requested
    if plan.get('platform') == 'remote_10.242.6.9':
        from remote_experiment_guard import validate_remote_plan
        validate_remote_plan(plan)
        valid_permitted = permitted == [1,2]
    else:
        valid_permitted = permitted in ([2,3],[0,2,3])
    if not valid_permitted or len(selected)!=device_count or len(set(selected))!=device_count:
        raise ValueError('Invalid training GPU count or duplicate selection')
    if selected!=[index for index in permitted if index in selected]:
        raise ValueError('Training GPUs must be an ordered subset of the scoped authorization')
    return ','.join(plan['gpu_uuids'][str(index)] for index in selected)


def check_experiment_access(operation=None):
    root = Path(__file__).resolve().parents[2]
    if (root / 'REMOTE_EXPERIMENT_SCOPE.json').exists():
        from remote_experiment_guard import check_remote_access
        check_remote_access(root, operation)
        return
    if not (root / "EXPERIMENTS_PAUSED.json").exists():
        return
    path = root / "EXPERIMENT_RECOVERY.json"
    if not path.exists() or not os.environ.get("UR3_RECOVERY_ID"):
        raise SystemExit("Experiment blocked after host hardware fault; no scoped recovery authorization.")
    plan = json.loads(path.read_text())
    if plan.get("status", "ACTIVE") != "ACTIVE":
        raise SystemExit("Recovery authorization is not active")
    if operation is not None and operation not in plan.get("operations", ["evaluation"]):
        raise SystemExit(f"Recovery authorization does not permit {operation}")
    if os.environ["UR3_RECOVERY_ID"] != plan["id"]:
        raise SystemExit("Recovery authorization mismatch")
    if Path("/proc/sys/kernel/random/boot_id").read_text().strip() != plan["boot_id"]:
        raise SystemExit("Recovery authorization expired on reboot")
    if datetime.datetime.now(datetime.timezone.utc) >= datetime.datetime.fromisoformat(plan["expires_utc"]):
        raise SystemExit("Recovery authorization expired")
    relative = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
    if relative != "/system.slice/" + plan["unit"]:
        raise SystemExit("Recovery is limited to its reviewed systemd service")
    from run_pi05_controlled import verify_cgroup_constraints
    verify_cgroup_constraints(Path("/sys/fs/cgroup") / relative.lstrip("/"), plan["cpus"], 1,
                              plan.get("memory_max_gib", 64))
    if not set(os.sched_getaffinity(0)) <= set(plan["cpus"]):
        raise SystemExit("CPU affinity escaped the permitted domain")
    mode, mask = ctypes.c_int(), ctypes.c_ulong()
    numa = ctypes.CDLL("libnuma.so.1", use_errno=True)
    if numa.get_mempolicy(ctypes.byref(mode), ctypes.byref(mask), 64, None, 0) != 0 or (mode.value, mask.value) != (2, 2):
        raise SystemExit("NUMA1 memory binding is missing")
    uuids = plan["gpu_uuids"]
    permitted = plan['physical_gpus']
    if permitted not in ([2, 3], [0, 2, 3]):
        raise SystemExit('Invalid GPU authorization; GPU1 is always excluded')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    import itertools
    valid = ['', *[','.join(uuids[str(i)] for i in subset)
                   for count in range(1, len(permitted)+1)
                   for subset in itertools.combinations(permitted, count)]]
    if visible not in valid:
        raise SystemExit('GPU selection differs from scoped authorization')


if __name__ == "__main__":
    check_experiment_access()
