"""Exec one authorized evaluation command with process-local CPU/memory placement."""

import ctypes
import datetime
import json
import os
from pathlib import Path
import sys


def verify_cgroup_constraints(group, cpus, node, memory_max_gib=64):
    def expand(value):
        result = set()
        for item in value.strip().split(","):
            start, separator, end = item.partition("-")
            result.update(range(int(start), int(end) + 1) if separator else [int(start)])
        return result

    effective_cpus = expand((group / "cpuset.cpus.effective").read_text())
    effective_nodes = expand((group / "cpuset.mems.effective").read_text())
    if effective_cpus != set(cpus) or effective_nodes != {node}:
        raise RuntimeError("OS cgroup CPU/memory exclusion is missing or differs from the reviewed plan")
    if (group / "memory.swap.max").read_text().strip() != "0":
        raise RuntimeError("Experiment cgroup must prohibit swap")
    maximum = (group / "memory.max").read_text().strip()
    if type(memory_max_gib) is not int or memory_max_gib not in (64, 96):
        raise RuntimeError("Unsupported scoped experiment memory budget")
    if maximum == "max" or int(maximum) > memory_max_gib * 1024**3:
        raise RuntimeError(f"Experiment cgroup memory limit exceeds authorized {memory_max_gib} GiB")


def select_resources(policy, available, topology, boot_id):
    if policy.get("allowed_physical_gpus") not in ([2, 3], [0, 2, 3]):
        raise RuntimeError("Unsupported GPU authorization; GPU1 is always excluded")
    if not policy.get("validation_evidence") or policy.get("validated_boot_id") != boot_id:
        raise RuntimeError("Hardware isolation has not been verified for this boot")
    nodes = policy.get("validated_numa_nodes", [])
    if not nodes or any(node in policy["excluded_numa_nodes"] for node in nodes):
        raise RuntimeError("No permitted, verified NUMA domain is available")
    count = policy["cpu_count_limit"]
    for node in nodes:
        cpus = [cpu for cpu in sorted(available)
                if topology[cpu]["node"] == node
                and topology[cpu]["socket"] not in policy["excluded_cpu_sockets"]][:count]
        if len(cpus) == count:
            return cpus, node
    raise RuntimeError("Insufficient CPUs in the verified hardware domain")


def main():
    from experiment_guard import check_experiment_access
    check_experiment_access()
    if len(sys.argv) < 2:
        raise SystemExit("Provide an explicit command; this launcher never retries.")
    root = Path(__file__).resolve().parents[2]
    policy = json.loads((root / "EXPERIMENT_HARDWARE_POLICY.json").read_text())
    evidence = policy.get("validation_evidence")
    if not evidence or not (root / evidence).is_file():
        raise RuntimeError("Documented hardware isolation/repair evidence is missing")
    available = sorted(os.sched_getaffinity(0))
    topology = {}
    for cpu in available:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        nodes = list(path.glob("node[0-9]*"))
        if len(nodes) != 1:
            raise RuntimeError(f"Ambiguous NUMA mapping for CPU {cpu}")
        topology[cpu] = {"socket": int((path / "topology/physical_package_id").read_text()),
                         "node": int(nodes[0].name[4:])}
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    cpus, node = select_resources(policy, available, topology, boot_id)
    relative = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
    group = Path("/sys/fs/cgroup") / relative.lstrip("/")
    plan = json.loads((root / 'EXPERIMENT_RECOVERY.json').read_text())
    verify_cgroup_constraints(group, cpus, node, plan.get('memory_max_gib', 64))
    if not 0 <= node < 64:
        raise RuntimeError("NUMA node is outside the supported mask range")
    os.sched_setaffinity(0, cpus)
    numa = ctypes.CDLL("libnuma.so.1", use_errno=True)
    mask = ctypes.c_ulong(1 << node)
    if numa.set_mempolicy(2, ctypes.byref(mask), 64) != 0:
        raise OSError(ctypes.get_errno(), "Cannot bind allocations to the verified NUMA domain")
    mode, actual_mask = ctypes.c_int(), ctypes.c_ulong()
    if numa.get_mempolicy(ctypes.byref(mode), ctypes.byref(actual_mask), 64, None, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot verify process memory policy")
    if mode.value != 2 or actual_mask.value != mask.value:
        raise RuntimeError("Memory placement verification failed")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[key] = "2"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    plan = json.loads((root / 'EXPERIMENT_RECOVERY.json').read_text())
    assert plan['physical_gpus'] and set(plan['physical_gpus']) <= set(policy['allowed_physical_gpus'])
    os.environ["CUDA_VISIBLE_DEVICES"] = ','.join(plan['gpu_uuids'][str(i)] for i in plan['physical_gpus'])
    print(json.dumps({"stage": "controlled_exec", "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      "pid": os.getpid(), "cpus": cpus, "memory_policy": "MPOL_BIND", "memory_node": node,
                      "allowed_physical_gpus": plan['physical_gpus'], "command": sys.argv[1:],
                      "note": "Process-local mitigation, not evidence of a hardware repair."}), flush=True)
    os.execvpe(sys.argv[1], sys.argv[1:], os.environ)


if __name__ == "__main__":
    main()
