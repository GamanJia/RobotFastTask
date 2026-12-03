"""Small CPU-only placement and checkpoint-I/O check; never loads a model."""

import collections
import ctypes
import datetime
import json
import mmap
import os
from pathlib import Path
import tempfile


def main():
    root = Path(__file__).resolve().parents[2]
    out = root / "runs/fast_manipulation/pi05_d_clearance52/diagnostics/numa1_isolation_20261112"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert os.environ.get("JAX_PLATFORMS") == "cpu"
    assert sorted(os.sched_getaffinity(0)) == list(range(32, 40))
    status = Path("/proc/self/status").read_text()
    assert next(line.split(":", 1)[1].strip() for line in status.splitlines()
                if line.startswith("Mems_allowed_list:")) == "1"
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1].lstrip("/")
    cpus = (group / "cpuset.cpus.effective").read_text().strip()
    nodes = (group / "cpuset.mems.effective").read_text().strip()
    assert cpus == "32-39" and nodes == "1"
    numa = ctypes.CDLL("libnuma.so.1", use_errno=True)
    mode, mask = ctypes.c_int(), ctypes.c_ulong()
    assert numa.get_mempolicy(ctypes.byref(mode), ctypes.byref(mask), 64, None, 0) == 0
    assert mode.value == 2 and mask.value == 2
    region = mmap.mmap(-1, 8 * 1024 * 1024, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    for offset in range(0, len(region), 4096):
        region[offset] = 19
    address = ctypes.addressof(ctypes.c_char.from_buffer(region))
    line = next(line for line in Path("/proc/self/numa_maps").read_text().splitlines()
                if int(line.split()[0], 16) == address)
    assert "N1=2048" in line and "N0=" not in line, line
    print("NUMA_PLACEMENT_PASS", line, flush=True)

    import numpy as np
    import tensorstore as ts
    from orbax.checkpoint._src.serialization import tensorstore_utils
    from checkpoint_io_limits import bounded_context_factory

    factory = bounded_context_factory(tensorstore_utils.get_ts_context)
    specs = {}
    for ocdbt in (False, True):
        context = factory(use_ocdbt=ocdbt)
        spec = context.spec.to_json()
        for key in ("file_io_concurrency", "data_copy_concurrency"):
            assert spec[key]["limit"] == 1, spec
        specs[str(ocdbt)] = spec
    with tempfile.TemporaryDirectory(prefix="tiny_ts_", dir=out) as temporary:
        store = ts.open({"driver": "zarr", "kvstore": {"driver": "file", "path": temporary},
                         "metadata": {"dtype": "<f4", "shape": [256, 256], "chunks": [64, 64]}},
                        create=True, context=factory(use_ocdbt=False)).result()
        expected = np.arange(65536, dtype=np.float32).reshape(256, 256)
        store.write(expected).result()
        assert np.array_equal(store.read().result(), expected)
    names = collections.Counter(path.read_text().strip() for path in Path("/proc/self/task").glob("*/comm"))
    result = {"status": "PASS_SMALL_CPU_ONLY_ISOLATION_AND_IO", "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
              "pid": os.getpid(), "cgroup": str(group), "cpus": cpus, "memory_nodes": nodes,
              "numa_mode": mode.value, "numa_mask": mask.value, "allocation_numa_map": line,
              "tensorstore_contexts": specs, "native_thread_names": dict(names),
              "model_loaded": False, "gpu_initialized": False,
              "limitations": "Verifies this process's allocation constraints and small I/O; not a hardware health or repair certification."}
    (out / "preflight.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    region.close()


if __name__ == "__main__":
    main()
