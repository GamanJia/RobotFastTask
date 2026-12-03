"""Checkpoint resource limits and progress evidence for scoped recovery."""

import ctypes
import gc
import json
import os
from pathlib import Path
import time


def release_unused_host_memory():
    """Release dead Python objects and free libc arenas, not live model buffers."""
    gc.collect()
    libc = ctypes.CDLL(None)
    if hasattr(libc, "malloc_trim"):
        libc.malloc_trim(0)


class Progress:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.recovery_id = os.environ.get("UR3_RECOVERY_ID")

    def __call__(self, phase, step=0, **details):
        record = dict(time_unix=time.time(), pid=os.getpid(), recovery_id=self.recovery_id,
                      phase=phase, step=int(step), **details)
        relative = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[-1]
        group = Path("/sys/fs/cgroup") / relative.lstrip("/")
        for name in ("memory.current", "memory.events", "memory.pressure"):
            path = group / name
            if path.exists():
                record[name] = path.read_text().strip()
        target = self.directory / "progress.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(record) + "\n")
        temporary.replace(target)
        with (self.directory / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        return record


def bounded_checkpoint_manager(native, cfg, *, resume):
    """Keep the native format, with 4 GB write/read concurrency per tree.

    This bounds Orbax disk I/O, not all device-to-host staging allocations.
    The service memory limit remains the enclosing budget.
    """
    import orbax.checkpoint as ocp

    directory = Path(cfg.checkpoint_dir).resolve()
    if directory.exists() and not resume:
        raise FileExistsError(f"Checkpoint directory already exists: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    items = ("params", "train_state")
    registries = ({}, {})
    if staging_bytes := os.environ.get("UR3_CHECKPOINT_STAGING_BYTES"):
        from checkpoint_streaming import checkpoint_tree_registries

        staging_bytes = int(staging_bytes)
        if staging_bytes <= 0:
            raise ValueError("UR3_CHECKPOINT_STAGING_BYTES must be positive")
        registries = tuple({"type_handler_registry": registry}
                           for registry in checkpoint_tree_registries(staging_bytes))
    manager = ocp.CheckpointManager(
        directory,
        item_handlers={
            "assets": native.CallbackHandler(),
            **{name: ocp.PyTreeCheckpointHandler(save_concurrent_gb=4, restore_concurrent_gb=4, **options)
               for name, options in zip(items, registries, strict=True)},
        },
        options=ocp.CheckpointManagerOptions(
            max_to_keep=1, keep_period=cfg.keep_period, create=False,
            async_options=ocp.AsyncOptions(timeout_secs=1800),
        ),
    )
    return manager, bool(resume and manager.all_steps())


def external_restore_budget_gb(state):
    import jax
    import math
    import numpy as np
    largest=max(math.prod(x.shape)*np.dtype(x.dtype).itemsize for x in jax.tree.leaves(state))
    budget=4
    # Orbax's in-flight byte limiter requires strictly more than one read.
    while budget*10**9<=largest:budget*=2
    if budget>8:
        raise ValueError(f'External restore requires a reviewed budget above8GB: {largest} bytes')
    return budget,largest


def restore_external_state(native, checkpoint, state, data_loader, *, audit_path=None):
    """Reshard committed parameters and optimizer state into a new experiment."""
    import orbax.checkpoint as ocp
    import jax
    checkpoint = Path(checkpoint).resolve()
    metadata = json.loads((checkpoint / '_CHECKPOINT_METADATA').read_text())
    if not metadata.get('commit_timestamp_nsecs'):
        raise ValueError('External continuation requires a committed checkpoint')
    budget,largest=external_restore_budget_gb(state)
    if audit_path is not None:
        Path(audit_path).write_text(json.dumps(dict(largest_logical_array_bytes=largest,
            read_concurrent_gb_per_tree=budget,max_two_tree_inflight_bytes=2*budget*10**9,
            reason='Changing sharding axes can require reading a full source array. Source files are read only; write limits remain4GB.'),indent=2)+'\n')
    with ocp.CheckpointManager(checkpoint.parent,
            item_handlers={name: ocp.PyTreeCheckpointHandler(restore_concurrent_gb=budget)
                           for name in ('params', 'train_state')},
            options=ocp.CheckpointManagerOptions(read_only=True, create=False)) as reader:
        def restore_tree(item):
            return ocp.args.PyTreeRestore(item=item, restore_args=jax.tree.map(
                lambda shape: ocp.ArrayRestoreArgs(restore_type=jax.Array,
                    sharding=shape.sharding, global_shape=shape.shape, dtype=shape.dtype), item))
        # Match native.restore_state: TrainState's runtime checker cannot
        # accept abstract ShapeDtypeStruct fields while splitting the template.
        with native.at.disable_typechecking():
            train_state, params = native._split_params(state)
            values = reader.restore(int(checkpoint.name), args=ocp.args.Composite(
                train_state=restore_tree(train_state), params=restore_tree({'params':params})))
            restored = native._merge_params(values['train_state'],values['params'])
    if int(restored.step) != int(checkpoint.name):
        raise ValueError('External optimizer step differs from source checkpoint')
    return restored
