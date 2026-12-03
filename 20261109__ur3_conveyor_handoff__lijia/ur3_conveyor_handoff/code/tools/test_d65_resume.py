"""Small CPU-only checkpoint interoperability and cgroup guard regression checks."""
import dataclasses
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

assert os.environ.get('JAX_PLATFORMS') == 'cpu'
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from openpi.training import checkpoints
from orbax.checkpoint._src.serialization import serialization, tensorstore_utils

from checkpoint_io_limits import bounded_context_factory
from checkpoint_runtime import bounded_checkpoint_manager, Progress, release_unused_host_memory, restore_external_state
from run_pi05_controlled import verify_cgroup_constraints
from training_compilation import compile_for_memory_audit


@struct.dataclass
class State:
    step: object
    params: object
    opt_state: object
    ema_params: object = None


def equal(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        assert x.sharding == y.sharding


def main():
    assert len(jax.devices()) == 3 and all(d.platform == 'cpu' for d in jax.devices())
    old_cache = jax.config.jax_enable_compilation_cache
    step = jax.jit(lambda x: x * 2 + 1, donate_argnums=(0,))
    class CheckedLower:
        def lower(self, *args):
            assert not jax.config.jax_enable_compilation_cache
            return step.lower(*args)
    x = jnp.arange(12, dtype=jnp.float32)
    compiled = compile_for_memory_audit(CheckedLower(), x)
    np.testing.assert_array_equal(np.asarray(compiled(x)), np.arange(12) * 2 + 1)
    assert jax.config.jax_enable_compilation_cache == old_cache
    class FailedLower:
        def lower(self, *args):
            assert not jax.config.jax_enable_compilation_cache
            raise ValueError('test compilation failure')
    try:
        compile_for_memory_audit(FailedLower())
    except ValueError as error:
        assert str(error) == 'test compilation failure'
    else:
        raise AssertionError('Compilation errors must propagate')
    assert jax.config.jax_enable_compilation_cache == old_cache
    context = bounded_context_factory(tensorstore_utils.get_ts_context)
    tensorstore_utils.get_ts_context = context
    serialization.TS_CONTEXT = context(use_ocdbt=False)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ('fsdp',))
    sharded = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('fsdp'))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    state = State(jax.device_put(jnp.int32(250), replicated),
                  {'kernel': jax.device_put(np.arange(24, dtype=np.float32).reshape(6, 4), sharded),
                   'embedding': jax.device_put(np.ones((7, 4), dtype=np.float32), replicated)},
                  {'mu': jax.device_put(np.arange(12, dtype=np.float32).reshape(6, 2), sharded)})
    loader = SimpleNamespace(data_config=lambda: SimpleNamespace(norm_stats=None, asset_id=None))
    with tempfile.TemporaryDirectory(prefix='ur3_resume_cpu_') as temporary:
        root = Path(temporary)
        cfg = SimpleNamespace(checkpoint_dir=root/'checkpoints', keep_period=50)
        native, _ = checkpoints.initialize_checkpoint_dir(cfg.checkpoint_dir, keep_period=50, overwrite=False, resume=False)
        checkpoints.save_state(native, state, loader, 250)
        native.wait_until_finished(); native.close()
        manager, resuming = bounded_checkpoint_manager(checkpoints, cfg, resume=True)
        assert resuming
        abstract = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding), state)
        restored = checkpoints.restore_state(manager, abstract, loader, step=250)
        equal(state, restored)
        for step in (260, 500):
            state = dataclasses.replace(state, step=jax.device_put(jnp.int32(step), replicated))
            checkpoints.save_state(manager, state, loader, step)
            manager.wait_until_finished()
            assert json.loads((cfg.checkpoint_dir/str(step)/'_CHECKPOINT_METADATA').read_text())['commit_timestamp_nsecs']
            equal(state, checkpoints.restore_state(manager, abstract, loader, step=step))
            release_unused_host_memory()
        manager.close()
        native, _ = checkpoints.initialize_checkpoint_dir(cfg.checkpoint_dir, keep_period=50, overwrite=False, resume=True)
        equal(state, checkpoints.restore_state(native, abstract, loader, step=500))
        native.close()
        # A new three-card phase must retain optimizer values and counts from
        # a two-shard committed source, without changing the source files.
        mesh2=jax.sharding.Mesh(np.asarray(jax.devices()[:2]),('fsdp',))
        split2=jax.sharding.NamedSharding(mesh2,jax.sharding.PartitionSpec('fsdp'))
        rep2=jax.sharding.NamedSharding(mesh2,jax.sharding.PartitionSpec())
        state2=State(jax.device_put(state.step,rep2),
                     {'kernel':jax.device_put(state.params['kernel'],split2),
                      'embedding':jax.device_put(state.params['embedding'],rep2)},
                     {'mu':jax.device_put(state.opt_state['mu'],split2)})
        source2=root/'source_two_shards'
        writer,_=checkpoints.initialize_checkpoint_dir(source2,keep_period=50,overwrite=False,resume=False)
        checkpoints.save_state(writer,state2,loader,500);writer.wait_until_finished();writer.close()
        before={str(f.relative_to(source2)):f.read_bytes() for f in source2.rglob('*') if f.is_file()}
        restored3=restore_external_state(checkpoints,source2/'500',abstract,loader)
        equal(state,restored3)
        after={str(f.relative_to(source2)):f.read_bytes() for f in source2.rglob('*') if f.is_file()}
        assert before==after
        progress = Progress(root)
        progress('validation', 250, batches_completed=1)
        assert json.loads((root/'progress.json').read_text())['batches_completed'] == 1
        group = root/'cgroup'; group.mkdir()
        for name, value in {'cpuset.cpus.effective':'32-39', 'cpuset.mems.effective':'1',
                            'memory.swap.max':'0', 'memory.max':str(96*1024**3)}.items():
            (group/name).write_text(value)
        verify_cgroup_constraints(group, list(range(32,40)), 1, 96)
        try: verify_cgroup_constraints(group, list(range(32,40)), 1)
        except RuntimeError: pass
        else: raise AssertionError('Legacy 64 GiB budget accepted 96 GiB')
        (group/'cpuset.mems.effective').write_text('0-1')
        try: verify_cgroup_constraints(group, list(range(32,40)), 1, 96)
        except RuntimeError: pass
        else: raise AssertionError('NUMA0 escaped exclusion')
    print(json.dumps({'status':'PASS','devices':'3 virtual CPU devices','legacy_checkpoint_restore':True,
                      'two_consecutive_bounded_saves':True,'native_reader_compatible':True,
                      'optimizer_and_sharding_roundtrip':True,'memory_and_numa_guards':True,
                      'two_to_three_shard_external_restore':True,'source_checkpoint_bytes_unchanged':True,
                      'fresh_compilation_and_cache_restoration':True}), flush=True)


if __name__ == '__main__':
    main()
