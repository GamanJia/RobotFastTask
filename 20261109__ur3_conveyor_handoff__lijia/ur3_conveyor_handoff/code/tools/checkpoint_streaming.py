"""Bound device-to-host staging for the single-host Orbax checkpoint writer."""

from contextvars import ContextVar
from dataclasses import replace
import os
from pathlib import Path
from threading import Lock

import jax
import numpy as np
from orbax.checkpoint._src.futures import future
from orbax.checkpoint._src.metadata import array_metadata_store
from orbax.checkpoint._src.serialization import replica_slices, type_handlers, types


def _copy_shard_to_host(array):
    if array.device.platform == "cpu":
        return np.asarray(array)
    from torch.utils.dlpack import from_dlpack

    # A blocking copy into pageable CPU memory leaves the original JAX
    # buffer on device and does not retain its host copy in the JAX allocator.
    host = from_dlpack(array).cpu()
    if str(array.dtype) == "bfloat16":
        import torch

        return host.view(torch.uint16).numpy().view(array.dtype)
    return host.numpy()


def _stage_pageable(arrays, replica_id, use_replica_parallel):
    staged = []
    for array in arrays:
        original = replica_slices.get_replica_slices(array, replica_id, use_replica_parallel)
        slices = [replace(shard, unsliced_data=_copy_shard_to_host(shard.data()), slice_args=None)
                  for shard in original.replica_slices]
        staged.append(replace(original, is_on_host=True, replica_slices=slices))
    return staged


def _release_written_pages(directory, synced):
    for path in (Path(directory) / "ocdbt.process_0" / "d").glob("*"):
        if path in synced or not path.is_file():
            continue
        with path.open("r+b", buffering=0) as output:
            os.fdatasync(output.fileno())
            os.posix_fadvise(output.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        synced.add(path)


class _GroupedMetadata(array_metadata_store.Store):
    """Keep the native per-tree metadata file when writing multiple groups."""

    def __init__(self):
        super().__init__()
        self.pending = ContextVar("checkpoint_metadata", default=None)

    async def write(self, checkpoint_dir, array_metadatas, process_index):
        pending = self.pending.get()
        if pending is None:
            await super().write(checkpoint_dir, array_metadatas, process_index)
        else:
            pending.extend(array_metadatas)


class _StreamingArrayHandler(type_handlers.ArrayHandler):
    def __init__(self, staging_bytes, staging_lock):
        self.metadata_store = _GroupedMetadata()
        super().__init__(array_metadata_store=self.metadata_store)
        self.staging_bytes = staging_bytes
        self.staging_lock = staging_lock
        self.pageable = os.environ.get("UR3_CHECKPOINT_PAGEABLE") == "1"
        self.memory_limit = int(os.environ.get("UR3_CHECKPOINT_CGROUP_CAP_BYTES", "0"))
        relative = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[-1]
        self.memory_current = Path("/sys/fs/cgroup") / relative.lstrip("/") / "memory.current"

    def _groups(self, arrays):
        start = size = 0
        for index, array in enumerate(arrays):
            if index > start and size + array.nbytes > self.staging_bytes:
                yield slice(start, index)
                start, size = index, 0
            size += array.nbytes
        yield slice(start, len(arrays))

    async def _stream(self, arrays, infos, args):
        metadata = []
        synced = set()
        token = self.metadata_store.pending.set(metadata)
        try:
            for group in self._groups(arrays):
                # Orbax uses independent commit threads for params and Adam.
                # Finish each group's writes before either tree stages more.
                with self.staging_lock:
                    if self.memory_limit and int(self.memory_current.read_text()) >= self.memory_limit:
                        raise MemoryError("Checkpoint approached its host staging memory cap")
                    if self.pageable:
                        staged = _stage_pageable(arrays[group], self._replica_id, self._use_replica_parallel)
                    else:
                        staged = replica_slices.transfer_arrays_to_host(
                            arrays[group], self._replica_id, self._use_replica_parallel,
                            enable_pinned_host_transfer=True,
                        )
                    try:
                        await self._background_serialize(staged, infos[group], args[group])
                    finally:
                        del staged
                    if self.pageable:
                        _release_written_pages(infos[0].parent_dir, synced)
        finally:
            self.metadata_store.pending.reset(token)
        await self.metadata_store.write(infos[0].parent_dir, metadata, jax.process_index())

    async def serialize(self, values, infos, args=None):
        if jax.process_count() != 1:
            raise ValueError("Streaming checkpoint staging requires one JAX process")
        args = args or [types.SaveArgs()] * len(values)
        type_handlers.check_input_arguments(values, infos, args)
        type_handlers.check_array_values(values, infos)
        self._ext_metadata = {}
        arrays = []
        for value, info in zip(values, infos):
            if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
                self._ext_metadata[info.name] = {
                    type_handlers.array_metadata_lib.RANDOM_KEY_IMPL: str(jax.random.key_impl(value))
                }
                value = jax.random.key_data(value)
            arrays.append(value)
        return [future.CommitFutureAwaitingContractedSignals(
            self._stream(arrays, infos, args), name="stream_checkpoint_arrays"
        )]


def checkpoint_tree_registries(staging_bytes):
    """Give both trees the same staging lock and independent metadata."""
    staging_lock = Lock()
    for _ in range(2):
        standard_types = (int, float, bytes, np.number, np.ndarray, str, type(type_handlers.PLACEHOLDER))
        yield type_handlers.create_type_handler_registry(
            *((dtype, type_handlers.get_type_handler(dtype)) for dtype in standard_types),
            (jax.Array, _StreamingArrayHandler(staging_bytes, staging_lock)),
        )
