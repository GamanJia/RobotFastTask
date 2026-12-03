"""Stream-read saved model parameters on CPU after training has exited."""
import datetime
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time

import ml_dtypes  # Registers bfloat16 with NumPy/TensorStore.
import numpy as np
import tensorstore as ts

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/fast_manipulation/pi05_d65_new52_20261112'
EXP = OUT / 'experiments/full_new52_cov65_s42_lr1e5_bs3_fsdp3'
CONTEXT = ts.Context({'file_io_concurrency': {'limit': 1}, 'data_copy_concurrency': {'limit': 1},
                      'cache_pool': {'total_bytes_limit': 256 * 1024**2}})


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def open_array(tree, name, use_zarr3):
    return ts.open({'driver': 'zarr3' if use_zarr3 else 'zarr',
                    'kvstore': {'driver': 'ocdbt', 'base': {'driver': 'file', 'path': str(tree.resolve())}, 'path': name}},
                   context=CONTEXT, open=True, read=True, write=False).result()


def array_entries(tree):
    metadata = read(tree / '_METADATA')
    return {'.'.join(k['key'] for k in entry['key_metadata']): entry
            for entry in metadata['tree_metadata'].values()
            if not entry['value_metadata']['skip_deserialize']}, metadata['use_zarr3']


def slices(shape, itemsize, maximum=64 * 1024**2):
    if not shape:
        yield ()
        return
    chunks = list(shape)
    for axis in range(len(shape)):
        while math.prod(chunks) * itemsize > maximum and chunks[axis] > 1:
            chunks[axis] = (chunks[axis] + 1) // 2
    for start in itertools.product(*(range(0, size, chunk) for size, chunk in zip(shape, chunks))):
        yield tuple(slice(begin, min(begin + chunk, size)) for begin, chunk, size in zip(start, chunks, shape))


def audit_checkpoint(path, expected_step, reference, norm_stats, expected_parameters=3_353_433_872):
    committed = read(path / '_CHECKPOINT_METADATA').get('commit_timestamp_nsecs')
    if not committed:
        raise ValueError(f'Checkpoint is not committed: {path}')
    saved_stats = list((path / 'assets').glob('*/norm_stats.json'))
    if len(saved_stats) != 1 or read(saved_stats[0]) != norm_stats:
        raise ValueError('Saved normalization statistics differ from training assets')
    entries, version = array_entries(path / 'params')
    reference_entries, reference_version = array_entries(reference / 'params')
    if set(entries) != set(reference_entries):
        raise ValueError('Parameter tree differs from the original committed model')
    state_entries, state_version = array_entries(path / 'train_state')
    counters = {}
    for name in state_entries:
        if name == 'step' or name.endswith('.count'):
            array = np.asarray(open_array(path / 'train_state', name, state_version).read().result())
            counters[name] = int(array)
            if array.shape != () or counters[name] != expected_step:
                raise ValueError(f'Saved optimizer counter mismatch: {name}: {array}')
    if 'step' not in counters:
        raise ValueError('Checkpoint has no readable optimizer step')
    result = []
    count = 0
    for name in sorted(entries):
        array = open_array(path / 'params', name, version)
        original = open_array(reference / 'params', name, reference_version)
        if array.shape != original.shape or array.dtype != original.dtype:
            raise ValueError(f'Parameter shape/dtype changed: {name}')
        digest = hashlib.sha256()
        elements = 0
        for block in slices(array.shape, array.dtype.numpy_dtype.itemsize):
            values = np.asarray(array[block].read().result())
            if not np.isfinite(values).all():
                raise ValueError(f'Nonfinite saved model parameter: {name}')
            digest.update(np.ascontiguousarray(values).tobytes())
            elements += values.size
        if elements != math.prod(array.shape):
            raise ValueError(f'Incomplete parameter read: {name}')
        count += elements
        result.append(dict(name=name, shape=list(array.shape), dtype=str(array.dtype), elements=elements,
                           finite=True, sha256_block_stream=digest.hexdigest()))
        print(json.dumps(dict(step=expected_step, tensors_completed=len(result), tensors_total=len(entries),
                              parameters_checked=count)), flush=True)
    if count != expected_parameters:
        raise ValueError(f'Parameter count mismatch: {count} != {expected_parameters}')
    return dict(checkpoint=str(path), step=expected_step, commit_timestamp_nsecs=committed,
                all_parameters_read_and_finite=True, total_parameters=count,
                saved_counters=counters, normalization_matches=True, parameters=result,
                scope='All inference parameters read on CPU; optimizer counters read, optimizer moment arrays not rescanned.')


def main():
    destination = OUT / 'training_report/model_artifact_audit.json'
    started = time.time()
    result = dict(status='RUNNING', started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    try:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise ValueError('This file audit requires GPUs hidden')
        authorization = read(ROOT / 'EXPERIMENT_RECOVERY.json')
        if authorization['status'] != 'COMPLETED_AUTHORIZATION_CLOSED' or read(OUT / 'completion.json')['status'] != 'COMPLETE':
            raise ValueError('Only audit after successful supervised training exit')
        complete = read(EXP / 'training_complete.json')
        best = read(EXP / 'best_checkpoint.json')
        config = read(EXP / 'experiment.json')
        if complete['step'] != 2000:
            raise ValueError('The full training target has not been reached')
        final_path = Path(complete['checkpoint'])
        reference = final_path.parent / '250'
        norm_stats = read(Path(config['assets']) / 'norm_stats.json')
        save(destination, result)
        paths = {2000: final_path, best['step']: Path(best['checkpoint'])}
        result['models'] = [audit_checkpoint(path, step, reference, norm_stats) for step, path in sorted(paths.items())]
        result.update(status='PASS', recovery_id=authorization['id'], elapsed_seconds=time.time() - started,
                      completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        save(destination, result)
    except BaseException as error:
        result.update(status='FAIL', error=repr(error), elapsed_seconds=time.time() - started)
        save(destination, result)
        raise


if __name__ == '__main__':
    main()
