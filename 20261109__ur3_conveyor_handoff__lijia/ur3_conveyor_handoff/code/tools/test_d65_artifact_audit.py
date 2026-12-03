"""Check the saved-model auditor with tiny CPU-only OCDBT fixtures."""
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''

import numpy as np
import tensorstore as ts
from audit_d65_artifacts import CONTEXT, array_entries, audit_checkpoint, open_array, slices


def fixture(path, values, step=250):
    path.mkdir()
    (path / '_CHECKPOINT_METADATA').write_text(json.dumps({'commit_timestamp_nsecs': 1}))
    assets = path / 'assets/test'; assets.mkdir(parents=True)
    (assets / 'norm_stats.json').write_text('{}')
    for tree, arrays in [('params', {'params.kernel.value': values}),
                         ('train_state', {'step': np.asarray(step, np.int32), 'opt_state.1.0.count': np.asarray(step, np.int32)})]:
        tree_path = path / tree; tree_path.mkdir()
        entries = {}
        for name, value in arrays.items():
            spec = {'driver': 'zarr', 'kvstore': {'driver': 'ocdbt', 'base': {'driver': 'file', 'path': str(tree_path)}, 'path': name},
                    'metadata': {'shape': list(value.shape), 'chunks': list(value.shape), 'dtype': value.dtype.str}}
            ts.open(spec, context=CONTEXT, create=True, open=True).result().write(value).result()
            entries[name] = {'key_metadata': [{'key': k} for k in name.split('.')], 'value_metadata': {'skip_deserialize': False}}
        (tree_path / '_METADATA').write_text(json.dumps({'use_zarr3': False, 'tree_metadata': entries}))


class AuditTest(unittest.TestCase):
    def test_real_checkpoint_metadata_when_requested(self):
        requested = os.environ.get('UR3_AUDIT_CHECKPOINT')
        if not requested:
            self.skipTest('Optional native-checkpoint integration check')
        checkpoint = Path(requested)
        expected_step = int(checkpoint.name)
        self.assertTrue(json.loads((checkpoint / '_CHECKPOINT_METADATA').read_text())['commit_timestamp_nsecs'])
        entries, version = array_entries(checkpoint / 'params')
        original_entries, original_version = array_entries(checkpoint.parent / '250/params')
        self.assertEqual(set(entries), set(original_entries))
        arrays = {}
        for name in entries:
            array = open_array(checkpoint / 'params', name, version)
            original = open_array(checkpoint.parent / '250/params', name, original_version)
            self.assertEqual(array.shape, original.shape)
            self.assertEqual(array.dtype, original.dtype)
            arrays[name] = array
        self.assertEqual(sum(math.prod(a.shape) for a in arrays.values()), 3_353_433_872)
        smallest = min(arrays, key=lambda name: math.prod(arrays[name].shape))
        self.assertLessEqual(math.prod(arrays[smallest].shape), 4096)
        self.assertTrue(np.isfinite(np.asarray(arrays[smallest].read().result())).all())
        state_entries, state_version = array_entries(checkpoint / 'train_state')
        counters = {}
        for name in state_entries:
            if name == 'step' or name.endswith('.count'):
                value = np.asarray(open_array(checkpoint / 'train_state', name, state_version).read().result())
                self.assertEqual(value.shape, ())
                self.assertEqual(int(value), expected_step)
                counters[name] = int(value)
        self.assertIn('step', counters)
        print(json.dumps(dict(status='REAL_CHECKPOINT_METADATA_PASS', checkpoint=str(checkpoint),
                              parameter_tensors=len(arrays), parameter_count=3_353_433_872,
                              sampled_small_tensor=smallest, saved_counters=counters,
                              full_parameter_data_scan=False)), flush=True)

    def test_roundtrip_and_rejections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = np.arange(24, dtype=np.float32).reshape(6, 4)
            fixture(root / '250', values)
            fixture(root / '500', values + 1, 500)
            result = audit_checkpoint(root / '500', 500, root / '250', {}, 24)
            self.assertTrue(result['all_parameters_read_and_finite'])
            self.assertEqual(result['saved_counters']['step'], 500)
            with self.assertRaisesRegex(ValueError, 'counter mismatch'):
                audit_checkpoint(root / '500', 501, root / '250', {}, 24)
            values[1, 2] = np.nan
            fixture(root / '750', values, 750)
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                audit_checkpoint(root / '750', 750, root / '250', {}, 24)
            with self.assertRaisesRegex(ValueError, 'normalization'):
                audit_checkpoint(root / '500', 500, root / '250', {'wrong': 1}, 24)

    def test_chunk_coverage_and_bound(self):
        shape = (5, 3, 17)
        visits = np.zeros(shape, dtype=np.int32)
        for block in slices(shape, 4, maximum=40):
            self.assertLessEqual(visits[block].size * 4, 40)
            visits[block] += 1
        np.testing.assert_array_equal(visits, np.ones(shape))


if __name__ == '__main__':
    unittest.main()
