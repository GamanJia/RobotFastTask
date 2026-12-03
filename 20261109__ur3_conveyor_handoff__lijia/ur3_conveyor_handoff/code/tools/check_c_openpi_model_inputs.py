"""Compute train-only UR3 statistics and check real pi0.5 input transforms on CPU.

No model weights, model forward pass, or training are run.
"""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--train', type=Path, required=True)
p.add_argument('--validation', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
project = Path(__file__).resolve().parents[2]
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['OPENPI_DATA_HOME'] = str(project/'.cache/openpi')
os.environ['HF_LEROBOT_HOME'] = str(project/'data/lerobot/openpi_loader_views')
sys.path.insert(0, str(project/'code/policies'))
from openpi_ur3_c import DELTA_MASK, data_transforms, repack_transforms
from openpi.shared import normalize
from openpi.training import config, data_loader
from openpi.models import pi0_config

train_sources = json.loads((a.train/'meta/source_episodes.json').read_text())
validation_sources = json.loads((a.validation/'meta/source_episodes.json').read_text())
for split, sources in [('train', train_sources), ('validation', validation_sources)]:
    for e in sources:
        assert e['asset_split'] == 'seen'
        bucket = int(hashlib.sha256(f'ur3-c-split-v1:{e["seed"]}'.encode()).hexdigest(), 16) % 10
        assert (bucket == 0) == (split == 'validation'), (split, e['seed'])
assert not {e['seed'] for e in train_sources} & {e['seed'] for e in validation_sources}
assert not a.output.exists(), 'Use a new output directory for each dataset version'
running = {key: normalize.RunningStats() for key in ['state', 'actions']}
train_frames = 0
for e in train_sources:
    i = e['episode_index']
    df = pd.read_parquet(a.train/f'data/chunk-{i//1000:03d}/episode_{i:06d}.parquet')
    state = np.stack(df['observation.state']).astype(np.float32)
    action = np.stack(df['action']).astype(np.float32)
    assert state.shape == action.shape == (e['training_frames'], 14)
    # Native LeRobot holds the last action when the horizon crosses an end.
    indices = np.minimum(np.arange(len(df))[:, None]+np.arange(50)[None, :], len(df)-1)
    chunks = action[indices].copy()
    chunks[..., DELTA_MASK] -= state[:, None, DELTA_MASK]
    assert np.isfinite(state).all() and np.isfinite(chunks).all()
    running['state'].update(state)
    running['actions'].update(chunks.reshape(-1, 14))
    train_frames += len(df)
stats = {key: value.get_statistics() for key, value in running.items()}
normalize.save(a.output, stats)
provenance = {
    'train_dataset': str(a.train.resolve()), 'train_episodes': len(train_sources),
    'train_frames': train_frames, 'action_horizon': 50,
    'delta_mask': [bool(x) for x in DELTA_MASK],
    'source_manifest_sha256': hashlib.sha256((a.train/'meta/source_episodes.json').read_bytes()).hexdigest(),
    'validation_used_for_statistics': False, 'unseen_used_for_statistics': False,
    'action_padding': 'last action within episode',
}
(a.output/'statistics_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')

model = pi0_config.Pi0Config(pi05=True, action_horizon=50)
model_tf = config.ModelTransformFactory()(model)
results = {}
for split, dataset, sources in [('train', a.train, train_sources), ('validation', a.validation, validation_sources)]:
    repo_id = 'local/'+dataset.name
    view = Path(os.environ['HF_LEROBOT_HOME'])/repo_id
    view.parent.mkdir(parents=True, exist_ok=True)
    if not view.exists():
        view.symlink_to(dataset.resolve(), target_is_directory=True)
    assert view.resolve() == dataset.resolve()
    cfg = config.DataConfig(repo_id=repo_id, prompt_from_task=True,
        action_sequence_keys=('action',), repack_transforms=repack_transforms(),
        data_transforms=data_transforms(), model_transforms=model_tf,
        norm_stats=stats, use_quantile_norm=True)
    module = data_loader._import_lerobot_dataset()
    original = module.LeRobotDataset
    module.LeRobotDataset = functools.partial(original, video_backend='pyav')
    try:
        raw = data_loader.create_torch_dataset(cfg, 50, model)
    finally:
        module.LeRobotDataset = original
    transformed = data_loader.transform_dataset(raw, cfg)
    offset = 0
    checks = 0
    for e in sources:
        for j in sorted({0, e['training_frames']//2, e['training_frames']-1}):
            sample = transformed[offset+j]
            assert sample['state'].shape == (32,) and sample['actions'].shape == (50, 32)
            assert np.isfinite(sample['state']).all() and np.isfinite(sample['actions']).all()
            assert np.all(sample['state'][14:] == 0) and np.all(sample['actions'][:, 14:] == 0)
            assert set(sample['image']) == {'base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb'}
            for key, image in sample['image'].items():
                assert image.shape == (224, 224, 3) and sample['image_mask'][key]
            assert sample['tokenized_prompt'].shape == (model.max_token_len,)
            assert sample['tokenized_prompt_mask'].any()
            checks += 1
        offset += e['training_frames']
    assert offset == len(raw)
    result = {'dataset': str(dataset.resolve()), 'episodes': len(sources), 'frames': len(raw),
        'sampled_frames': checks, 'pi05': True, 'state_action_dim_before_padding': 14,
        'padded_dim': 32, 'action_horizon': 50, 'three_cameras_224_rgb': True,
        'native_prompt_tokenizer': True, 'normalization_train_only': True,
        'statistics': str(a.output.resolve()),
        'scope': 'Real dataset, normalization, image resizing, prompt tokenization and padding; no model forward or training.'}
    report_path = dataset/'meta/openpi_model_input_validation.json'
    # A held-out dataset can be reused with new train-only statistics. Preserve
    # the previous experiment's report instead of silently replacing it.
    if report_path.exists() and json.loads(report_path.read_text()).get('statistics') != str(a.output.resolve()):
        report_path = dataset/'meta'/f'openpi_model_input_validation_{a.output.name}.json'
    report_path.write_text(json.dumps(result, indent=2)+'\n')
    results[split] = result
    print(split, checks, 'model-input samples passed', flush=True)
(a.output/'model_input_validation.json').write_text(json.dumps(results, indent=2)+'\n')
