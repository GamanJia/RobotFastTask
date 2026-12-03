"""CPU acceptance of C datasets through installed openpi's native dataset loader.

Checks native action chunks, task prompts, three camera mappings, and the
12 joint relative / two gripper absolute action transform. No model weights.
This is a loader check, not a training or model-forward acceptance.
"""
import argparse
import json
import os
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('dataset',type=Path)
a=p.parse_args()
root=a.dataset.resolve()
cache=root.parent/'openpi_loader_views'
repo_id='local/'+root.name
view=cache/repo_id
view.parent.mkdir(parents=True,exist_ok=True)
if view.is_symlink():
    assert view.resolve()==root
elif view.exists():
    raise RuntimeError(f'Refusing to replace {view}')
else:
    view.symlink_to(root,target_is_directory=True)
os.environ['HF_LEROBOT_HOME']=str(cache)
os.environ['JAX_PLATFORMS']='cpu'
os.environ['CUDA_VISIBLE_DEVICES']=''

import numpy as np
import pandas as pd
import functools
from openpi.training import data_loader,config
from openpi.models import pi0_config
from openpi import transforms

cfg=config.DataConfig(repo_id=repo_id,prompt_from_task=True,action_sequence_keys=('action',))
# This installed openpi does not expose LeRobot's video_backend setting.
# Select the already validated PyAV decoder locally; leave installed files intact.
lerobot_module=data_loader._import_lerobot_dataset()
dataset_class=lerobot_module.LeRobotDataset
lerobot_module.LeRobotDataset=functools.partial(dataset_class,video_backend='pyav')
try:
    ds=data_loader.create_torch_dataset(cfg,50,pi0_config.Pi0Config(pi05=True,action_horizon=50))
finally:
    lerobot_module.LeRobotDataset=dataset_class
mask=transforms.make_bool_mask(6,-1,6,-1)
delta=transforms.DeltaActions(mask)
absolute=transforms.AbsoluteActions(mask)
sources=json.loads((root/'meta/source_episodes.json').read_text())
offset=0
checks=0
for ep in sources:
    n=ep['training_frames']
    episode_index=ep['episode_index']
    expected_actions=np.vstack(pd.read_parquet(root/f'data/chunk-{episode_index//1000:03d}/episode_{episode_index:06d}.parquet')['action']).astype(np.float32)
    for j in sorted({0,n//2,n-1}):
        sample=ds[offset+j]
        assert str(sample['prompt'])==ep['instruction']
        state=np.asarray(sample['observation.state'],dtype=np.float32)
        actions=np.asarray(sample['action'],dtype=np.float32)
        assert state.shape==(14,) and actions.shape==(50,14)
        np.testing.assert_allclose(actions,expected_actions[np.minimum(j+np.arange(50),n-1)],atol=1e-7)
        assert np.isfinite(state).all() and np.isfinite(actions).all()
        for cam,shape in [('main',(3,480,640)),('wrist_left',(3,240,320)),('wrist_right',(3,240,320))]:
            assert tuple(sample['observation.images.'+cam].shape)==shape
        converted=delta({'state':state.copy(),'actions':actions.copy()})
        np.testing.assert_allclose(converted['actions'][:,[6,13]],actions[:,[6,13]],atol=1e-7)
        reconstructed=absolute(converted)
        np.testing.assert_allclose(reconstructed['actions'],actions,atol=1e-6)
        checks+=1
    offset+=n
assert offset==len(ds)
result={'loader':'openpi.training.data_loader.create_torch_dataset','module':data_loader.__file__,
        'video_backend':'pyav (selected by local constructor adapter)',
        'episodes':len(sources),'frames':len(ds),'sampled_frames':checks,'action_horizon':50,
        'native_chunks_and_task_prompts':True,'three_cameras':True,
        'native_action_chunks_match_episode_values_and_end_padding':True,
        'delta_mask':[bool(x) for x in mask],
        'scope':'Native dataset loading and action transform only; model preprocessing, normalization and model forward remain separate checks.'}
(root/'meta/openpi_loader_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
