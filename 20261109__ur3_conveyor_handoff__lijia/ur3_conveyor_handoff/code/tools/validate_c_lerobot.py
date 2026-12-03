"""Read every exported frame through LeRobot and compare with raw tick-aligned actions."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[2]
ds=LeRobotDataset('local/ur3_conveyor_c',root=a.dataset,video_backend='pyav')
sources=json.loads((a.dataset/'meta/source_episodes.json').read_text())
assert ds.num_episodes==len(sources)
for e in sources:
 lo=int(ds.episode_data_index['from'][e['episode_index']]);hi=int(ds.episode_data_index['to'][e['episode_index']]);assert hi-lo==e['training_frames']
 with np.load(root/e['run']/'joints.npz') as z:
  n=hi-lo;ft=z['frame_tick'][:n];idx=np.searchsorted(z['cmd_tick'],ft,side='right')-1
  expected=np.concatenate([np.concatenate([z['q_cmd'][idx,i,:6],z['width_cmd'][idx,i,None]],axis=1) for i in range(2)],axis=1).astype(np.float32)
  q=z['q'][:n];main=z['joint_names'].tolist().index('left_main_joint')
  widths=np.clip(.145-2*(.064*(1-np.cos(q[:,:,main]))+.0582*np.sin(q[:,:,main])),0,.145)
  expected_state=np.concatenate([np.concatenate([q[:,i,:6],widths[:,i,None]],axis=1) for i in range(2)],axis=1).astype(np.float32)
  belt_times=(z['frame_tick']-int(z['settle_steps']))*float(z['dt_s'])
  assert belt_times[n-1]<=e['done_s']+0.00051
  assert n==len(belt_times) or belt_times[n]>e['done_s']+0.00051
 for j in range(lo,hi):
  sample=ds[j];np.testing.assert_allclose(sample['action'].numpy(),expected[j-lo],atol=1e-7)
  assert torch.isfinite(sample['observation.state']).all()
  np.testing.assert_allclose(sample['observation.state'].numpy(),expected_state[j-lo],atol=1e-7)
  assert sample['task']==e['instruction']
  for cam,shape in [('main',(3,480,640)),('wrist_left',(3,240,320)),('wrist_right',(3,240,320))]:assert tuple(sample['observation.images.'+cam].shape)==shape
 print(e['run'],hi-lo,'frames verified',flush=True)
result={'episodes':ds.num_episodes,'frames':len(ds),'all_actions_match_tick_aligned_source':True,'all_states_match_source_joint_positions_and_gripper_width':True,'all_task_instructions_match':True,'all_frames_read_three_cameras':True,'trim_checked_against_belt_start_and_done':True,'loader':'LeRobotDataset v2.1 / pyav','remaining':['openpi native loader check (separate acceptance artifact)','simulation action replay','large scale collection']}
(a.dataset/'meta/validation.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
