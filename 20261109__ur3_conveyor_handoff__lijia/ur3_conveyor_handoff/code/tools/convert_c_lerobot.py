"""Convert audited C episodes to LeRobot v2.1; never writes to source episodes.
Run in Python3.11 venv with lerobot0.3.3. Manifest must come from audit_clean.py.
"""
import argparse,json
from pathlib import Path
import numpy as np
import cv2
from lerobot.datasets.lerobot_dataset import LeRobotDataset

def width_from_angle(a):
    # Inverse of runtime/ag_trajectory_retarget.py:command_width_to_angle.
    return np.clip(.145-2*(.064*(1-np.cos(a))+.0582*np.sin(a)),0,.145)

def convert(manifest,output,repo_id,allow_unseen_format_check=False):
    root=Path(__file__).resolve().parents[2]
    m=json.loads(Path(manifest).read_text())
    if m['errors']:raise ValueError('Manifest contains validation errors')
    if not m['episodes']:raise ValueError('No verified episodes')
    if not allow_unseen_format_check and any(e.get('asset_split')!='seen' for e in m['episodes']):
      raise ValueError('Training export requires confirmed Seen assets; use a Seen-only manifest. Unseen or unknown assets require --allow-unseen-format-check for diagnostic exports only.')
    features={
      'observation.state':{'dtype':'float32','shape':(14,),'names':[f'{side}.{n}' for side in ['left','right'] for n in ['shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3','gripper_width_m']]},
      'action':{'dtype':'float32','shape':(14,),'names':[f'{side}.{n}' for side in ['left','right'] for n in ['shoulder_pan','shoulder_lift','elbow','wrist_1','wrist_2','wrist_3','gripper_width_m']]}}
    for cam,h,w in [('main',480,640),('wrist_left',240,320),('wrist_right',240,320)]:
      features[f'observation.images.{cam}']={'dtype':'video','shape':(h,w,3),'names':['height','width','channels']}
    ds=LeRobotDataset.create(repo_id=repo_id,root=output,fps=30,features=features,robot_type='dual_ur3_ag105',image_writer_threads=3,video_backend='pyav')
    provenance=[]
    for ep in m['episodes']:
      d=root/ep['run'];n=ep['training_frames']
      with np.load(d/'joints.npz') as z:
       q=z['q'][:n];ft=z['frame_tick'][:n];idx=np.searchsorted(z['cmd_tick'],ft,side='right')-1
       # Named main joint on each hand; avoid averaging oppositely signed mimic joints.
       names=z['joint_names'].tolist();main=names.index('left_main_joint')
       state=np.concatenate([np.concatenate([q[:,i,:6],width_from_angle(q[:,i,main])[:,None]],axis=1) for i in range(2)],axis=1).astype(np.float32)
       action=np.concatenate([np.concatenate([z['q_cmd'][idx,i,:6],z['width_cmd'][idx,i,None]],axis=1) for i in range(2)],axis=1).astype(np.float32)
       assert state.shape==action.shape==(n,14) and np.isfinite(state).all() and np.isfinite(action).all()
      caps={cam:cv2.VideoCapture(str(root/path)) for cam,path in ep['camera_paths'].items()}
      try:
       for i in range(n):
        frame={'observation.state':state[i],'action':action[i]}
        for cam,cap in caps.items():
         ok,img=cap.read()
         if not ok:raise ValueError(f'{d}/{cam}: missing frame{i}')
         frame[f'observation.images.{cam}']=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
        ds.add_frame(frame,task=ep['instruction'])
       ds.save_episode()
      finally:
       for cap in caps.values():cap.release()
      provenance.append(dict(episode_index=len(provenance),**ep))
      print(f'converted {d.name}: {n} frames',flush=True)
    (Path(output)/'meta/source_episodes.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False)+'\n')
    ds.stop_image_writer()
    print('Dataset created:',output,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True,type=Path);p.add_argument('--repo-id',default='local/ur3_conveyor_c');p.add_argument('--allow-unseen-format-check',action='store_true');a=p.parse_args()
    convert(a.manifest,a.output,a.repo_id,a.allow_unseen_format_check)
