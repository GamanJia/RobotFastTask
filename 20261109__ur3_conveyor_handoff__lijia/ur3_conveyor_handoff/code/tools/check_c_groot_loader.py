"""Check pinned GR00T N1.7 native episode loader using a separate metadata view.
Run in a CPU venv; this checks data loading, not full training dependencies.
"""
import argparse,json,shutil,sys,os
from pathlib import Path
import numpy as np
import pandas as pd

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('dataset',type=Path)
p.add_argument('--stats-from',required=True,type=Path,help='Seen training dataset; never validation')
a=p.parse_args()
project=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(project/'third_party/Isaac-GR00T'))
os.environ['PATH']=str(project/'env/local/bin')+os.pathsep+os.environ['PATH']
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.types import ModalityConfig

source=a.dataset.resolve();view=source.with_name(source.name+'_groot')
(view/'meta').mkdir(parents=True,exist_ok=True)
for name in ['data','videos']:
    target=view/name
    if target.is_symlink():assert target.resolve()==source/name
    elif target.exists():raise RuntimeError(f'Refusing to replace {target}')
    else:target.symlink_to(source/name,target_is_directory=True)
for f in (source/'meta').iterdir():
    if f.is_file():shutil.copy2(f,view/'meta'/f.name)
slices={'left_arm':(0,6),'left_gripper':(6,7),'right_arm':(7,13),'right_gripper':(13,14)}
modality={kind:{k:{'start':lo,'end':hi} for k,(lo,hi) in slices.items()} for kind in ['state','action']}
modality['video']={k:{'original_key':'observation.images.'+k} for k in ['main','wrist_left','wrist_right']}
modality['annotation']={'human.task_description':{'original_key':'task_index'}}
(view/'meta/modality.json').write_text(json.dumps(modality,indent=2)+'\n')
# Same statistics formula as pinned GR00T calculate_dataset_statistics;
# derive strictly from the supplied training partition, including for val views.
training=pd.concat([pd.read_parquet(f) for f in sorted(a.stats_from.glob('data/*/*.parquet'))])
stats={}
for key in ['observation.state','action']:
    x=np.vstack(training[key]).astype(np.float32)
    stats[key]={k:v.tolist() for k,v in dict(mean=x.mean(0),std=x.std(0),min=x.min(0),max=x.max(0),q01=np.quantile(x,.01,axis=0),q99=np.quantile(x,.99,axis=0)).items()}
(view/'meta/stats.json').write_text(json.dumps(stats,indent=2)+'\n')
configs={
    'video':ModalityConfig(delta_indices=[0],modality_keys=list(modality['video'])),
    'state':ModalityConfig(delta_indices=[0],modality_keys=list(slices)),
    'action':ModalityConfig(delta_indices=list(range(16)),modality_keys=list(slices)),
    'language':ModalityConfig(delta_indices=[0],modality_keys=['annotation.human.task_description']),
}
loader=LeRobotEpisodeLoader(view,configs,video_backend='ffmpeg')
sources=json.loads((source/'meta/source_episodes.json').read_text())
assert len(loader)==len(sources)
frames=0
for i,ep in enumerate(sources):
    df=loader[i]
    assert len(df)==ep['training_frames']
    for kind in ['state','action']:
        for name,(lo,hi) in slices.items():
            values=np.vstack(df[kind+'.'+name])
            assert values.shape==(len(df),hi-lo) and np.isfinite(values).all()
    assert all(v==ep['instruction'] for v in df['language.annotation.human.task_description'])
    for cam,shape in [('main',(480,640,3)),('wrist_left',(240,320,3)),('wrist_right',(240,320,3))]:
        for image in df['video.'+cam]:assert np.asarray(image).shape==shape
    frames+=len(df)
    print(ep['run'],len(df),'GR00T frames checked',flush=True)
result={'loader':'GR00T LeRobotEpisodeLoader','commit':'23ace64f17aa5015259b8609d371eb61a357c776','episodes':len(loader),'frames':frames,'video_backend':'ffmpeg','stats_from':str(a.stats_from.resolve()),'scope':'Native episode loader and modality slicing; full training environment and processor checks remain separate.'}
(view/'meta/groot_loader_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
