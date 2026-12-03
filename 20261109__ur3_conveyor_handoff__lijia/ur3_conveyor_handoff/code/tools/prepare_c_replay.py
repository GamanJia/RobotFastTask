"""Prepare pure 14-action replays using the source episode's seeded initialization.

Surface-cloth runtime position resets are unsupported; default to the original
cloth, seed and crumpling procedure, with the documented physics randomness.
"""
import argparse,json,shlex,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('dataset',type=Path);p.add_argument('--output',required=True,type=Path)
p.add_argument('--episode-index',type=int,nargs='+',help='Only prepare these exported episode indices')
p.add_argument('--initialize-from-state',action='store_true',help='Create the cloth scene from its saved snapshot')
a=p.parse_args();root=Path(__file__).resolve().parents[2]
if a.initialize_from_state:
    p.error('Snapshot initialization was a historical diagnostic; surface-cloth position reset is unsupported. Use default source-seeded initialization.')
a.output.mkdir(parents=True,exist_ok=True)
sources=json.loads((a.dataset/'meta/source_episodes.json').read_text())
if a.episode_index is not None:
    selected=set(a.episode_index)
    assert selected <= {e['episode_index'] for e in sources},'Unknown exported episode index'
    sources=[e for e in sources if e['episode_index'] in selected]
jobs=[];records=[]
for e in sources:
    source=root/e['run'];checkpoint=source/'belt_start_state.npz'
    if a.initialize_from_state:
        assert checkpoint.is_file(),checkpoint
    lines=[line for f in source.parent.glob('jobs_*.txt') for line in f.read_text().splitlines() if line.startswith(source.name+' ')]
    assert len(lines)==1,(source,lines)
    i=e['episode_index']
    actions=np.vstack(pd.read_parquet(a.dataset/f'data/chunk-{i//1000:03d}/episode_{i:06d}.parquet')['action']).astype(np.float32)
    assert actions.shape==(e['training_frames'],14) and np.isfinite(actions).all()
    name=f"{e['garment']}_replay_s{e['seed']}"
    target=(a.output/(name+'_actions.npz')).resolve()
    np.savez_compressed(target,actions=actions,fps=30,start_time_s=e['first_frame_belt_time_s'])
    # Trimming removes the passive video tail from training actions. Replay
    # still needs the same two-second physical settling time as the reference
    # expert run before final cloth coverage is compared.
    args=shlex.split(lines[0])[1:]+['--replay-actions',str(target),'--after','2.0']
    if a.initialize_from_state:
        args+=['--replay-state',str(checkpoint.resolve()),'--replay-initialize-state']
    assert all(not any(c.isspace() for c in arg) for arg in args),'e15_batch list requires arguments without whitespace'
    jobs.append(name+' '+' '.join(args))
    record=dict(name=name,source_episode=e,actions=str(target),
                initialization='checkpoint_diagnostic' if a.initialize_from_state else 'source_seeded',
                source_job_line=lines[0],
                source_report_sha256=hashlib.sha256((source/'report.json').read_bytes()).hexdigest())
    if checkpoint.is_file():
        record.update(checkpoint=str(checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    records.append(record)
(a.output/'jobs.txt').write_text('\n'.join(jobs)+'\n')
(a.output/'source_episodes.json').write_text(json.dumps(records,indent=2)+'\n')
print('Prepared',len(jobs),'pure-action replay jobs at',a.output)
