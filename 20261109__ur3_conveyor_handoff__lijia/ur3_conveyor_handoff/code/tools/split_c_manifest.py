"""Split audited C source manifest by LeHome asset membership and globally disjoint seeds.
A fixed hash bucket retains about10% of Seen clean episodes for offline validation.
Unseen expert episodes are provenance-only heldout references, not closed-loop test scores.
"""
import argparse,hashlib,json,collections
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
m=json.loads(a.manifest.read_text());assert not m['errors'],'Audit has failures'
a.output.mkdir(parents=True,exist_ok=True)
splits={'train':[],'validation':[],'unseen_expert_reference':[],'unknown_asset':[]}
seen=set()
for e in m['episodes']:
 key=(e['asset_source'],e['seed'])
 if key in seen:raise ValueError(f'Duplicate asset+seed: {key}')
 seen.add(key)
 if e['asset_split']=='unseen':target='unseen_expert_reference'
 elif e['asset_split']!='seen':target='unknown_asset'
 else:
  bucket=int(hashlib.sha256(f'ur3-c-split-v1:{e["seed"]}'.encode()).hexdigest(),16)%10
  target='validation' if bucket==0 else 'train'
 splits[target].append(e)
train_seeds={e['seed'] for e in splits['train']};val_seeds={e['seed'] for e in splits['validation']};assert not train_seeds&val_seeds
summary={'policy':'LeHome asset membership; sha256 ur3-c-split-v1:<seed> modulo10==0 means validation','validation_fraction_target':.1,'counts':{},'note':'Unseen expert references are excluded from training. Closed-loop tests need fresh seeds and all outcomes. Empty or small validation sets are provisional until full collection.'}
for name,episodes in splits.items():
 export=dict(m,episodes=episodes,verified_clean=len(episodes),split=name)
 (a.output/(name+'.json')).write_text(json.dumps(export,ensure_ascii=False,indent=2)+'\n')
 summary['counts'][name]={'episodes':len(episodes),'garments':dict(collections.Counter(e['garment'] for e in episodes)),'seeds':sorted({e['seed'] for e in episodes})}
(a.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,ensure_ascii=False))
