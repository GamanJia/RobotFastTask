"""Write disjoint Seen train/validation lists and Unseen expert references.

Labels and cleaning thresholds are unchanged. All clean rows remain in a
separate gallery/reference list; the training list excludes Unseen assets.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('labels', type=Path)
p.add_argument('--output-dir', type=Path, required=True)
p.add_argument('--version', required=True)
p.add_argument('--reference-only', action='store_true', help='Diagnostic batch: no training/validation entries')
a = p.parse_args()
root = Path(__file__).resolve().parents[2]
with a.labels.open() as f:
    reader = csv.DictReader(f, delimiter='\t')
    columns = reader.fieldnames
    rows = [row for row in reader if row['label'] == 'clean']
groups = {name: [] for name in ['clean_all', 'train_clean', 'validation_clean', 'unseen_clean_reference', 'seen_clean_reference']}
cache = {}
for row in rows:
    path = Path(row['run'])
    candidates = [path] if path.is_absolute() else [root/path, root/'runs/fast_manipulation'/path]
    run = next((d for d in candidates if (d/'report.json').is_file()), None)
    if run is None:
        raise ValueError(f'Cannot locate completed run: {path}')
    report = json.loads((run/'report.json').read_text())
    garment = Path(report['garment'])
    if not garment.exists():
        marker = '/data/fast_manipulation/'
        if marker not in str(garment):
            raise ValueError(f'Cannot relocate garment: {garment}')
        garment = root/'data/fast_manipulation'/str(garment).split(marker, 1)[1]
    if garment not in cache:
        cache[garment] = json.loads((garment/'keypoints.json').read_text())['source']
    source = cache[garment]
    groups['clean_all'].append(row)
    if '_Unseen_' in source:
        groups['unseen_clean_reference'].append(row)
    elif '_Seen_' in source:
        if a.reference_only:
            groups['seen_clean_reference'].append(row)
        else:
            bucket = int(hashlib.sha256(f'ur3-c-split-v1:{int(row["seed"])}'.encode()).hexdigest(), 16) % 10
            groups['validation_clean' if bucket == 0 else 'train_clean'].append(row)
    else:
        raise ValueError(f'Unknown asset membership: {source}')
assert not {r['seed'] for r in groups['train_clean']} & {r['seed'] for r in groups['validation_clean']}
a.output_dir.mkdir(parents=True, exist_ok=True)
for name, selected in groups.items():
    destination = a.output_dir/f'{name}_{a.version}.tsv'
    temporary = destination.with_suffix('.tmp')
    with temporary.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(selected)
    temporary.replace(destination)
summary = {'labels': str(a.labels), 'reference_only': a.reference_only,
           'counts': {k: len(v) for k, v in groups.items()},
           'train_garments': dict(collections.Counter(r['shirt'] for r in groups['train_clean'])),
           'note': 'Unseen rows are expert references, not closed-loop test scores. Training and validation use the same global seed hash as split_c_manifest.py.'}
(a.output_dir/f'clean_split_{a.version}.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps(summary))
