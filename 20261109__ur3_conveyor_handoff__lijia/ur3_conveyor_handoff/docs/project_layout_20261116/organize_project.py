"""Normalize this user's retained training project without changing file bytes.

Shared collection code/data remain in place. Every moved public path receives
a relative compatibility symlink. No training or inference is performed.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
AUDIT = ROOT / 'docs/project_cleanup_20261116'
RUNS = ROOT / 'runs/fast_manipulation'
os.sched_setaffinity(0, {32})
assert json.loads((AUDIT / 'final_verification.json').read_text())['status'] == 'PASS'
assert json.loads((ROOT / 'EXPERIMENT_RECOVERY.json').read_text())['automatic_resume_allowed'] is False
assert not (OUT / 'relocation_receipts.jsonl').exists()


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def relative(p):
    return str(p.relative_to(ROOT))


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


old_run = RUNS / 'pi05_d65_new52_20261112'
new_run = ROOT / 'experiments/fullparameter/best_2000'
old_release = RUNS / 'best_model_delivery_20261114'
new_release = ROOT / 'releases/best_model_2000'
experiment_name = 'full_new52_cov65_s42_lr1e5_bs3_fsdp3'
operations = [
    (old_run, new_run),
    (new_run / 'checkpoints/pi05_ur3_d_full' / experiment_name / '2000', ROOT / 'models/pi05/fullparameter/2000'),
    (new_run / 'experiments' / experiment_name, new_run / 'training'),
    (ROOT / 'data/lerobot/d65_new52_20261112_train', ROOT / 'data/train'),
    (ROOT / 'data/lerobot/d_clearance52_20261111_validation', ROOT / 'data/validation'),
    (ROOT / 'data/lerobot/pi05_d65_new52_20261112_assets', ROOT / 'data/normalization/pi05_fullparameter'),
    (ROOT / 'code/policies/train_d_pi05.py', ROOT / 'train/fullparameter/train_pi05.py'),
    (ROOT / 'code/policies/openpi_ur3_c.py', ROOT / 'train/fullparameter/openpi_ur3_c.py'),
    (ROOT / 'code/policies/sharded_train_init.py', ROOT / 'train/fullparameter/sharded_train_init.py'),
    (old_release, new_release),
    (new_release / 'ur3_best_model_2000_20261114_v2', new_release / 'package'),
    (new_release / 'ur3_best_model_2000_20261114_v2.tar.zst', new_release / 'best_model_2000.tar.zst'),
    (new_release / 'ur3_best_model_2000_20261114_v2.tar.zst.sha256', new_release / 'best_model_2000.tar.zst.sha256'),
    (new_release / 'packaging_complete_v2.json', new_release / 'metadata/publication.json'),
    (new_release / 'final_delivery_check_v2.json', new_release / 'metadata/verification.json'),
    (RUNS / 'hf_clothingdata_20261114', ROOT / 'releases/huggingface_clothingdata'),
    (AUDIT / 'research_records.json', ROOT / 'experiments/history/records.json'),
]
plan = {'root': str(ROOT), 'created_utc': datetime.now(timezone.utc).isoformat(),
        'moves': [{'from': relative(src), 'to': relative(dst), 'keep_old_path_alias': True} for src, dst in operations],
        'protected_collection_roots': ['code/fast_manipulation', 'code/UR3_Conveyor_Scene', 'code/scripts', 'data/fast_manipulation',
            'runs/fast_manipulation/e15b', 'runs/fast_manipulation/e15c', 'runs/fast_manipulation/e15d',
            '/data1/zw/robotics/llj/qjl', '/data1/zw/robotics/llj/qjl_data'],
        'algorithm_changes': False, 'experiment_status': 'PAUSED'}
save('relocation_plan.json', plan)
receipts = []
with (OUT / 'relocation_receipts.jsonl').open('x') as stream:
    for src, dst in operations:
        assert src.exists() and not src.is_symlink(), src
        assert not dst.exists() and not dst.is_symlink(), dst
        assert src.is_relative_to(ROOT) and dst.is_relative_to(ROOT)
        assert 'qjl' not in relative(src).lower() and 'qjl' not in relative(dst).lower()
        previous = src.stat()
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        src.symlink_to(os.path.relpath(dst, src.parent), target_is_directory=dst.is_dir())
        current = dst.stat()
        assert (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) == (previous.st_dev, previous.st_ino, previous.st_size, previous.st_mtime_ns)
        assert src.resolve() == dst.resolve()
        entry = {'from': relative(src), 'to': relative(dst), 'inode': current.st_ino,
                 'old_path_alias': os.readlink(src), 'utc': datetime.now(timezone.utc).isoformat()}
        stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
        stream.flush()
        receipts.append(entry)

# Keep only useful publication receipts; retire obsolete packaging attempts.
obsolete = []
for p in list(new_release.iterdir()):
    if p.is_file() and not p.is_symlink() and p.name not in ['best_model_2000.tar.zst', 'best_model_2000.tar.zst.sha256']:
        assert p.suffix in ['.json', '.log'], p
        obsolete.append({'path': relative(p), 'bytes': p.stat().st_size, 'sha256': sha(p)})
        p.unlink()
save('obsolete_packaging_files_deleted.json', obsolete)
# The digest stays unchanged; update the filename printed by sha256sum.
checksum = new_release / 'best_model_2000.tar.zst.sha256'
checksum.write_text(checksum.read_text().split()[0] + '  best_model_2000.tar.zst\n')

for path, target in [
    (ROOT / 'models/best', ROOT / 'models/pi05/fullparameter/2000'),
    (ROOT / 'eval/best_model_2000', new_release / 'package/evaluation'),
    (ROOT / 'data/recordings', new_release / 'package/recordings'),
]:
    assert not path.exists() and not path.is_symlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(os.path.relpath(target, path.parent), target_is_directory=True)

overview = ROOT / 'docs/scene_and_expert_collection.md'
assert not overview.exists()
overview.write_bytes((ROOT / 'README.md').read_bytes())
save('relocation_result.json', {'status': 'MOVED_PENDING_VERIFICATION', 'moves': len(receipts),
     'obsolete_packaging_files_deleted': len(obsolete), 'algorithm_changes': False,
     'experiment_status': 'PAUSED', 'utc': datetime.now(timezone.utc).isoformat()})
print(json.dumps({'moves': len(receipts), 'obsolete_packaging_files_deleted': len(obsolete), 'status': 'MOVED_PENDING_VERIFICATION'}, ensure_ascii=False))
