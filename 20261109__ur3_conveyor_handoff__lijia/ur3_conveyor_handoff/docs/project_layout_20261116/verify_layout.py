"""Check relocated files and aliases without importing a model framework."""
from pathlib import Path
from datetime import datetime, timezone
import ast
import hashlib
import importlib.machinery
import json
import os
import runpy

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
AUDIT = ROOT / 'docs/project_cleanup_20261116'
os.sched_setaffinity(0, {32})


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


plan = json.loads((OUT / 'relocation_plan.json').read_text())
for move in plan['moves']:
    old, new = ROOT / move['from'], ROOT / move['to']
    assert old.is_symlink() and old.resolve() == new.resolve(), move
    assert not os.readlink(old).startswith('/'), old

invariants = json.loads((AUDIT / 'retained_file_invariants.json').read_text())
for record in invariants:
    p = ROOT / record['path']
    if 'symlink' in record:
        assert p.is_symlink() and os.readlink(p) == record['symlink'], p
    else:
        st = p.stat()
        assert (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) == (record['dev'], record['inode'], record['size'], record['mtime_ns']), p
code = json.loads((AUDIT / 'retained_code_sha256.json').read_text())
for record in code:
    assert sha(ROOT / record['path']) == record['sha256'], record['path']
shared = json.loads((AUDIT / 'protected_other_project_code_sha256.json').read_text())
for record in shared:
    assert sha(Path(record['path'])) == record['sha256'], record['path']

# Validate root calculation and import lookup; do not execute GPU/ML imports.
trainer = ROOT / 'train/fullparameter/train_pi05.py'
assert trainer.resolve().parents[2] == ROOT
for p in trainer.parent.glob('*.py'):
    ast.parse(p.read_text(), filename=str(p))
module_checks = {}
for module, parent in [
    ('train_d_pi05', ROOT / 'code/policies'),
    ('openpi_ur3_c', ROOT / 'code/policies'),
    ('sharded_train_init', ROOT / 'code/policies'),
    ('train_pi05', ROOT / 'train/fullparameter'),
    ('openpi_ur3_c', ROOT / 'train/fullparameter'),
    ('sharded_train_init', ROOT / 'train/fullparameter'),
]:
    spec = importlib.machinery.PathFinder.find_spec(module, [str(parent)])
    assert spec is not None and Path(spec.origin).is_file(), (module, parent)
    module_checks[str(parent.relative_to(ROOT)) + '/' + module] = str(Path(spec.origin).resolve().relative_to(ROOT))
for split, episodes, frames in [('train', 52, 8944), ('validation', 6, 1004)]:
    p = ROOT / 'data' / split
    info = json.loads((p / 'meta/info.json').read_text())
    assert info['total_episodes'] == episodes and info['total_frames'] == frames
    loader = ROOT / 'data/loader_views/local' / split
    assert loader.resolve() == p.resolve()
    assert json.loads((loader / 'meta/info.json').read_text()) == info
provenance = json.loads((ROOT / 'data/normalization/pi05_fullparameter/statistics_provenance.json').read_text())
assert Path(provenance['train_dataset']).resolve() == (ROOT / 'data/train').resolve()

index = json.loads((ROOT / 'PROJECT_INDEX.json').read_text())
for key, value in index.items():
    if key not in ['experiment_status', 'automatic_resume_allowed']:
        assert (ROOT / value).exists(), (key, value)
for p in [ROOT / 'models/best', ROOT / 'eval/best_model_2000', ROOT / 'data/recordings', ROOT / 'data/loader_views']:
    assert p.is_symlink() and p.exists() and not os.readlink(p).startswith('/'), p
assert sorted(p.name for p in (ROOT / 'models/pi05/fullparameter').iterdir()) == ['2000']
assert (ROOT / 'models/best/train_state').is_dir()
assert len(list((ROOT / 'eval/best_model_2000').rglob('*.mp4'))) == 30
assert len(list((ROOT / 'data/recordings').rglob('*.mp4'))) == 227
release = ROOT / 'releases/best_model_2000'
runpy.run_path(str(release / 'package/verify_delivery.py'), run_name='__main__')
expected = (release / 'best_model_2000.tar.zst.sha256').read_text().split()[0]
assert sha(release / 'best_model_2000.tar.zst') == expected
pause = json.loads((ROOT / 'EXPERIMENT_RECOVERY.json').read_text())
assert pause['status'] == 'USER_PAUSED_AUTHORIZATION_CLOSED' and pause['automatic_resume_allowed'] is False
result = {'status': 'PASS', 'utc': datetime.now(timezone.utc).isoformat(),
          'moves_with_working_relative_compatibility_aliases': len(plan['moves']),
          'retained_model_dataset_delivery_files_unchanged': len(invariants),
          'retained_code_sha256_pass': len(code),
          'protected_qjl_and_collector_source_sha256_pass': len(shared),
          'import_paths': module_checks, 'canonical_loader_aliases': 'PASS',
          'train_episodes': 52, 'validation_episodes': 6,
          'expert_recordings': 227, 'evaluation_mp4': 30,
          'sealed_delivery_manifest': 'PASS', 'sealed_archive_sha256': expected,
          'algorithm_changes': False, 'experiment_status': 'PAUSED'}
(OUT / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
moved = json.loads((OUT / 'relocation_result.json').read_text())
moved['status'] = 'COMPLETE_VERIFIED'
moved['verification'] = str((OUT / 'verification.json').relative_to(ROOT))
(OUT / 'relocation_result.json').write_text(json.dumps(moved, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
