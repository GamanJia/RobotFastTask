"""Freeze and audit 52 new Seen short-top training episodes, with old validation held out."""
import collections
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / 'runs/fast_manipulation/e15d/11-11_new800_clearance'
OUT = ROOT / 'runs/fast_manipulation/pi05_d65_new52_20261112'


def bucket(seed):
    return int(hashlib.sha256(f'ur3-c-split-v1:{seed}'.encode()).hexdigest(), 16) % 10


def main():
    OUT.mkdir(exist_ok=True)
    snapshot = OUT / 'accepted_snapshot.json'
    if not snapshot.exists():
        snapshot.write_bytes((BATCH / 'accepted800.json').read_bytes())
    source = json.loads(snapshot.read_text())
    old_train = json.loads((ROOT / 'data/lerobot/d_clearance52_20261111_train/meta/source_episodes.json').read_text())
    old_val = json.loads((ROOT / 'data/lerobot/d_clearance52_20261111_validation/meta/source_episodes.json').read_text())
    old_seeds = {e['seed'] for e in old_train + old_val}
    candidates = sorted((e for e in source['episodes'] if e['category'] == 'Top_Short'
                         and e['body_coverage'] >= .65 and e['seed'] not in old_seeds
                         and bucket(e['seed']) != 0), key=lambda e: e['seed'])
    if len(candidates) < 52:
        raise ValueError(f'Only {len(candidates)} new training-eligible episodes; need 52')
    episodes = []
    for row in candidates[:52]:
        run = ROOT / 'runs/fast_manipulation/Top_Short_d' / row['run']
        report = json.loads((run / 'report.json').read_text())
        assert row['grade'] == 'accepted' and report['final_phase'] == 'done'
        assert not report.get('bad_start', False)
        assert report['gripper_clearance_version'] == 'd_clearance_v3'
        assert 'Top_Short_Seen_' in row['asset_source']
        body = json.loads((run / 'body.json').read_text())
        assert body['body_coverage'] >= .65 and abs(body['body_coverage'] - row['body_coverage']) < 1e-7
        log = (run / 'run.log').read_text(errors='replace')
        assert not any(s in log for s in ['Deformable surface contact buffer overflow', 'CUDA error:', 'CUDA out of memory'])
        with np.load(run / 'final_cloth.npz') as z:
            assert np.isfinite(z['positions']).all()
        with np.load(run / 'gripper_clearance.npz') as z:
            ticks = z['physics_tick']; clearance = z['clearance_m']
            assert len(ticks) and np.all(np.diff(ticks) == 1)
            assert not np.isnan(clearance).any() and not np.isneginf(clearance).any()
            minimum = float(clearance.min())
            assert minimum >= .001 and abs(minimum - row['min_gripper_clearance_m']) < 1e-8
        with np.load(run / 'joints.npz') as z:
            ft, ct = z['frame_tick'], z['cmd_tick']
            assert np.all(np.diff(ft) == 3) and np.all(np.diff(ct) > 0)
            idx = np.searchsorted(ct, ft, side='right') - 1
            assert idx.min() >= 0 and z['q'].shape == (len(ft), 2, 10)
            # Pre-recording settle commands have unset width sentinels. Audit every
            # recorded state and its matched command; never export those sentinels.
            assert np.isfinite(z['q']).all()
            assert all(np.isfinite(z[k][idx]).all() for k in ['q_cmd', 'width_cmd'])
            dt = float(z['dt_s']); assert abs(dt - 1/90) < 1e-8
            times = (ft - int(z['settle_steps'])) * dt
            keep = int((times <= row['done_s'] + .00051).sum())
            assert 0 < keep < len(ft) and keep == row['training_frames']
            raw = len(ft); first_time = float(times[0])
        cameras = {}
        for cam, dims in [('main', (640, 480)), ('wrist_left', (320, 240)), ('wrist_right', (320, 240))]:
            path = run / (cam + '.mp4')
            result = subprocess.check_output([str(ROOT / 'env/local/bin/ffprobe'), '-v', 'error', '-threads', '1',
                '-select_streams', 'v:0', '-count_frames', '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_frames',
                '-of', 'json', str(path)], timeout=60)
            stream, = json.loads(result)['streams']
            assert (stream['width'], stream['height']) == dims and int(stream['nb_read_frames']) == raw
            num, den = map(int, stream['avg_frame_rate'].split('/')); assert num == 30 * den
            cameras[cam] = str(path.relative_to(ROOT))
        episodes.append(dict(run=str(run.relative_to(ROOT)), garment=row['garment'], asset_source=row['asset_source'],
            asset_split='seen', seed=row['seed'], done_s=row['done_s'], body_coverage=row['body_coverage'], raw_frames=raw,
            training_frames=keep, trim_after_s=row['done_s'], first_frame_belt_time_s=first_time, camera_paths=cameras,
            command_alignment='latest cmd_tick <= frame_tick', instruction='flatten the garment on the conveyor',
            dataset_variant=row['dataset_variant'], min_gripper_clearance_m=minimum, acceptance_grade='coarse_plus_coverage65',
            original_label=row['label'], stall_s=row.get('stall_s')))
        print(f'AUDITED {len(episodes)}/52 {row["run"]} coverage={row["body_coverage"]}', flush=True)
    assert len({e['seed'] for e in episodes}) == 52
    assert not {e['seed'] for e in episodes} & old_seeds
    manifest = dict(errors=[], episodes=episodes, dataset_variant='D_clearance_v3', split='train',
        acceptance_policy=dict(body_coverage_min=.65, min_gripper_clearance_m=.001, requires_done=True,
            selection='first 52 new eligible seeds; preserve original global hash validation holdout'),
        snapshot_utc=source['status']['updated_utc'], old_training_reused=False,
        note='52 actual training episodes; original six validation episodes remain separate. No 10mm threshold was authorized.')
    (OUT / 'train_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (OUT / 'validation_manifest.json').write_text(json.dumps(dict(errors=[], episodes=old_val, split='validation',
        note='Unchanged original six held-out validation episodes; never used for training or normalization.'), indent=2) + '\n')
    summary = dict(training_episodes=52, validation_episodes=len(old_val), train_frames=sum(e['training_frames'] for e in episodes),
        garments=dict(collections.Counter(e['garment'] for e in episodes)),
        body_coverage_min=min(e['body_coverage'] for e in episodes),
        body_coverage_mean=sum(e['body_coverage'] for e in episodes)/52,
        min_gripper_clearance_m=min(e['min_gripper_clearance_m'] for e in episodes),
        clearance_below_10mm=[e['run'] for e in episodes if e['min_gripper_clearance_m'] < .01],
        old_episode_overlap=0, source_snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        validation_limit='Original validation has only one episode >=65%; retained for historical comparability, not a quality-matched benchmark.')
    (OUT / 'selection_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
