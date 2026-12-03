"""Verify actual recordings and build a local video gallery; CPU only."""
import datetime
import html
import json
import os
from pathlib import Path
import subprocess

import cv2
import imageio.v2 as imageio
import numpy as np

from analyze_pi05_test_comparison import analyze_episode
from e15b_body import cells, garment
from render_d_pi05_all6 import render_views

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/fast_manipulation/pi05_d65_new52_20261112/visualization_20261113'


def read(path):
    return json.loads(path.read_text())


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Video processing must not load a GPU'
    os.environ['IMAGEIO_FFMPEG_EXE'] = str(ROOT / 'env/local/bin/ffmpeg')
    cv2.setNumThreads(1)
    proposal = read(OUT / 'proposed_protocol.json')
    rows = []
    for episode in proposal['episodes']:
        directory = OUT / 'full' / f"{episode['garment']}_s{episode['seed']}"
        if not (directory / 'body.json').exists():
            continue
        report = read(directory / 'report.json')
        policy = report['learned_policy']
        launch = read(directory / 'launch.json')
        assert not report['bad_start'] and report['seed'] == episode['seed']
        assert policy['checkpoint_step'] == 2000 and policy['experiment'] == proposal['model']['experiment']
        assert launch['checkpoint'] == proposal['model']['checkpoint']
        assert policy['model_kind'] == 'full' and policy['executor_version'] == 'gripper_hysteresis_and_clearance_v3'
        assert policy['action_noise_seed'] == 20261111 + episode['seed']
        assert policy['execute_steps_per_query'] == 5 and policy['queries'] == 48
        assert not policy['expert_controller_used'] and not policy['expert_grasp_targets_used']
        assert report['runtime_provenance']['environment_source_sha256_at_import'] == proposal['environment_snapshot_sha256']
        cameras = {}
        for camera in ('overview', 'main', 'wrist_left', 'wrist_right'):
            video = directory / (camera + '.mp4')
            probe = json.loads(subprocess.check_output([str(ROOT / 'env/local/bin/ffprobe'), '-v', 'error',
                    '-select_streams', 'v:0', '-count_frames', '-show_entries',
                    'stream=codec_name,width,height,avg_frame_rate,nb_read_frames', '-of', 'json', str(video)]))['streams'][0]
            assert probe['codec_name'] == 'h264' and probe['avg_frame_rate'] == '30/1'
            # Recording starts after the settled boundary, so the established
            # 10-second recorder produces 299 frames rather than including t=0.
            expected_frames = round(report['seconds'] * 30)
            assert expected_frames - 1 <= int(probe['nb_read_frames']) <= expected_frames
            cameras[camera] = dict(probe, path=str(video.relative_to(OUT)))
        assert len({v['nb_read_frames'] for v in cameras.values()}) == 1
        video, frames = render_views(directory, episode, checkpoint_step=2000, model_kind='full')
        measured = analyze_episode(directory, 'full', episode['seed'])
        flat, body, _ = garment(report['garment'])
        with np.load(directory / 'belt_start_state.npz') as initial:
            initial_coverage = cells(initial['nodal_state'][0, body, :3]) / cells(flat[body])
        final_coverage = read(directory / 'body.json')['body_coverage']
        left = sum(e['event'] == 'attach' and e.get('nodes', 0) >= 3 and e['arm'] == 'Left' for e in report['attach_log'])
        right = sum(e['event'] == 'attach' and e.get('nodes', 0) >= 3 and e['arm'] == 'Right' for e in report['attach_log'])
        guards = read(directory / 'policy_clearance_guard.json')
        row = dict(measured, video=str(video.relative_to(OUT)), cameras=cameras, checkpoint_step=2000,
                   frames=frames, duration_s=frames / 30, initial_body_coverage=initial_coverage,
                   final_body_coverage=final_coverage, body_coverage_gain=final_coverage - initial_coverage,
                   left_grasp_events=left, right_grasp_events=right, guard_interventions=len(guards),
                   on_belt_fraction=report['on_belt_fraction'], source_sha256=proposal['environment_snapshot_sha256'])
        rows.append(row)
        panels = []
        with imageio.get_reader(str(video), format='ffmpeg') as capture:
            for second in (0, 4, 8):
                frame = cv2.cvtColor(capture.get_data(second * 30), cv2.COLOR_RGB2BGR)
                frame = cv2.resize(frame, (800, 296))
                cv2.putText(frame, f't={second}s', (12, 55), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2)
                panels.append(frame)
        assert cv2.imwrite(str(directory / 'storyboard.jpg'), np.vstack(panels))
        print('VIDEO_VERIFIED', episode['seed'], frames, flush=True)
    summary = dict(episodes=len(rows), target=6,
                   episodes_with_any_grasp=sum(r['left_grasp_events'] + r['right_grasp_events'] > 0 for r in rows),
                   episodes_with_simultaneous_grasp=sum(r['simultaneous_hold_s'] > 0 for r in rows),
                   mean_initial_body_coverage=float(np.mean([r['initial_body_coverage'] for r in rows])) if rows else None,
                   mean_final_body_coverage=float(np.mean([r['final_body_coverage'] for r in rows])) if rows else None,
                   mean_body_coverage_gain=float(np.mean([r['body_coverage_gain'] for r in rows])) if rows else None,
                   minimum_actual_clearance_mm=min((r['min_actual_clearance_mm'] for r in rows), default=None),
                   guard_interventions=sum(r['guard_interventions'] for r in rows))
    montage = None
    if len(rows) == 6:
        playlist = OUT / 'all6_playlist.txt'
        playlist.write_text(''.join(f"file '{r['video']}'\n" for r in rows))
        montage = OUT / 'latest_model_all6.mp4'
        subprocess.run([str(ROOT / 'env/local/bin/ffmpeg'), '-v', 'error', '-y', '-f', 'concat', '-safe', '0',
                        '-i', str(playlist), '-c', 'copy', '-movflags', '+faststart', str(montage)],
                       check=True, timeout=120)
        probe = json.loads(subprocess.check_output([str(ROOT / 'env/local/bin/ffprobe'), '-v', 'error',
                '-select_streams', 'v:0', '-count_frames', '-show_entries', 'stream=nb_read_frames',
                '-of', 'json', str(montage)]))['streams'][0]
        assert int(probe['nb_read_frames']) == sum(r['frames'] for r in rows)
        boards = [cv2.resize(cv2.imread(str(OUT / 'full' / f"{r['garment']}_s{r['seed']}" / 'storyboard.jpg')),
                             (400, 444)) for r in rows]
        assert cv2.imwrite(str(OUT / 'all6_storyboard.jpg'),
                           np.vstack([np.hstack(boards[:3]), np.hstack(boards[3:])]))
    result = dict(status='COMPLETE' if len(rows) == 6 else 'PARTIAL',
                  updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  model=proposal['model'], summary=summary, episodes=rows,
                  montage=str(montage.relative_to(OUT)) if montage else None,
                  limitations=['Six Seen garment seeds, no Unseen garment claim.',
                               'Physics initialization is stochastic; same seeds do not establish identical cloth initial states.',
                               'Attachment/coverage are component metrics; no full-task success threshold was specified.',
                               'All cases use the common clearance/gripper executor. Actual geometric clearance is reported with intervention counts.',
                               'Actual simulation recordings of model actions; no teacher actions are used during policy execution.'])
    (OUT / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    cards = []
    for row in rows:
        cams = ' · '.join(f'<a href="{html.escape(c["path"])}">{label}</a>' for label, c in zip(
            ('总览', '主视角', '左腕', '右腕'), row['cameras'].values()))
        cards.append(f'''<section><h2>{row['garment']} · seed {row['seed']}</h2>
<video controls preload="metadata" src="{html.escape(row['video'])}"></video>
<p>衣身展开率 {row['initial_body_coverage']*100:.1f}% → {row['final_body_coverage']*100:.1f}% ·
左/右抓持事件 {row['left_grasp_events']}/{row['right_grasp_events']} · 双手同时保持 {row['simultaneous_hold_s']:.2f}秒 ·
最小夹爪净空 {row['min_actual_clearance_mm']:.2f}毫米 · 防碰带修正 {row['guard_interventions']}次</p>
<p>原始视频：{cams} · <a href="full/{row['garment']}_s{row['seed']}/storyboard.jpg">过程截图</a></p></section>''')
    montage_html = ('<section><h2>全部6例连续演示</h2><video controls preload="metadata" src="latest_model_all6.mp4"></video>'
                    '<p><a href="latest_model_all6.mp4" download>下载完整演示 MP4</a> · '
                    '<a href="all6_storyboard.jpg">全部案例过程截图</a> · 按预定顺序保留全部案例</p></section>') if montage else ''
    coverage_html = (f"<p>平均衣身展开率 {summary['mean_initial_body_coverage']*100:.1f}% → "
                     f"{summary['mean_final_body_coverage']*100:.1f}%（增加 "
                     f"{summary['mean_body_coverage_gain']*100:.1f} 个百分点）；"
                     f"最小夹爪净空 {summary['minimum_actual_clearance_mm']:.2f} 毫米。</p>") if rows else ''
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>UR3 新52条模型 · 2000步视频演示</title><style>
body{{font:16px/1.7 system-ui,sans-serif;background:#f3f6fa;color:#172333;max-width:1200px;margin:30px auto;padding:0 20px}}
section{{background:white;border-radius:12px;padding:20px;margin:25px 0}}video{{width:100%;background:#000}}a{{color:#185ba5}}
</style><h1>UR3 新52条模型 · 第2000步视频演示</h1>
<p>已核验 {len(rows)}/6 个案例。总览与主相机同步播放，原始四路相机可单独打开。每段包含8秒策略控制和2秒后续观察。</p>
<p>这些是模型在Isaac Sim中的闭环录像。衣物属于Seen，6个种子未用于本模型训练或选检查点。保留全部案例；抓持与展开率不等于完整任务成功率。</p>
<p><a href="results.json">完整指标</a> · <a href="proposed_protocol.json">执行方案</a> · <a href="../training_report/index.html">训练结果</a></p>
<p>至少一手抓持 {summary['episodes_with_any_grasp']}/{len(rows)}；双手同时保持 {summary['episodes_with_simultaneous_grasp']}/{len(rows)}。</p>
{coverage_html}{montage_html}{''.join(cards)}</html>'''
    (OUT / 'index.html').write_text(document)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
