"""Stage the selected native-CFM model and its exact data/evidence; archive on CPU."""
import datetime
import hashlib
import html
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from xml.etree import ElementTree

from archive_staged_delivery import create_verified_archive
from stage_report_document import make_docx

ROOT=Path(__file__).resolve().parents[2]
TRAIN=ROOT/'runs/fast_manipulation/pi05_d65_new52_20261112'
EVAL=ROOT/'runs/fast_manipulation/pi05_tcp500_final_20261113'
OUT=ROOT/'runs/fast_manipulation/best_model_delivery_20261114'
NAME='ur3_best_model_2000_20261114'
PAYLOAD=OUT/NAME
ARCHIVE=OUT/(NAME+'.tar.zst')
EXP='full_new52_cov65_s42_lr1e5_bs3_fsdp3'
CHECKPOINT=TRAIN/'checkpoints/pi05_ur3_d_full'/EXP/'2000'
ORIGINS={}


def read(p):return json.loads(p.read_text())


def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(p)


def progress(phase,**fields):
    v=dict(phase=phase,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),**fields)
    save(OUT/'packaging_progress.json',v);print(json.dumps(v,ensure_ascii=False),flush=True)


def stage_file(source,target,hardlink=False):
    source=source.resolve(strict=True);target.parent.mkdir(parents=True,exist_ok=True)
    assert not target.exists(),target
    if hardlink:
        try:os.link(source,target)
        except OSError:shutil.copy2(source,target)
    else:shutil.copy2(source,target)
    ORIGINS[str(target.relative_to(PAYLOAD))]=str(source)


def stage_tree(source,target,hardlink=False):
    assert source.is_dir(),source
    for p in sorted(source.rglob('*')):
        if '__pycache__' in p.parts or p.suffix=='.pyc':continue
        if p.is_file():stage_file(p,target/p.relative_to(source),hardlink)


def digest_file(path):
    before=path.stat();digest=hashlib.sha256();offset=0
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):
            digest.update(block);offset+=len(block)
            if offset%(64*1024**2)==0:os.posix_fadvise(stream.fileno(),offset-64*1024**2,64*1024**2,os.POSIX_FADV_DONTNEED)
        os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),path
    return digest.hexdigest()


VERIFY_SCRIPT='''import hashlib,json
from pathlib import Path
r=Path(__file__).resolve().parent
m=json.loads((r/'MANIFEST.json').read_text())
for e in m['files']:
 p=r/e['path'];assert p.is_file() and not p.is_symlink() and p.stat().st_size==e['bytes'],p
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 assert h.hexdigest()==e['sha256'],p
c=json.loads((r/'model/policy_config.json').read_text())
assert c['checkpoint']=='2000' and c['inference_profile']['num_steps']==10
assert not list((r/'model').rglob('train_state'))
assert len(json.loads((r/'datasets/train52/meta/source_episodes.json').read_text()))==52
assert len(json.loads((r/'datasets/validation6/meta/source_episodes.json').read_text()))==6
assert len(list((r/'evaluation').rglob('*.mp4')))==30
print('PASS: one step2000 model, exact52/6 data,30 evaluation videos, all file hashes')
'''


def documents(rows,summary,recordings):
    blocks=[('p','本包只交付一个模型：新52条专家数据训练的π0.5全参数2000步版本。选择时先看实际抓持，再看展开效果；这是当前已完成实测中用于交付的版本。'),
        ('h','训练方式'),('p','3353433872个参数全部训练。初始化为π0.5 base，seed=42，batch=3，学习率1e-5，预热100步，3卡FSDP，训练到2000步。训练过程和配置保存在training目录。'),
        ('p','使用原生条件流匹配训练。推理使用10步Euler积分和高斯参考噪声；一次输出50步，每次只执行前5步，然后重新采集图像与机械臂状态。输入为三路RGB和14维双臂状态，模型图像分辨率224×224；动作补齐到32维，其中14维有效。'),
        ('h','数据'),('table',[['用途','轨迹数','帧数','位置'],['专家训练集','52','8944','datasets/train52'],['历史测试/验证集','6','1004','datasets/validation6']]),
        ('p','训练集包含ts3 12条、ts_seen3 40条；训练轨迹最终衣身覆盖率最低65.32%，平均73.98%。归一化仅使用训练集统计。数据集自带三路模型输入录像，共174个MP4，保留原始Parquet、元数据和视频，不重新编码。'),
        ('p','另外收录专家采集原片：训练集208个、验证集19个MP4。部分历史验证轨迹没有overview相机原片，三路训练输入录像均齐全。原片可能包含任务结束后的保持阶段，比训练剪裁片段长；逐轨迹索引见recordings/index.json。'),
        ('p','这6条历史验证轨迹曾用于训练验证和研究比较，不是本次新采集的独立测试集。只有1条验证轨迹达到65%衣身覆盖率，因而不能当作与训练集质量匹配的基准。原始LeRobot meta/info.json中的局部split仍叫train，真实用途按本报告及外层目录区分。'),
        ('h','模型测试结果'),('p',f"6个8秒控制+2秒保持的仿真案例，右手抓持{summary['right_grasp_cases']}/6，双手同时抓持{summary['simultaneous_grasp_cases']}/6，平均最终衣身展开率{summary['mean_final_body_coverage']:.2%}，平均较初态增加{summary['mean_coverage_gain_percentage_points']:.2f}个百分点。"),
        ('p','抓持计数来自仿真attachment记录，不代表所有案例都完成了稳定交接或充分展开。案例较少，也没有真机测试，不能将4/6写成可靠的总体成功率。衣身覆盖率衡量衣身在带面上的展开程度，不是图像占比。'),
        ('table',[['种子','左/右抓持','初始→最终展开率','同时抓持/秒']]+[[str(x['seed']),f"{x['left_grasps']}/{x['right_grasps']}",f"{x['initial_body_coverage']:.2%} → {x['final_body_coverage']:.2%}",f"{x['simultaneous_hold_s']:.3f}"] for x in rows]),
        ('p','全部6个案例均保留，包括右手没有抓住的714002、714003。evaluation/cases中有24个原始相机MP4和6个四视角MP4，以及动作、关节、布料状态和原始报告。打开evaluation/index.html可以逐个播放。'),
        ('h','文件与运行说明'),('p','model/2000/params是唯一一套推理权重，model/2000/assets保存匹配的归一化。包中不含Adam优化器状态，因此不能原样恢复训练进度。推理配置见model/policy_config.json。'),
        ('p','vendor含OpenPI源码及上游许可证，assets含分词器，environment.json记录依赖。source包含已留存的训练/部署代码和来源说明；原始配置中的路径需要在目标机器映射。IsaacSim安装、机器人场景及完整外部资产不随本包分发。'),
        ('p','解压后运行python3 verify_delivery.py核验文件完整性。暂存目录中的模型、数据和录像使用只读用途硬链接，请勿直接编辑；归档中为独立文件字节。')]
    parts=[]
    for kind,value in blocks:
        if kind=='table':parts.append('<table>'+''.join('<tr>'+''.join(('<th>' if i==0 else '<td>')+html.escape(c)+('</th>' if i==0 else '</td>') for c in row)+'</tr>' for i,row in enumerate(value))+'</table>')
        else:parts.append(('<h2>' if kind=='h' else '<p>')+html.escape(value)+('</h2>' if kind=='h' else '</p>'))
    (PAYLOAD/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><title>UR3最佳实测模型交付说明</title><style>body{font:16px/1.8 sans-serif;max-width:1050px;margin:35px auto;padding:0 20px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px}</style><h1>UR3最佳实测模型交付说明</h1>'+''.join(parts)+'<p><a href="evaluation/index.html">查看全部6个模型测试视频</a></p>')
    make_docx(PAYLOAD/'模型与数据说明.docx',blocks)
    (PAYLOAD/'README.txt').write_text('UR3单模型交付包\n模型：model/2000（仅推理参数与归一化）\n训练数据：datasets/train52；历史测试/验证：datasets/validation6\n专家原片：recordings；模型测试视频：evaluation/index.html\n说明：REPORT.html或模型与数据说明.docx\n校验：python3 verify_delivery.py\n')
    with zipfile.ZipFile(PAYLOAD/'模型与数据说明.docx') as z:
        assert z.testzip() is None
        for n in z.namelist():ElementTree.fromstring(z.read(n))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert read(ROOT/'EXPERIMENT_RECOVERY.json')['status']=='COMPLETED_AUTHORIZATION_CLOSED'
    assert not PAYLOAD.exists() and not ARCHIVE.exists()
    audit=read(TRAIN/'training_report/model_artifact_audit.json');assert audit['status']=='PASS'
    assert len(audit['models'])==1 and audit['models'][0]['step']==2000 and audit['models'][0]['all_parameters_read_and_finite']
    rows=[dict(x) for x in read(EVAL/'experiment_result.json')['episodes'] if x['role']=='baseline']
    assert len(rows)==6 and {x['seed'] for x in rows}==set(range(714001,714007))
    assert all(x['checkpoint']==str(CHECKPOINT) and x['checkpoint_step']==2000 and x['valid_initialization'] and x['control_s']==8 for x in rows)
    PAYLOAD.mkdir(parents=True);progress('staging_best_model_and_exact_data')
    stage_tree(CHECKPOINT/'params',PAYLOAD/'model/2000/params',True)
    stage_tree(CHECKPOINT/'assets',PAYLOAD/'model/2000/assets',True)
    for folder,name in [('d65_new52_20261112_train','train52'),('d_clearance52_20261111_validation','validation6'),('pi05_d65_new52_20261112_assets','normalization_assets')]:
        stage_tree(ROOT/'data/lerobot'/folder,PAYLOAD/'datasets'/name,True)
    for name in ['launch_fingerprints.json','train_manifest.json','validation_manifest.json','selection_summary.json','completion.json','training_plan.json']:
        stage_file(TRAIN/name,PAYLOAD/'training'/name)
    stage_tree(TRAIN/'experiments'/EXP,PAYLOAD/'training/experiment_records')
    stage_file(TRAIN/'training_report/model_artifact_audit.json',PAYLOAD/'training/model_artifact_audit.json')
    recordings=[]
    for split in ['train52','validation6']:
        for row in read(PAYLOAD/'datasets'/split/'meta/source_episodes.json'):
            item=dict(split=split,episode_index=row['episode_index'],source_run=row['run'],videos={},unavailable_cameras=[])
            for camera in ['main','overview','wrist_left','wrist_right']:
                p=ROOT/row['run']/(camera+'.mp4')
                if p.is_file():
                    target=PAYLOAD/'recordings'/split/(f"episode_{row['episode_index']:06d}_"+Path(row['run']).name)/p.name
                    stage_file(p,target,True);item['videos'][camera]=str(target.relative_to(PAYLOAD))
                else:item['unavailable_cameras'].append(camera)
            recordings.append(item)
    save(PAYLOAD/'recordings/index.json',dict(episodes=recordings,training_source_videos=208,validation_source_videos=19))
    assert len(list((PAYLOAD/'recordings/train52').rglob('*.mp4')))==208
    assert len(list((PAYLOAD/'recordings/validation6').rglob('*.mp4')))==19
    for row in rows:
        source=Path(row['output']);stage_tree(source,PAYLOAD/'evaluation/cases'/source.name,True)
        row['original_role']=row.pop('role');row['role']='selected_model'
        row['case_directory']='cases/'+source.name;row['composite_video']=row['case_directory']+'/'+f"pi05_{source.name}_step2000_views.mp4"
    summary=dict(cases=6,right_grasp_cases=sum(x['right_grasps']>0 for x in rows),simultaneous_grasp_cases=sum(x['simultaneous_hold_s']>0 for x in rows),
        mean_final_body_coverage=sum(x['final_body_coverage'] for x in rows)/6,
        mean_coverage_gain_percentage_points=sum((x['final_body_coverage']-x['initial_body_coverage'])*100 for x in rows)/6)
    assert summary['right_grasp_cases']==4 and summary['simultaneous_grasp_cases']==4
    save(PAYLOAD/'evaluation/results.json',dict(model=EXP,checkpoint_step=2000,summary=summary,episodes=rows,source_result=str(EVAL/'experiment_result.json'),selection='Only the six original baseline-role records refer to the delivered model.'))
    proto=read(EVAL/'protocol.json')
    save(PAYLOAD/'evaluation/selected_protocol.json',dict(closed_loop_jobs=[x for x in proto['closed_loop_jobs'] if x['checkpoint']==str(CHECKPOINT)],source=str(EVAL/'protocol.json'),inference_steps=10,noise='Gaussian reference noise, original per-case seeds',action_horizon=50,execute_steps=5))
    videos=''.join('<h2>'+str(x['seed'])+'</h2><p>左/右抓持 '+str(x['left_grasps'])+'/'+str(x['right_grasps'])+'</p><video controls preload="metadata" style="width:100%;max-width:1000px" src="'+html.escape(x['composite_video'])+'"></video>' for x in rows)
    (PAYLOAD/'evaluation/index.html').write_text('<!doctype html><meta charset="utf-8"><title>模型2000步：全部6例测试</title><h1>模型2000步：全部6例测试</h1>'+videos)
    frozen=EVAL/'source_at_launch';provenance=[]
    # Recover the training launch files by recorded digest; never label a later file as launch-frozen.
    for rel,expected in read(TRAIN/'launch_fingerprints.json').items():
        if not rel.startswith('code/'):continue
        candidates=[frozen/rel,ROOT/rel]
        match=next((p for p in candidates if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==expected),None)
        if match:stage_file(match,PAYLOAD/'source/training'/rel)
        provenance.append(dict(path=rel,recorded_sha256=expected,exact_launch_bytes_included=match is not None))
    for rel in ['code/policies/openpi_ur3_c.py','code/tools/ur3_policy_reload.py','code/tools/serve_simple_policy.py','code/tools/live_pi05_actions.py','code/tools/task_action_metrics.py','code/tools/task_robot_metrics.py','code/tools/e15b_body.py','code/scripts/e15_run.sh','data/fast_manipulation/e15/e15_home.json','data/fast_manipulation/e15/e15_layout_camA2.json','runs/fast_manipulation/pi05_feedback_deployment_20261113/_source/e15_env.py','runs/fast_manipulation/pi05_feedback_deployment_20261113/_source/e15_expert.py','runs/fast_manipulation/pi05_feedback_deployment_20261113/_source/render_cadence.json']:
        stage_file(frozen/rel,PAYLOAD/'source/deployment'/rel)
    save(PAYLOAD/'source/training_source_provenance.json',dict(files=provenance,note='Exact recorded training-source bytes are included where recoverable. Unavailable historical bytes are explicitly flagged; no reconstructed file is described as frozen.'))
    native=Path(importlib.util.find_spec('openpi').origin).parent;stage_tree(native,PAYLOAD/'vendor/openpi')
    for p in (ROOT/'third_party/openpi').glob('LICENSE*'):
        if p.is_file():stage_file(p,PAYLOAD/'vendor'/p.name)
    tokenizer=next(p for p in [ROOT/'.cache/openpi/big_vision/paligemma_tokenizer.model',Path('/data1/llj/.cache/openpi/big_vision/paligemma_tokenizer.model')] if p.is_file())
    stage_file(tokenizer,PAYLOAD/'assets/openpi_cache/big_vision/paligemma_tokenizer.model')
    identity=read(TRAIN/'experiments'/EXP/'experiment.json')
    save(PAYLOAD/'environment.json',dict(python=sys.version,packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']},upstream_openpi_commit=identity['upstream_commit'],original_project_root=str(ROOT)))
    save(PAYLOAD/'model/policy_config.json',dict(model='pi05',checkpoint='2000',experiment=EXP,parameter_count=3353433872,includes_optimizer_state=False,action_horizon=50,execute_steps=5,state_dimensions=14,padded_dimensions=32,image_resolution=[224,224],inference_profile=dict(method='native conditional flow matching',num_steps=10,noise='Gaussian reference noise'),normalization='2000/assets/pi05_d65_new52_20261112_assets/norm_stats.json',selection='Best completed tested model under grasp-first selection; not a claim of stable task success.'))
    (PAYLOAD/'verify_delivery.py').write_text(VERIFY_SCRIPT);documents(rows,summary,recordings)
    assert len(list((PAYLOAD/'evaluation').rglob('*.mp4')))==30
    assert not list((PAYLOAD/'model').rglob('train_state'))
    assert [p.name for p in (PAYLOAD/'model').iterdir() if p.is_dir()]==['2000']
    save(OUT/'staging_complete.json',dict(status='PASS_BEST_ONLY_STAGED',payload=str(PAYLOAD),summary=summary,source_recordings=227,evaluation_videos=30))
    paths=sorted(p for p in PAYLOAD.rglob('*') if p.is_file());entries=[];total=sum(p.stat().st_size for p in paths);done=0
    for p in paths:
        assert not p.is_symlink();size=p.stat().st_size
        entries.append(dict(path=str(p.relative_to(PAYLOAD)),bytes=size,sha256=digest_file(p)))
        done+=size
        if size>100*1024**2 or len(entries)%100==0:progress('hashing_payload',files_done=len(entries),files_total=len(paths),bytes_done=done,bytes_total=total)
    save(PAYLOAD/'MANIFEST.json',dict(files=entries,model_step=2000,model_count=1,includes_optimizer_state=False,training_episodes=52,validation_episodes=6))
    expected={e['path']:e['sha256'] for e in entries};expected['MANIFEST.json']=digest_file(PAYLOAD/'MANIFEST.json')
    (PAYLOAD/'SHA256SUMS').write_text(''.join(f'{h}  {p}\n' for p,h in sorted(expected.items())))
    expected['SHA256SUMS']=digest_file(PAYLOAD/'SHA256SUMS')
    result=create_verified_archive(OUT,PAYLOAD,ARCHIVE,expected,total,progress)
    complete=dict(status='PASS_SINGLE_BEST_MODEL_DELIVERY',completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),payload=str(PAYLOAD),model_count=1,checkpoint_step=2000,includes_optimizer_state=False,training_episodes=52,validation_episodes=6,source_recording_videos=227,evaluation_videos=30,summary=summary,**result)
    save(OUT/'packaging_complete.json',complete);progress('complete',**complete)


if __name__=='__main__':main()
