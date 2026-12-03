"""Publish the explicitly requested expert data and selected-model recordings to HF."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import threading
import time

# Apply to this upload process only, before importing the HF client.
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['HF_XET_HIGH_PERFORMANCE']='0'
os.environ['HF_HUB_ENABLE_HF_TRANSFER']='0'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
os.environ['HF_HUB_ETAG_TIMEOUT']='60'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'runs/fast_manipulation/best_model_delivery_20261114/ur3_best_model_2000_20261114'
OUT=ROOT/'runs/fast_manipulation/hf_clothingdata_20261114'
PAYLOAD=OUT/'repository'
REPO='GamanJia/ClothingData'
RATE=8*1024**2


def read(p):return json.loads(p.read_text())


def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');t.replace(p)


def progress(phase,**fields):
    v=dict(phase=phase,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),**fields)
    save(OUT/'upload_progress.json',v);print(json.dumps(v,ensure_ascii=False),flush=True)


def limit_http_uploads():
    from httpcore._backends.sync import SyncStream
    original=SyncStream.write;lock=threading.Lock();deadline=0.0
    def write(self,buffer,timeout=None):
        nonlocal deadline
        for start in range(0,len(buffer),64*1024):
            chunk=buffer[start:start+64*1024]
            with lock:
                now=time.monotonic();deadline=max(now,deadline)+len(chunk)/RATE;delay=deadline-now
            if delay>0:time.sleep(delay)
            original(self,chunk,timeout)
    SyncStream.write=write


def stage_file(source,target):
    assert source.is_file() and not source.is_symlink(),source
    target.parent.mkdir(parents=True,exist_ok=True)
    assert not target.exists(),target
    os.link(source,target)


def stage_tree(source,target):
    for p in sorted(source.rglob('*')):
        if p.is_file():stage_file(p,target/p.relative_to(source))


def hash_file(p,git=False):
    h=hashlib.sha1() if git else hashlib.sha256()
    if git:h.update(b'blob '+str(p.stat().st_size).encode()+b'\0')
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()


def readme(results):
    lines=['---','pretty_name: UR3 Conveyor Garment Expert Data','language:','- zh','- en','task_categories:','- robotics','tags:','- lerobot','- simulation','- imitation-learning','- cloth-manipulation','- ur3','---','',
        '# UR3 传送带衣物专家数据','',
        '这个仓库保存当前交付模型实际使用的专家数据，以及对应的采集录像和模型测试录像。任务是在传送带上用双 UR3 机械臂抓持、交接和展开短袖衣物。数据来自仿真中的程序化专家，不是真机采集。','',
        '| 数据 | 轨迹数 | 帧数 | 目录 |','| --- | ---: | ---: | --- |','| 训练集 | 52 | 8944 | `expert/train52/` |','| 历史测试/验证集 | 6 | 1004 | `expert/validation6/` |','',
        '这里的 6 条“测试数据”沿用项目中的 validation 划分，训练时用于验证，后续也用于研究比较。它们不能再算作一份从未看过的独立测试集。训练、验证轨迹没有重叠。','',
        '## 文件怎么放','',
        '```text','expert/','  train52/                 # 原始 LeRobot v2.1：Parquet、元数据、三路视频','  validation6/             # 同上，保留历史验证集原文件','  normalization_assets/    # 只用训练集计算的归一化统计','recordings/','  train52/                 # 专家采集原片，按 episode 和原始 run 名组织','  validation6/','  index.json               # 每条轨迹与相机录像的对应关系','evaluation/','  best_model_2000/','    results.json           # 6 个模型测试案例及汇总','    cases/                 # 每例四路原片、四视角合成视频、动作和仿真记录','metadata/                  # 训练参数、输入约定和数据筛选记录','MANIFEST.json              # 发布文件的大小和 SHA256','SHA256SUMS','```','',
        '数据集自带 174 个模型输入视频：训练集 156 个，验证集 18 个。每条轨迹有主相机、左腕相机、右腕相机三路 RGB。另附专家采集原片 227 个：训练集 208 个、验证集 19 个；有原始 overview 的轨迹一并保留，缺失项在 `recordings/index.json` 中标明。原片包含的保持阶段可能比训练片段长。','',
        '## 数据字段','',
        '采样频率为 30 Hz。`observation.state` 和 `action` 都是 14 维：左臂 6 个关节、左夹爪宽度、右臂 6 个关节、右夹爪宽度。关节单位为弧度，夹爪宽度单位为米。`action` 是目标关节位置和夹爪宽度，不是速度或力矩。图像键和尺寸见各目录的 `meta/info.json`；进入 π0.5 前会处理到 224×224。','',
        '标签按 `latest cmd_tick <= frame_tick` 对齐。任务文本为 `flatten the garment on the conveyor`。`meta/source_episodes.json` 保留原始轨迹、种子、相机路径和剪裁信息。两个数据集来自独立导出，原始 `meta/info.json` 中的局部 split 都叫 `train`，实际训练/验证用途以外层目录为准。','',
        '52 条训练轨迹中，`ts3` 有 12 条，`ts_seen3` 有 40 条。筛选时要求最终衣身覆盖率至少 65%，这批最低为 65.32%，平均为 73.98%。它们经过自动筛选，没有逐帧人工修订。历史验证集只有 1 条达到 65%，保留它主要是为了与此前实验可比。','',
        '## 对应模型与训练','',
        '本次录像对应 `full_new52_cov65_s42_lr1e5_bs3_fsdp3` 的 2000 步模型。π0.5 base 初始化，33.53 亿参数全部参与训练；seed 42，batch 3，学习率 1e-5，预热 100 步，3 卡 FSDP，使用原生条件流匹配。','',
        '推理采用 10 步 Euler 积分和高斯参考噪声，一次预测 50 步，执行前 5 步后重新观察。模型选择先看抓持表现，再看展开效果。模型权重通过本地交付包保存，本仓库提供其数据和实测录像。','',
        '## 模型测试录像','',
        '下面是这一个模型的全部 6 个案例，没有删除失败案例。每例运行 8 秒模型控制，再保持 2 秒；四视角视频在相应案例目录内，四路原始 MP4 也一并保留。','',
        '| 种子 | 左手/右手抓持 | 最终衣身展开率 | 四视角录像 |','| --- | --- | ---: | --- |']
    for x in results['episodes']:
        path='evaluation/best_model_2000/'+x['composite_video']
        url='https://huggingface.co/datasets/'+REPO+'/resolve/main/'+path
        lines.append(f"| {x['seed']} | {x['left_grasps']}/{x['right_grasps']} | {x['final_body_coverage']:.2%} | [MP4]({url}) |")
    lines+=['',
        '右手抓持 4/6，双手同时抓持 4/6。平均最终衣身展开率为 49.205%，平均较初态增加 5.872 个百分点。714002 和 714003 中右手没有抓住；714001、714004 虽有双手同时抓持，最终展开率仍比初态低。','',
        '抓持数取自仿真的 attachment 事件，不代表稳定完成交接。衣身展开率衡量衣身在带面上的展开程度，不是画面中衣服的面积占比。这 6 例只能反映当前仿真表现，尚没有真机测试结果。','',
        '## 下载','',
        '```python','from huggingface_hub import snapshot_download','snapshot_download(','    repo_id="GamanJia/ClothingData",','    repo_type="dataset",','    local_dir="ClothingData",',')','```','',
        '只下载专家数据时，可增加 `allow_patterns=["expert/**", "README.md", "MANIFEST.json", "SHA256SUMS"]`。原始文件校验信息见 `MANIFEST.json` 和 `SHA256SUMS`。本次发布不包含 Isaac Sim 安装或外部机器人、衣物资产。','']
    return '\n'.join(lines)


def prepare():
    assert read(SOURCE.parent/'staging_complete.json')['status']=='PASS_BEST_ONLY_STAGED'
    assert not PAYLOAD.exists();PAYLOAD.mkdir(parents=True)
    progress('staging_data_and_recordings')
    stage_tree(SOURCE/'datasets',PAYLOAD/'expert')
    stage_tree(SOURCE/'recordings',PAYLOAD/'recordings')
    for n in ['train52','validation6']:
        assert len(read(PAYLOAD/'expert'/n/'meta/source_episodes.json'))==({'train52':52,'validation6':6}[n])
    for row in read(SOURCE/'evaluation/results.json')['episodes']:
        stage_tree(SOURCE/'evaluation'/row['case_directory'],PAYLOAD/'evaluation/best_model_2000'/row['case_directory'])
    results=read(SOURCE/'evaluation/results.json')
    public=[]
    for x in results['episodes']:
        # Keep scientific measurements; remove machine-local command/output paths from summary.
        x={k:v for k,v in x.items() if k not in ['checkpoint','raw_directory','output','original_role']};public.append(x)
    result=dict(model=results['model'],checkpoint_step=2000,summary=results['summary'],episodes=public)
    save(PAYLOAD/'evaluation/best_model_2000/results.json',result)
    for source,target in [('training/selection_summary.json','data_selection.json'),('training/experiment_records/experiment.json','training_config.json'),('model/policy_config.json','model_input_and_inference.json')]:
        d=read(SOURCE/source)
        for k in ['train','validation','assets','base_params','venv']:d.pop(k,None)
        save(PAYLOAD/'metadata'/target,d)
    (PAYLOAD/'README.md').write_text(readme(result))
    files=sorted(p for p in PAYLOAD.rglob('*') if p.is_file());entries=[]
    progress('hashing_upload_files',file_count=len(files))
    for p in files:entries.append(dict(path=str(p.relative_to(PAYLOAD)),bytes=p.stat().st_size,sha256=hash_file(p)))
    save(PAYLOAD/'MANIFEST.json',dict(files=entries,training_episodes=52,validation_episodes=6,expert_input_videos=174,expert_source_videos=227,model_test_videos=30,model_checkpoint=2000))
    (PAYLOAD/'SHA256SUMS').write_text(''.join(f"{x['sha256']}  {x['path']}\n" for x in entries)+hash_file(PAYLOAD/'MANIFEST.json')+'  MANIFEST.json\n')
    assert len(list((PAYLOAD/'expert').rglob('*.mp4')))==174
    assert len(list((PAYLOAD/'recordings').rglob('*.mp4')))==227
    assert len(list((PAYLOAD/'evaluation').rglob('*.mp4')))==30
    assert not list(PAYLOAD.rglob('params')) and not list(PAYLOAD.rglob('train_state'))
    save(OUT/'staging_complete.json',dict(status='PASS_UPLOAD_STAGED',files=len(entries)+2,bytes=sum(x['bytes'] for x in entries),expert_input_videos=174,expert_source_videos=227,model_test_videos=30))


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert not (OUT/'upload_complete.json').exists()
    OUT.mkdir(exist_ok=True)
    if not (OUT/'staging_complete.json').exists():prepare()
    from huggingface_hub import HfApi,CommitOperationAdd
    from huggingface_hub.hf_api import RepoFile
    limit_http_uploads();api=HfApi()
    info=api.repo_info(REPO,repo_type='dataset');revision=info.sha
    paths=sorted(p for p in PAYLOAD.rglob('*') if p.is_file())
    existing=set(api.list_repo_files(REPO,repo_type='dataset'))
    save(OUT/'upload_plan.json',dict(repository=REPO,previous_revision=revision,previous_files=sorted(existing),files=len(paths),bytes=sum(p.stat().st_size for p in paths),upload_threads=1,application_upload_limit_bytes_per_second=RATE,CUDA_VISIBLE_DEVICES='',method='HF create_commit; no repository files deleted'))
    progress('uploading_to_huggingface',files=len(paths),bytes=sum(p.stat().st_size for p in paths),upload_limit_mib_per_second=8)
    operations=[CommitOperationAdd(path_in_repo=str(p.relative_to(PAYLOAD)),path_or_fileobj=p) for p in paths]
    commit=api.create_commit(repo_id=REPO,repo_type='dataset',operations=operations,commit_message='Add UR3 expert train/validation data and best step2000 evaluation videos',commit_description='52 training episodes, 6 historical validation episodes, original recordings, all six selected-model tests, and data documentation.',parent_commit=revision,num_threads=1)
    save(OUT/'upload_commit.json',dict(commit_oid=commit.oid,commit_url=commit.commit_url))
    progress('verifying_remote_files',revision=commit.oid)
    remote={x.path:x for x in api.list_repo_tree(REPO,repo_type='dataset',recursive=True,revision=commit.oid) if isinstance(x,RepoFile)}
    expected={x['path']:x for x in read(PAYLOAD/'MANIFEST.json')['files']}
    for n in ['MANIFEST.json','SHA256SUMS']:
        p=PAYLOAD/n;expected[n]=dict(path=n,bytes=p.stat().st_size,sha256=hash_file(p))
    for name,entry in expected.items():
        assert name in remote,name
        item=remote[name];assert item.size==entry['bytes'],name
        if item.lfs:assert item.lfs.sha256==entry['sha256'],name
        else:assert item.blob_id==hash_file(PAYLOAD/name,git=True),name
    assert existing<=set(remote),'Existing repository content was lost'
    done=dict(status='PASS_HF_DATA_AND_VIDEO_UPLOAD',repository=REPO,url='https://huggingface.co/datasets/'+REPO,commit_oid=commit.oid,commit_url=commit.commit_url,verified_files=len(expected),verified_bytes=sum(x['bytes'] for x in expected.values()),expert_training_episodes=52,expert_validation_episodes=6,expert_input_videos=174,expert_source_videos=227,model_test_videos=30,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save(OUT/'upload_complete.json',done);progress('complete',**done)


if __name__=='__main__':
    try:main()
    except Exception as error:
        # HTTP exception text can include signed object URLs; keep failure reports credential-free.
        save(OUT/'upload_failure.json',dict(error_type=type(error).__name__,http_status=getattr(getattr(error,'response',None),'status_code',None),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        print('UPLOAD_FAILED',type(error).__name__,flush=True)
        raise SystemExit(1)
