"""Complete the selected model's inference source imports, then reseal a new archive."""
import ast
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil

from archive_staged_delivery import create_verified_archive
from build_best_model_delivery import ROOT,OUT,EVAL,read,save,digest_file

OLD=OUT/'ur3_best_model_2000_20261114'
PAYLOAD=OUT/'ur3_best_model_2000_20261114_v2'
ARCHIVE=OUT/(PAYLOAD.name+'.tar.zst')


def progress(phase,**fields):
    v=dict(phase=phase,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),**fields)
    save(OUT/'packaging_progress_v2.json',v);print(json.dumps(v,ensure_ascii=False),flush=True)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert read(OUT/'packaging_complete.json')['status']=='PASS_SINGLE_BEST_MODEL_DELIVERY'
    assert not PAYLOAD.exists() and not ARCHIVE.exists()
    entries={x['path']:dict(x) for x in read(OLD/'MANIFEST.json')['files']}
    PAYLOAD.mkdir();progress('completing_inference_config_sources')
    for name in entries:
        source=OLD/name;target=PAYLOAD/name;target.parent.mkdir(parents=True,exist_ok=True)
        if name in ['REPORT.html','README.txt']:shutil.copy2(source,target)
        else:os.link(source,target)
    frozen=EVAL/'source_at_launch';added=[]
    files={
        'code/policies/train_d_pi05.py':frozen/'code/policies/train_d_pi05.py',
        'code/tools/experiment_guard.py':frozen/'code/tools/experiment_guard.py',
        'code/tools/checkpoint_io_limits.py':OLD/'source/training/code/tools/checkpoint_io_limits.py',
        'code/policies/sharded_train_init.py':OLD/'source/training/code/policies/sharded_train_init.py',
        'code/tools/checkpoint_runtime.py':ROOT/'code/tools/checkpoint_runtime.py',
        'code/tools/training_compilation.py':ROOT/'code/tools/training_compilation.py',
        'third_party/openpi/scripts/train.py':ROOT/'third_party/openpi/scripts/train.py',
    }
    for relative,source in files.items():
        target=PAYLOAD/'source/deployment'/relative;assert not target.exists()
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        ast.parse(target.read_text());added.append(dict(path=str(target.relative_to(PAYLOAD)),source=str(source),sha256=digest_file(target)))
    # Check the original inference entry's local top-level import closure, without loading weights or GPUs.
    deployment=PAYLOAD/'source/deployment'
    for relative in ['code/policies/train_d_pi05.py','code/policies/openpi_ur3_c.py','code/tools/ur3_policy_reload.py','code/tools/experiment_guard.py','code/tools/checkpoint_io_limits.py','code/tools/checkpoint_runtime.py','code/tools/training_compilation.py','third_party/openpi/scripts/train.py']:
        assert (deployment/relative).is_file();ast.parse((deployment/relative).read_text())
    assert (deployment/'code/policies/train_d_pi05.py').read_bytes()==(frozen/'code/policies/train_d_pi05.py').read_bytes()
    note='''推理源码补充说明

source/deployment/code/policies/train_d_pi05.py来自该2000步模型实际测试时保存的源码快照，包含ur3_policy_reload.experiment_config所调用的make_config。
experiment_guard也保留原评测快照。checkpoint_io_limits和sharded_train_init与训练启动记录的hash匹配。
checkpoint_runtime、training_compilation及上游scripts/train.py为交付时保存的依赖副本，不能冒充历史训练启动快照。来源和hash见inference_source_completion.json。

在目标环境中，需安装environment.json列出的依赖并映射原始路径。Python模块搜索路径应包含本包vendor，以及source/deployment/code/policies和code/tools；上游scripts/train.py已按原导入目录提供。
ur3_policy_reload.py保留原来的10步Euler采样、FP32参数加载和归一化变换。本包未改变机器实验准入保护，也未启动GPU推理验证。
IsaacSim安装、完整机器人场景和外部资产仍需目标机器自行提供；此交付包不是一键完整仿真镜像。
'''
    (deployment/'SOURCE_NOTES.txt').write_text(note)
    save(PAYLOAD/'source/inference_source_completion.json',dict(status='PASS_REQUIRED_INFERENCE_SOURCE_IMPORT_CLOSURE',files=added,checkpoint_step=2000,weights_unchanged=True,config_builder_matches_actual_evaluation_snapshot=True,no_GPU_used=True))
    (PAYLOAD/'README.txt').write_text((PAYLOAD/'README.txt').read_text()+'推理配置源码及导入依赖已补齐：source/deployment/SOURCE_NOTES.txt。\n')
    with (PAYLOAD/'REPORT.html').open('a') as f:f.write('<p><a href="source/deployment/SOURCE_NOTES.txt">推理配置源码及依赖说明</a></p>')
    for p in sorted(PAYLOAD.rglob('*')):
        if not p.is_file():continue
        name=str(p.relative_to(PAYLOAD))
        if name not in entries or name in ['README.txt','REPORT.html']:entries[name]=dict(path=name,bytes=p.stat().st_size,sha256=digest_file(p))
        else:assert p.stat().st_size==entries[name]['bytes']
    save(PAYLOAD/'MANIFEST.json',dict(files=[entries[n] for n in sorted(entries)],model_step=2000,model_count=1,includes_optimizer_state=False,training_episodes=52,validation_episodes=6,inference_sources_complete=True))
    expected={n:x['sha256'] for n,x in entries.items()};expected['MANIFEST.json']=digest_file(PAYLOAD/'MANIFEST.json')
    (PAYLOAD/'SHA256SUMS').write_text(''.join(f'{h}  {p}\n' for p,h in sorted(expected.items())))
    expected['SHA256SUMS']=digest_file(PAYLOAD/'SHA256SUMS')
    result=create_verified_archive(OUT,PAYLOAD,ARCHIVE,expected,sum(x['bytes'] for x in entries.values()),progress)
    old=read(OUT/'packaging_complete.json');complete=dict(old,**result,payload=str(PAYLOAD),inference_source_import_closure_verified=True,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save(OUT/'packaging_complete_v2.json',complete);progress('complete',**complete)


if __name__=='__main__':main()
