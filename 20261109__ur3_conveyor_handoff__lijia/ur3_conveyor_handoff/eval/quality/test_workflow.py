"""Small files and numerical fixtures, never model training or robot simulation."""
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

os.sched_setaffinity(0,{32});mask=ctypes.c_ulong(2)
assert ctypes.CDLL('libnuma.so.1').set_mempolicy(2,ctypes.byref(mask),64)==0
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'eval'))
import numpy as np
import pytest
from quality import common
from quality.media import inspect_video
from quality.reports import write_report
import score_offline
spec=importlib.util.spec_from_file_location('accept_dataset',ROOT/'data/tools/accept_dataset.py')
accept=importlib.util.module_from_spec(spec);spec.loader.exec_module(accept)


def video(path,count=8):
    import av
    path.parent.mkdir(parents=True,exist_ok=True)
    with av.open(str(path),'w') as output:
        stream=output.add_stream('mpeg4',rate=30);stream.width=64;stream.height=48;stream.pix_fmt='yuv420p'
        stream.codec_context.thread_count=1
        for i in range(count):
            frame=av.VideoFrame.from_ndarray(np.full((48,64,3),i*12,np.uint8),format='rgb24')
            for packet in stream.encode(frame):output.mux(packet)
        for packet in stream.encode():output.mux(packet)


@pytest.fixture
def source(tmp_path):
    run=tmp_path/'input/raw/episode';run.mkdir(parents=True)
    garment=tmp_path/'input/garment';garment.mkdir(parents=True)
    flat=np.array([[0,0,0],[.02,0,0],[0,.02,0],[.02,.02,0]],np.float32)
    np.savez(garment/'flat.npz',positions=flat);common.dump(garment/'keypoints.json',{'names':{},'body_hw':.1})
    final=flat.copy();final[:,2]=1.;np.savez(run/'final_cloth.npz',positions=final)
    q=np.zeros((8,2,10),np.float32);qc=np.zeros((9,2,10),np.float32)
    qc[:,0,0]=np.arange(9)*.01;qc[:,1,0]=np.arange(9)*.02
    arrays={'frame_tick':np.arange(1,9)*3,'cmd_tick':np.arange(9)*3,'q':q,'q_cmd':qc,
        'width_cmd':np.full((9,2),.004),'dt_s':np.array(1/90),'settle_steps':np.array(0),
        'arms':np.array(['Left','Right']),'joint_names':np.array(common.JOINT_NAMES)}
    np.savez(run/'joints.npz',**arrays)
    events=[{'t_s':.033,'arm':'Left','event':'attach','nodes':3},
            {'t_s':.067,'arm':'Right','event':'attach','nodes':3},
            {'t_s':.18,'arm':'Left','event':'detach'},{'t_s':.18,'arm':'Right','event':'detach'}]
    common.dump(run/'report.json',{'seed':123,'garment':str(garment),'grasp_mode':'attach','final_phase':'done',
        'on_belt_fraction':1.,'low_fraction':1.,'attach_log':events,'bad_start':False})
    common.dump(run/'body.json',{'body_coverage':1.,'done_s':.2})
    for camera in common.CAMERAS:video(run/(camera+'.mp4'))
    meta={'episode_index':0,'run':str(run),'seed':123,'garment':'fixture','training_frames':6,
          'body_coverage':1.,'done_s':.2,'instruction':'flatten the garment on the conveyor'}
    return run,arrays,meta,tmp_path


def test_latest_past_command_alignment_and_no_future_command(source):
    _,data,_,_=source
    _,actions,_=common.raw_arrays(data,0,6,30)
    np.testing.assert_allclose(actions[:,0],np.arange(1,7)*.01)
    bad=dict(data,cmd_tick=data['cmd_tick']+100)
    with pytest.raises(ValueError,match='NO_PAST_COMMAND'):common.raw_arrays(bad,0,6,30)


def test_bad_ticks_and_nonfinite_dt_are_rejected(source):
    _,data,_,_=source
    for bad in [dict(data,frame_tick=np.array([3]*8)),dict(data,dt_s=np.array(float('nan')))]:
        with pytest.raises(ValueError):common.raw_arrays(bad,0,6,30)


def test_pre_capture_unset_widths_are_not_training_labels(source):
    _,data,_,_=source
    widths=data['width_cmd'].copy();widths[0]=float('nan')
    common.raw_arrays(dict(data,width_cmd=widths),0,6,30)
    widths[2]=float('nan')
    with pytest.raises(ValueError):common.raw_arrays(dict(data,width_cmd=widths),0,6,30)


def test_fresh_and_changed_inputs_are_deferred(tmp_path):
    p=tmp_path/'fresh.json';p.write_text('{}')
    with pytest.raises(common.DeferredInput):common.InputStore(60).add(p)
    store=common.InputStore(0);store.add(p);p.write_text('{"changed":true}')
    assert store.changed()==[str(p.resolve())]


def test_content_changes_with_restored_size_and_mtime_are_detected(tmp_path):
    p=tmp_path/'same-size.txt';p.write_text('aaaa');store=common.InputStore(0);store.add(p);s=p.stat()
    p.write_text('bbbb');os.utime(p,ns=(s.st_atime_ns,s.st_mtime_ns))
    assert store.changed()==[str(p.resolve())]


def test_instability_does_not_count_partial_recording_boundaries():
    policy,_=common.load_policy()
    width=[.004]*30+[.1]+[.004]*30
    result=common.command_instability(width,30,policy)
    assert result['short_completed_close_pulses']==[] and len(result['brief_reopenings'])==1
    assert common.command_instability([.004]*2+[.1]*30,30,policy)['short_completed_close_pulses']==[]


def test_camera_full_decode_and_corrupt_frame_count(source):
    run,_,_,tmp=source;store=common.InputStore(0)
    value=inspect_video(run/'main.mp4',store,'full',8,[48,64,3],30,tmp/'output/camera')
    assert value['decoded_frames']==8 and value['decode_verified']
    assert (tmp/'output/camera_last.jpg').is_file()
    with pytest.raises(ValueError,match='FRAME_COUNT'):inspect_video(run/'main.mp4',store,'full',9)
    assert not inspect_video(run/'main.mp4',store,'header',8)['decode_verified']


def test_attachment_events_are_not_physical_grasp_proof():
    events=[{'t_s':0,'arm':'Left','event':'attach','nodes':3},
        {'t_s':.1,'arm':'Right','event':'attach','nodes':0},
        {'t_s':.2,'arm':'Right','event':'attach','nodes':3},
        {'t_s':.8,'arm':'Right','event':'detach'}]
    value=common.attachment_metrics(events,1.)
    assert value['right_attachment'] and value['failed_attempts']['Right']==1
    assert abs(value['simultaneous_attachment_longest_s']-.6)<1e-9
    policy,_=common.load_policy();fields,status=common.apply_review('a','abc',{},policy)
    assert status=='NOT_REVIEWED' and all(v is None for v in fields.values())


def test_three_valued_full_task_and_denominator():
    assert common.tri_and([True,None]) is None
    assert common.tri_and([False,None]) is False
    assert common.tri_and([True,True]) is True
    assert common.rate([True,False,None])=={'pass':1,'fail':1,'unknown':1,'denominator':3}


def test_stale_review_and_unattributed_review_do_not_approve():
    policy,_=common.load_policy();entry={'source_fingerprint':'old','reviewer':'r','reviewed_at':'now','checks':{k:True for k in policy['manual_fields']}}
    fields,status=common.apply_review('a','new',{'a':entry},policy)
    assert status=='STALE_REVIEW_FINGERPRINT' and all(v is None for v in fields.values())
    entry['source_fingerprint']='new';entry['reviewer']=''
    assert common.apply_review('a','new',{'a':entry},policy)[1]=='MISSING_REVIEW_ATTRIBUTION'


def test_raw_acceptance_never_writes_source_and_requires_endpoint_review(source):
    run,_,meta,tmp=source;before={str(p):common.sha(p) for p in (tmp/'input').rglob('*') if p.is_file()}
    policy,_=common.load_policy();policy=dict(policy,min_simultaneous_attachment_s=.05)
    output=tmp/'output';output.mkdir()
    value=accept.audit_episode(meta,'train',{'source_root':tmp},output,common.InputStore(0),policy,{},'full',0)
    assert value['integrity_status']=='PASS',value
    assert value['objective_quality_status']=='PASS' and value['status']=='PENDING_REVIEW'
    assert value['physical_grasp_verified'] is None and not value['training_eligible']
    assert value['trimmed_tail_s']>0
    assert {str(p):common.sha(p) for p in (tmp/'input').rglob('*') if p.is_file()}==before


def test_missing_camera_is_deferred_not_silently_accepted(source):
    run,_,meta,tmp=source;(run/'wrist_right.mp4').unlink();policy,_=common.load_policy()
    row=accept.audit_episode(meta,'train',{'source_root':tmp},tmp/'out',common.InputStore(0),policy,{},'full',0)
    assert row['status']=='DEFERRED' and not row['training_eligible']


def test_ready_requires_matching_complete_review_of_selected_segment(source):
    _,_,meta,tmp=source;policy,_=common.load_policy();policy=dict(policy,min_simultaneous_attachment_s=.05)
    first=accept.audit_episode(meta,'train',{'source_root':tmp},tmp/'first',common.InputStore(0),policy,{},'full',0)
    review={'source_fingerprint':first['source_fingerprint'],'reviewer':'test reviewer','reviewed_at':'2026-11-16T00:00:00Z',
            'checks':{k:True for k in policy['manual_fields']}}
    ready=accept.audit_episode(meta,'train',{'source_root':tmp},tmp/'second',common.InputStore(0),policy,{first['uid']:review},'full',0)
    assert ready['status']=='READY' and ready['training_eligible'] and ready['physical_grasp_verified'] is True
    changed=dict(meta,training_frames=5)
    stale=accept.audit_episode(changed,'train',{'source_root':tmp},tmp/'third',common.InputStore(0),policy,{first['uid']:review},'full',0)
    assert stale['review_status']=='STALE_REVIEW_FINGERPRINT' and not stale['training_eligible']


def test_duplicate_sources_do_not_inflate_training_counts():
    rows=[{'uid':'train:0','split':'train','source':'same'},{'uid':'train:1','split':'train','source':'same'}]
    assert accept.duplicate_sources(rows)==[{'first':'train:0','duplicate':'train:1','source':'same'}]


def test_train_validation_overlap_is_blocking():
    rows=[{'uid':'train:0','split':'train','source':'same'}, {'uid':'val:0','split':'validation','source':'same'}]
    assert accept.split_overlap(rows)[0]['kind']=='SAME_SOURCE_EPISODE'
    assert accept.split_overlap(rows)[0]['blocking']


def test_same_seed_does_not_make_model_comparison_paired():
    a=[{'uid':'case','seed':1,'initial_state_fingerprint':'different','executor_fingerprint':'same'}]
    b={'episodes':[{'uid':'case','seed':1,'initial_state_fingerprint':'other','executor_fingerprint':'same'}]}
    assert not score_offline.compare_initial_states(a,b)['strict_paired_protocol_and_initial_states']


def test_comparison_rejects_header_only_or_incomplete_reports():
    row={'uid':'case','initial_state_fingerprint':'same','executor_fingerprint':'same','integrity_status':'PASS','scene_context_fingerprint':'recorded-context'}
    baseline={'episodes':[dict(row)],'policy_sha256':'policy'}
    assert score_offline.comparison_summary([row],baseline,'policy')['controlled_comparison_eligible']
    incomplete=dict(row,integrity_status='PENDING_FULL_VIDEO_DECODE')
    assert not score_offline.comparison_summary([incomplete],baseline,'policy')['controlled_comparison_eligible']
    missing=dict(row,scene_context_fingerprint=None)
    assert not score_offline.comparison_summary([missing],baseline,'policy')['controlled_comparison_eligible']


def test_raw_preview_uses_selected_endpoint_not_final_raw_frame(source):
    from PIL import Image
    run,_,meta,tmp=source;policy,_=common.load_policy()
    row=accept.audit_episode(meta,'train',{'source_root':tmp},tmp/'out',common.InputStore(0),policy,{},'full',0)
    media=row['videos']['main'];assert media['preview_frame_range']==[0,5]
    image=np.array(Image.open(media['preview_prefix']+'_last.jpg'))
    assert abs(float(image.mean())-60)<5  # raw frame 7 is 84, selected frame 5 is 60


def test_re_review_template_keeps_original_attribution(tmp_path):
    policy,_=common.load_policy();review={'reviewer':'first reviewer','reviewed_at':'2026-11-16T00:00:00Z','notes':'observed'}
    row={'uid':'case','status':'PENDING_REVIEW','videos':{},'source_fingerprint':'hash','review_record':review,
         'manual':{k:True for k in policy['manual_fields']}}
    write_report({'policy':policy,'episodes':[row]},tmp_path)
    saved=json.loads((tmp_path/'review_template.json').read_text())['episodes'][0]
    assert saved['reviewer']==review['reviewer'] and saved['reviewed_at']==review['reviewed_at'] and saved['notes']=='observed'


def test_missing_cases_remain_in_fixed_denominator(tmp_path,monkeypatch):
    monkeypatch.setattr(common,'ROOT',tmp_path)
    cases=[{'case_id':str(i),'seed':i,'path':str(tmp_path/'missing'/str(i)),'action_noise_seed':i} for i in range(3)]
    manifest=tmp_path/'cases.json';common.dump(manifest,{'role':'fixture','fps':30,'cases':cases})
    output=tmp_path/'experiments/evaluation/score'
    score_offline.main(['--manifest',str(manifest),'--output',str(output)])
    result=json.loads((output/'results.json').read_text())
    assert result['planned_case_count']==3
    assert result['metrics']['right_attachment']['unknown']==3
    assert result['metrics']['right_attachment']['denominator']==3


def test_outputs_cannot_be_placed_in_sources(tmp_path,monkeypatch):
    monkeypatch.setattr(common,'ROOT',tmp_path)
    with pytest.raises(ValueError):common.output_directory(tmp_path/'qjl'/'output','data_acceptance')
    source=tmp_path/'experiments/data_acceptance/source';source.mkdir(parents=True)
    with pytest.raises(ValueError):common.output_directory(source/'output','data_acceptance',[source])


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-1,2,True])
def test_nonfinite_or_invalid_fraction_cannot_pass(value):
    with pytest.raises(ValueError):common.validate_fraction(value,'fixture')


def test_parquet_alignment_rejects_label_and_prompt_errors(source):
    import pyarrow as pa
    import pyarrow.parquet as pq
    _,arrays,_,tmp=source;state,actions,_=common.raw_arrays(arrays,0,6,30)
    def table(a,prompt=0):
        return pa.table({'observation.state':pa.array(state.tolist(),type=pa.list_(pa.float32(),14)),
            'action':pa.array(a.tolist(),type=pa.list_(pa.float32(),14)), 'timestamp':np.arange(6)/30,
            'frame_index':np.arange(6),'episode_index':np.zeros(6,dtype=int),'index':np.arange(6),'task_index':[prompt]*6})
    p=tmp/'labels.parquet';pq.write_table(table(actions),p)
    assert accept.parquet_checks(p,common.InputStore(0),0,state,actions,30,0,{0:'task'},'task')['all_actions_match_latest_past_command']
    wrong=actions.copy();wrong[:,0]+=.1;pq.write_table(table(wrong),p)
    with pytest.raises(ValueError,match='LATEST_PAST_COMMAND'):accept.parquet_checks(p,common.InputStore(0),0,state,actions,30,0,{0:'task'},'task')
    pq.write_table(table(actions,prompt=2),p)
    with pytest.raises(ValueError,match='TASK_PROMPT'):accept.parquet_checks(p,common.InputStore(0),0,state,actions,30,0,{0:'task'},'task')


def test_review_html_export_is_bound_to_source_and_defaults_unknown(tmp_path):
    policy,sha=common.load_policy();row={'uid':'train:0','split':'train','episode_index':0,'status':'PENDING_REVIEW',
        'source_fingerprint':'hash','videos':{},'errors':[]}
    write_report({'policy':policy,'policy_sha256':sha,'episodes':[row]},tmp_path)
    template=json.loads((tmp_path/'review_template.json').read_text())
    assert template['episodes'][0]['source_fingerprint']=='hash'
    assert all(v is None for v in template['episodes'][0]['checks'].values())
    assert 'fetch(' not in (tmp_path/'index.html').read_text()


def test_normalization_rejects_validation_statistics(tmp_path):
    train=tmp_path/'train';(train/'meta').mkdir(parents=True);assets=tmp_path/'assets';assets.mkdir()
    common.dump(train/'meta/source_episodes.json',[]);common.dump(train/'meta/info.json',{'total_episodes':0,'total_frames':0})
    p={'train_dataset':str(train),'validation_used_for_statistics':True,'unseen_used_for_statistics':False,
       'source_manifest_sha256':common.sha(train/'meta/source_episodes.json'),'train_episodes':0,'train_frames':0,
       'action_horizon':50,'delta_mask':[True]*6+[False]+[True]*6+[False]}
    common.dump(assets/'statistics_provenance.json',p);common.dump(assets/'norm_stats.json',{'norm_stats':{}})
    store=common.InputStore(0);store.add(train/'meta/source_episodes.json')
    result=accept.normalization_check(assets,train,store)
    assert result['status']=='FAIL' and 'VALIDATION_USED' in result['error']
