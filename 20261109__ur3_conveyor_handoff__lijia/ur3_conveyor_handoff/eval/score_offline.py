"""Score a fixed saved-case manifest. No policy, simulator or training launch."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
import re
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def score_case(case,context,output,store,policy,reviews,mode):
    import numpy as np
    from quality.common import attachment_metrics,closure_evidence,recompute_final_body,apply_review,tri_and,DeferredInput,validate_fraction,command_instability,raw_arrays
    from quality.media import inspect_video
    sys.path.insert(0,str(ROOT/'eval/diagnostics'))
    from execution_chain import command_alignment
    uid=case['case_id'];path=Path(case['path']);path=path if path.is_absolute() else ROOT/path
    row={'uid':uid,'split':'evaluation','episode_index':case['seed'],'status':'PENDING','integrity_status':'PENDING',
        'errors':[],'warnings':[],'quality_failures':[],'videos':{},'metrics':{},'source':str(path.resolve())}
    used=[]
    def track(p):
        p=store.add(p);used.append(p);return p
    try:
        report=store.json(track(path/'report.json'));body=store.json(track(path/'body.json'))
        launch=store.json(track(path/'launch.json'))
        if launch.get('parameter_dtype')!=context['parameter_dtype']:raise ValueError('PARAMETER_DTYPE_PROTOCOL_MISMATCH')
        data=store.npz(track(path/'joints.npz'));actions=store.json(track(path/'policy_actions.json'))
        raw_arrays(data,0,len(data['frame_tick']),context['fps'])
        if report.get('grasp_mode')!='attach':raise ValueError('UNSUPPORTED_GRASP_EVIDENCE_ADAPTER')
        if (path/'run.log').is_file():
            with track(path/'run.log').open(errors='replace') as stream:
                for line in stream:
                    if any(marker in line for marker in ['Deformable surface contact buffer overflow','CUDA error:','CUDA out of memory','Fatal Python error']):
                        raise ValueError('RUNTIME_ERROR_IN_SOURCE_LOG')
        state=store.npz(track(path/'belt_start_state.npz'))
        track(path/'final_cloth.npz');garment=Path(report['garment']);track(garment/'flat.npz');track(garment/'keypoints.json')
        settings=report['learned_policy']
        if settings.get('expert_controller_used') or settings.get('expert_grasp_targets_used'):
            raise ValueError('EXPERT_CONTROLLER_OR_TARGETS_USED_IN_MODEL_EVALUATION')
        expected=context['expected_policy']
        for key,value in expected.items():
            if settings.get(key)!=value:raise ValueError('POLICY_PROTOCOL_MISMATCH:'+key)
        if settings.get('action_noise_seed')!=case['action_noise_seed']:raise ValueError('ACTION_NOISE_SEED_MISMATCH')
        if report.get('runtime_provenance',{}).get('environment_source_sha256_at_import')!=context['environment_source_sha256']:
            raise ValueError('ENVIRONMENT_SOURCE_PROTOCOL_MISMATCH')
        scene_context=report.get('runtime_provenance',{}).get('scene_context_sha256')
        if scene_context is not None and not re.fullmatch('[0-9a-f]{64}',scene_context):raise ValueError('INVALID_SCENE_CONTEXT_FINGERPRINT')
        if context.get('scene_context_sha256') and scene_context!=context['scene_context_sha256']:
            raise ValueError('SCENE_CONTEXT_PROTOCOL_MISMATCH')
        row['scene_context_fingerprint']=scene_context
        if report['seed']!=case['seed']:raise ValueError('EVALUATION_SEED_MISMATCH')
        count=int(round(context['control_duration_s']*context['fps']))
        if len(actions)!=count or [a['frame'] for a in actions]!=list(range(count)):raise ValueError('INCOMPLETE_ACTION_RECORD')
        executed=np.array([a['executed_action'] for a in actions]);raw=np.array([a['raw_action'] for a in actions])
        if executed.shape!=(count,14) or raw.shape!=(count,14) or not np.isfinite(executed).all() or not np.isfinite(raw).all():raise ValueError('INVALID_ACTION_ARRAY')
        if [bool(a['queried']) for a in actions]!=[i%expected['execute_steps_per_query']==0 for i in range(count)]:
            raise ValueError('POLICY_QUERY_CADENCE_MISMATCH')
        command_alignment(data,executed,context['fps'])
        times=(data['frame_tick']-int(data['settle_steps']))*float(data['dt_s']);end=float(times[-1])
        if end+1/context['fps']<context['control_duration_s']+context['hold_duration_s']-.05:raise ValueError('INCOMPLETE_HOLD_RECORDING')
        attachment=attachment_metrics(report['attach_log'],end,policy['min_attachment_nodes'])
        row['attachment']=attachment;row['joint_closure_proxy']=closure_evidence(data,attachment,policy)
        computed=recompute_final_body(path,report,store)
        if not np.isfinite(float(body['body_coverage'])) or abs(computed-body['body_coverage'])>1.5e-4:raise ValueError('BODY_METRIC_MISMATCH')
        row['final_body_coverage']=computed;row['on_belt_fraction']=report.get('on_belt_fraction');row['below_3cm_fraction']=report.get('low_fraction')
        validate_fraction(row['on_belt_fraction'],'on_belt');validate_fraction(row['below_3cm_fraction'],'below_3cm')
        initial=hashlib.sha256()
        for key in ['nodal_state','q','dq']:
            if key not in state:raise ValueError('MISSING_INITIAL_STATE_ARRAY')
            x=state[key]
            if not np.isfinite(x).all():raise ValueError('NONFINITE_INITIAL_STATE')
            initial.update(str(x.shape).encode());initial.update(str(x.dtype).encode());initial.update(x.tobytes())
        row['initial_state_fingerprint']=initial.hexdigest()
        control={k:v for k,v in settings.items() if k not in ['experiment','checkpoint_step','model_kind','queries']}
        control['environment_source_sha256']=context['environment_source_sha256'];control['parameter_dtype']=launch['parameter_dtype']
        row['executor_fingerprint']=hashlib.sha256(json.dumps(control,sort_keys=True).encode()).hexdigest()
        for camera in ['main','wrist_left','wrist_right']:
            p=track(path/(camera+'.mp4'))
            row['videos'][camera]=inspect_video(p,store,mode,len(times),fps=context['fps'],preview=output/'previews'/f'{uid}_{camera}')
        if report.get('replay_expert_controller_used') or report.get('replay_conditional_on_expert_targets'):
            raise ValueError('EXPERT_CONTROLLER_OR_TARGETS_USED_IN_MODEL_EVALUATION')
        used=list(dict.fromkeys(used));row['source_files']=[str(p) for p in used]
        row['source_fingerprint']=store.fingerprint(used)
        manual,status=apply_review(uid,row['source_fingerprint'],reviews,policy);row['manual']=manual;row['review_status']=status
        row['review_record']=reviews.get(uid) if status in ['COMPLETE','PARTIAL'] else None
        row['metrics']={'left_attachment':attachment['left_attachment'],'right_attachment':attachment['right_attachment'],
            'bilateral_attachment':attachment['left_attachment'] and attachment['right_attachment'],
            'stable_attachment_overlap_proxy':attachment['simultaneous_attachment_longest_s']>=policy['min_simultaneous_attachment_s'],
            'physical_grasp_left_verified':manual['physical_grasp_left'],'physical_grasp_right_verified':manual['physical_grasp_right'],
            'stable_handoff_verified':manual['stable_handoff'],'endpoint_flat_verified':manual['endpoint_flat'],
            'endpoint_settled_verified':manual['endpoint_settled'],'body_threshold_met':computed>=policy['min_body_coverage'],
            'on_belt_threshold_met':None if report.get('on_belt_fraction') is None else report['on_belt_fraction']>=policy['min_on_belt_fraction'],
            'below_3cm_threshold_met':None if report.get('low_fraction') is None else report['low_fraction']>=policy['min_below_3cm_fraction']}
        row['metrics']['full_task_success']=tri_and(list(row['metrics'].values()))
        row['gripper_instability']={}
        for side,i in [('Left',6),('Right',13)]:
            row['gripper_instability'][side]=command_instability(executed[:,i],context['fps'],policy)
        row.update(status='SCORED' if mode=='full' else 'PENDING_FULL_VIDEO_DECODE',
                   integrity_status='PASS' if mode=='full' else 'PENDING_FULL_VIDEO_DECODE')
    except DeferredInput as e:
        row.update(status='DEFERRED',integrity_status='DEFERRED');row['errors'].append(str(e))
    except Exception as e:
        row.update(status='INCOMPLETE_OR_INVALID',integrity_status='FAIL');row['errors'].append(type(e).__name__+': '+str(e))
    return row


def compare_initial_states(current,baseline):
    ref={r['uid']:r for r in baseline['episodes']};comparisons=[]
    for row in current:
        old=ref.get(row['uid']);same=None
        if old and row.get('initial_state_fingerprint') and old.get('initial_state_fingerprint'):
            same=row['initial_state_fingerprint']==old['initial_state_fingerprint']
        executor_same=bool(old and row.get('executor_fingerprint') and row.get('executor_fingerprint')==old.get('executor_fingerprint'))
        scene_same=bool(old and row.get('scene_context_fingerprint') and row.get('scene_context_fingerprint')==old.get('scene_context_fingerprint'))
        comparisons.append({'case':row['uid'],'initial_states_exact_match':same,'executor_and_sampling_exact_match':executor_same,
                            'captured_scene_context_exact_match':scene_same})
    return {'cases':comparisons,'strict_paired_initial_states':bool(comparisons) and all(x['initial_states_exact_match'] is True for x in comparisons),
            'strict_paired_protocol_and_initial_states':bool(comparisons) and all(x['initial_states_exact_match'] is True and x['executor_and_sampling_exact_match'] for x in comparisons),
            'captured_scene_contexts_match':bool(comparisons) and all(x['captured_scene_context_exact_match'] for x in comparisons),
            'same_seed_does_not_prove_same_initial_state':True}


def comparison_summary(current,baseline,policy_hash):
    result=compare_initial_states(current,baseline)
    result['same_quality_policy']=baseline['policy_sha256']==policy_hash
    result['same_case_set']={r['uid'] for r in baseline['episodes']}=={r['uid'] for r in current}
    result['both_reports_complete']=bool(current and baseline['episodes']) and all(
        r.get('integrity_status')=='PASS' for r in current+baseline['episodes'])
    result['controlled_comparison_eligible']=all(result[k] for k in [
        'same_quality_policy','same_case_set','both_reports_complete','strict_paired_protocol_and_initial_states','captured_scene_contexts_match'])
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--policy',type=Path);parser.add_argument('--reviews',type=Path);parser.add_argument('--baseline-report',type=Path)
    parser.add_argument('--video-check',choices=['full','header'],default='full')
    args=parser.parse_args(argv)
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    from quality.common import cpu_only,load_policy,load_reviews,InputStore,output_directory,dump,rate
    cpu_only();from quality.reports import write_report
    policy,policy_hash=load_policy(args.policy);store=InputStore(policy['source_stability_age_s'])
    manifest_store=InputStore(0);manifest=manifest_store.json(args.manifest);store.files.update(manifest_store.files)
    if not manifest['cases'] or len({c['case_id'] for c in manifest['cases']})!=len(manifest['cases']):raise ValueError('Empty or duplicate case manifest')
    if any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',c['case_id']) for c in manifest['cases']):raise ValueError('Case IDs must be plain names, not paths')
    if manifest['fps']!=policy['fps']:raise ValueError('EVALUATION_FPS_MISMATCH')
    roots=[Path(c['path']) if Path(c['path']).is_absolute() else ROOT/c['path'] for c in manifest['cases']]
    output=output_directory(args.output,'evaluation',roots)
    if args.reviews:
        reference=InputStore(0);reference.add(args.reviews);store.files.update(reference.files)
    baseline=None
    if args.baseline_report:
        reference=InputStore(0);baseline=reference.json(args.baseline_report);store.files.update(reference.files)
    reviews=load_reviews(args.reviews)
    rows=[score_case(c,manifest,output,store,policy,reviews,args.video_check) for c in manifest['cases']]
    changed=store.changed()
    global_changed=any(p in {str(x.resolve()) for x in [args.manifest,args.reviews,args.baseline_report] if x} for p in changed)
    for row in rows:
        if global_changed or any(p in changed for p in row.get('source_files',[])):
            row.update(status='DEFERRED',integrity_status='DEFERRED');row['metrics']={};row['warnings'].append('INPUT_CHANGED_DURING_SCAN')
    keys=['left_attachment','right_attachment','bilateral_attachment','stable_attachment_overlap_proxy',
          'physical_grasp_left_verified','physical_grasp_right_verified','stable_handoff_verified','endpoint_flat_verified',
          'endpoint_settled_verified','body_threshold_met','on_belt_threshold_met','below_3cm_threshold_met','full_task_success']
    # Missing cases remain in the fixed denominator. Their outcomes are unknown.
    metrics={key:rate([r.get('metrics',{}).get(key) if r['integrity_status']=='PASS' else None for r in rows]) for key in keys}
    result={'kind':'saved_rollout_evaluation','evaluation_role':manifest['role'],'case_manifest_sha256':store.files[str(args.manifest.resolve())]['sha256'],
        'policy':policy,'policy_sha256':policy_hash,'episodes':rows,'metrics':metrics,'planned_case_count':len(manifest['cases']),
        'counts':dict(Counter(r['status'] for r in rows)),'changed_inputs':changed,'input_files':store.files,
        'training_started':False,'simulator_started':False,'gpu_used':False,
        'scope':'Scores saved artifacts only; attachment/proprioceptive proxies are separate from independently verified grasp/handoff/settling.'}
    if baseline is not None:result['comparison']=comparison_summary(rows,baseline,policy_hash)
    dump(output/'results.json',result);write_report(result,output)
    print(json.dumps({'output':str(output),'planned_cases':len(rows),'counts':result['counts'],'metrics':metrics},ensure_ascii=False),flush=True)
    return 2 if changed or any(r['integrity_status']=='FAIL' for r in rows) else 0


if __name__=='__main__':raise SystemExit(main())
