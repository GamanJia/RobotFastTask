"""Verify action replay and initialization, retaining all observed outcomes."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__);p.add_argument('batch',type=Path);a=p.parse_args()
results=[]
for source in json.loads((a.batch/'source_episodes.json').read_text()):
    d=a.batch/source['name'];r=json.loads((d/'report.json').read_text())
    assert not r.get('replay_expert_controller_used')
    assert not r.get('replay_conditional_on_expert_targets')
    seeded=source.get('initialization')=='source_seeded'
    initialization_check={}
    diffs=None
    if seeded:
        assert not r.get('replay_state') and not r.get('replay_initialized_from_checkpoint')
        assert not r.get('replay_warmup_steps') and not r.get('replay_initialization_dt_s')
        root=Path(__file__).resolve().parents[2]
        original_dir=root/source['source_episode']['run']
        report_bytes=(original_dir/'report.json').read_bytes()
        assert hashlib.sha256(report_bytes).hexdigest()==source['source_report_sha256']
        original_report=json.loads(report_bytes)
        fields=['garment','seed','settle_s','gravity_m_s2','belt_speed_m_s','rest','bend_k','grip_stiffness','grip_effort']
        for key in fields:
            assert r[key]==original_report[key],(key,r[key],original_report[key])
        assert json.loads((d/'expert_params.json').read_text())==json.loads((original_dir/'expert_params.json').read_text())
        crumple_keys=['mode','pinch_vertex','yaw_rad','pin_world_m','pinned_nodes','center_world_m','spin_rad','tilt_rad','lift_m']
        for key in crumple_keys:
            assert r['crumple'].get(key)==original_report['crumple'].get(key),key
        initialization_check={'method':'source_seeded','source_parameters_match':True,
                              'runtime_position_restore_used':False,
                              'note':'Same cloth, seed and crumpling parameters; initial physical state may differ, as documented in the handoff.'}
    else:
        assert hashlib.sha256(Path(source['checkpoint']).read_bytes()).hexdigest()==source['checkpoint_sha256']
        with np.load(d/'belt_start_state.npz') as restored,np.load(source['checkpoint']) as original:
            diffs={k:float(np.max(np.abs(restored[k]-original[k]))) for k in ['nodal_state','q','dq']}
            assert max(diffs.values())==0,diffs
    with np.load(source['actions']) as tape,np.load(d/'joints.npz') as z:
        start=int(z['settle_steps'])+round(float(tape['start_time_s'])/float(z['dt_s']))
        mask=z['cmd_tick']>=start;idx=np.minimum((z['cmd_tick'][mask]-start)//3,len(tape['actions'])-1)
        assert len(idx)>0
        actual=np.concatenate([np.concatenate([z['q_cmd'][mask,i,:6],z['width_cmd'][mask,i,None]],axis=1) for i in range(2)],axis=1)
        np.testing.assert_allclose(actual,tape['actions'][idx],atol=1e-7)
    log=(d/'run.log').read_text(errors='replace')
    fatal=any(s in log for s in ['Deformable surface contact buffer overflow','CUDA error:','CUDA out of memory'])
    b=json.loads((d/'body.json').read_text())
    engine_path=d/'restore_engine_check.json'
    engine=json.loads(engine_path.read_text()) if engine_path.exists() else None
    engine_verified=bool(engine and engine.get('checked_direct_physx_view')
                         and engine['position_max_error_m'] <= 1e-6
                         and engine['velocity_max_error_m_s'] <= 1e-6)
    result={'name':source['name'],'commands_match':True,'restored_state_max_difference':diffs,
            'body_coverage':b['body_coverage'],'runtime_fatal':fatal,
            'successful_grasps':sum(e.get('event')=='attach' and e.get('nodes',0)>=3 for e in r['attach_log']),
            'direct_engine_restore_verified':engine_verified,'direct_engine_restore_check':engine,
            'initialization_check':initialization_check,
            'protocol_supported_for_final_acceptance':seeded,
            'machine_checks_passed':b['body_coverage']>=.8 and not fatal and seeded,
            'visual_review_required':True}
    (d/'acceptance.json').write_text(json.dumps(result,indent=2)+'\n');results.append(result)
summary={'episodes':len(results),'machine_checks_passed':sum(r['machine_checks_passed'] for r in results),'results':results,
         'scope':'Pure exported action replay. Seeded runs verify source initialization parameters, allowing documented physical randomness. Historical checkpoint runs retain their separate restore checks. All outcomes retained; inspect images/videos before acceptance.'}
(a.batch/'acceptance_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
