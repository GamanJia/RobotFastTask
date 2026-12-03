"""Small CPU helpers. All input access is read-only; outputs are separate."""
from __future__ import annotations
import ctypes
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAMERAS = ('main', 'wrist_left', 'wrist_right')
JOINT_NAMES = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint', 'wrist_1_joint',
               'wrist_2_joint', 'wrist_3_joint', 'left_main_joint', 'left_tip_joint', 'right_main_joint', 'right_tip_joint']


def cpu_only():
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    os.sched_setaffinity(0, {32})
    mask = ctypes.c_ulong(2)
    if ctypes.CDLL('libnuma.so.1').set_mempolicy(2, ctypes.byref(mask), 64) != 0:
        raise RuntimeError('Offline tools require NUMA1 memory binding')


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):value.update(chunk)
    return value.hexdigest()


def signature(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


class DeferredInput(Exception):
    """A producer may still be writing; do not classify it as bad data."""


class InputStore:
    def __init__(self, minimum_age=60):
        self.minimum_age = minimum_age
        self.files = {}

    def add(self, path):
        path = Path(path).resolve()
        if not path.is_file():raise DeferredInput(f'MISSING_FILE: {path}')
        before = signature(path)
        if time.time() - path.stat().st_mtime < self.minimum_age:
            raise DeferredInput(f'RECENT_FILE_WAIT_FOR_FINALIZATION: {path}')
        key = str(path)
        if key in self.files:
            if self.files[key]['signature'] != before:raise DeferredInput(f'INPUT_CHANGED: {path}')
            return path
        digest = sha(path)
        if before != signature(path):raise DeferredInput(f'INPUT_CHANGED: {path}')
        self.files[key] = {'signature': before, 'sha256': digest}
        return path

    def json(self, path):return json.loads(self.add(path).read_text())

    def npz(self, path):
        with np.load(self.add(path), allow_pickle=False) as data:return {k:data[k] for k in data.files}

    def changed(self):
        changed = []
        for name, entry in self.files.items():
            try:
                if signature(name) != entry['signature'] or sha(name)!=entry['sha256']:changed.append(name)
            except OSError:changed.append(name)
        return changed

    def fingerprint(self, paths):
        content = {str(Path(p).resolve()):self.files[str(Path(p).resolve())]['sha256'] for p in paths}
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def load_policy(path=None):
    path = Path(path) if path else Path(__file__).with_name('policy.json')
    policy = json.loads(path.read_text())
    if policy['version'] != 'ur3_quality_v1':raise ValueError('Unknown policy version')
    if not 0 < policy['min_body_coverage'] <= 1:raise ValueError('Invalid coverage threshold')
    for key in ['min_on_belt_fraction','min_below_3cm_fraction']:
        if not 0<=policy[key]<=1:raise ValueError('Invalid fraction threshold')
    if type(policy['min_attachment_nodes']) is not int or policy['min_attachment_nodes']<1:raise ValueError('Invalid node threshold')
    if policy['fps']<=0 or not 0<policy['close_width_m']<.145:raise ValueError('Invalid timing/width policy')
    if policy['min_simultaneous_attachment_s'] < 0 or policy['source_stability_age_s'] < 0:
        raise ValueError('Invalid duration')
    return policy, sha(path)


def output_directory(path, kind, input_roots=()):
    path = Path(path).resolve()
    allowed = ROOT / 'experiments' / kind
    if not path.is_relative_to(allowed) or path == allowed:
        raise ValueError(f'Outputs must be in a new subdirectory of {allowed}')
    if any(path.is_relative_to(Path(p).resolve()) for p in input_roots):
        raise ValueError('Never write inside an input dataset/recording')
    if path.exists():raise ValueError('Output already exists; use a new report directory')
    path.mkdir(parents=True)
    return path


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def in_dataset(dataset, template, **fields):
    result = (Path(dataset) / template.format(**fields)).resolve()
    if not result.is_relative_to(Path(dataset).resolve()):raise ValueError('Metadata path escapes dataset')
    return result


def nominal_width(angle):
    return np.clip(.145 - 2 * (.064 * (1 - np.cos(angle)) + .0582 * np.sin(angle)), 0, .145)


def raw_arrays(data, start, count, fps):
    if not np.isfinite(float(data['dt_s'])) or float(data['dt_s'])<=0:raise ValueError('INVALID_PHYSICS_DT')
    for key in ['frame_tick','cmd_tick']:
        if data[key].ndim!=1 or not len(data[key]):raise ValueError('INVALID_TICK_ARRAY_SHAPE')
        if not np.issubdtype(data[key].dtype,np.integer):raise ValueError('TICKS_MUST_BE_INTEGER')
        if np.any(np.diff(data[key]) <= 0):raise ValueError('NONMONOTONIC_' + key)
    if list(data['joint_names']) != JOINT_NAMES:raise ValueError('UNEXPECTED_JOINT_ORDER')
    if list(data['arms']) != ['Left','Right']:raise ValueError('UNEXPECTED_ARM_ORDER')
    q, ft = data['q'], data['frame_tick']
    if q.shape != (len(ft),2,10) or not np.isfinite(q).all():raise ValueError('INVALID_RAW_JOINTS')
    if data['q_cmd'].shape!=(len(data['cmd_tick']),2,10) or not np.isfinite(data['q_cmd']).all():raise ValueError('INVALID_RAW_COMMAND_JOINTS')
    if data['width_cmd'].shape!=(len(data['cmd_tick']),2):raise ValueError('INVALID_RAW_COMMAND_WIDTHS')
    # The logger uses NaN widths during pre-capture settling (no width command).
    # They are not training labels. All commands in the recorded interval and
    # the latest-past command selected for every label must still be finite.
    recorded_widths=data['width_cmd'][data['cmd_tick']>=ft[0]]
    if not np.isfinite(recorded_widths).all():raise ValueError('INVALID_RAW_COMMAND_WIDTHS')
    if np.any((recorded_widths < -1e-6) | (recorded_widths > .145+1e-6)):
        raise ValueError('INVALID_ACTION_GRIPPER_UNITS_OR_RANGE')
    if np.any(np.abs(np.diff(ft) * float(data['dt_s']) - 1 / fps) > 1e-5):
        raise ValueError('RAW_FRAME_RATE_MISMATCH')
    if start < 0 or count <= 0 or start+count > len(ft):raise ValueError('INVALID_SELECTED_FRAME_RANGE')
    selected = slice(start,start+count)
    idx = np.searchsorted(data['cmd_tick'], ft[selected], side='right') - 1
    if np.any(idx < 0):raise ValueError('NO_PAST_COMMAND_FOR_FRAME')
    actions = np.concatenate([np.concatenate([data['q_cmd'][idx,i,:6],data['width_cmd'][idx,i,None]],axis=1) for i in range(2)],axis=1).astype(np.float32)
    state = np.concatenate([np.concatenate([q[selected,i,:6],nominal_width(q[selected,i,6])[:,None]],axis=1) for i in range(2)],axis=1).astype(np.float32)
    if not np.isfinite(actions).all():raise ValueError('NONFINITE_SELECTED_ACTIONS')
    if np.any((actions[:,[6,13]] < -1e-6) | (actions[:,[6,13]] > .145+1e-6)):
        raise ValueError('INVALID_ACTION_GRIPPER_UNITS_OR_RANGE')
    times = (ft - int(data['settle_steps'])) * float(data['dt_s'])
    return state, actions, times


def validate_fraction(value,name):
    if value is None:return
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not 0<=value<=1:
        raise ValueError('INVALID_FRACTION:'+name)


def attachment_metrics(events, end, minimum_nodes=3, start=0.):
    active, intervals = {}, {'Left':[], 'Right':[]}
    failed = {'Left':0,'Right':0}
    previous = -float('inf')
    for event in events:
        t = float(event['t_s'])
        if t < previous-1e-6:raise ValueError('NONMONOTONIC_ATTACHMENT_EVENTS')
        previous=t;side=event.get('arm')
        if side not in intervals:continue
        if event['event']=='attach':
            if event.get('nodes',0)<minimum_nodes:failed[side]+=1;continue
            if side in active:raise ValueError('ATTACH_WITHOUT_PREVIOUS_DETACH')
            active[side]=t
        elif event['event']=='detach' and side in active:
            begin=active.pop(side)
            if min(t,end)>max(begin,start):intervals[side].append([max(begin,start),min(t,end)])
    for side,begin in active.items():
        if end>max(begin,start):intervals[side].append([max(begin,start),end])
    overlaps=[]
    for a,b in intervals['Left']:
        for c,d in intervals['Right']:
            if min(b,d)>max(a,c):overlaps.append([max(a,c),min(b,d)])
    return {'intervals':intervals, 'failed_attempts':failed,
            'left_attachment':bool(intervals['Left']), 'right_attachment':bool(intervals['Right']),
            'simultaneous_attachment_total_s':sum(b-a for a,b in overlaps),
            'simultaneous_attachment_longest_s':max((b-a for a,b in overlaps),default=0.),
            'simultaneous_intervals':overlaps}


def closure_evidence(data, attachments, policy):
    t=(data['frame_tick']-int(data['settle_steps']))*float(data['dt_s'])
    widths=nominal_width(data['q'][:,:,6]);result={}
    for arm,side in enumerate(['Left','Right']):
        mask=np.zeros(len(t),bool)
        for a,b in attachments['intervals'][side]:mask |= (t>=a)&(t<=b)
        result[side]={'samples_during_attachment':int(mask.sum()),
            'nominal_closed_observed':bool(np.any(mask & (widths[:,arm]<=policy['close_width_m']))) if mask.any() else None,
            'minimum_nominal_width_mm':float(widths[mask,arm].min()*1000) if mask.any() else None}
    return result


def longest_stall(data, end, speed_threshold):
    q=data['q'][:,:,:6];t=(data['frame_tick']-int(data['settle_steps']))*float(data['dt_s'])
    if len(t)<2:return 0.
    speed=np.max(np.abs(np.diff(q,axis=0))/np.diff(t)[:,None,None],axis=(1,2))
    moving=np.flatnonzero((speed>=speed_threshold)&(t[:-1]<=end))
    if len(moving)<2:return 0.
    best=0.;begin=None
    for i in range(int(moving[0]),int(moving[-1])+1):
        if speed[i]<speed_threshold:
            if begin is None:begin=t[i]
        elif begin is not None:best=max(best,float(t[i]-begin));begin=None
    return best


def recompute_final_body(run, report, store):
    garment=Path(report['garment'])
    flat=store.npz(garment/'flat.npz')['positions'];kp=store.json(garment/'keypoints.json')
    final=store.npz(Path(run)/'final_cloth.npz')['positions']
    if final.shape != flat.shape or not np.isfinite(final).all():raise ValueError('INVALID_FINAL_CLOTH')
    fc=flat[:,:2]-flat[:,:2].mean(0);names=kp['names']
    if kp.get('body_hw'):hw=kp['body_hw']
    elif 'hem_corner_l' in names and 'hem_corner_r' in names:
        hw=float(np.mean([abs(fc[names['hem_corner_l'],0]),abs(fc[names['hem_corner_r'],0])]))
    else:hw=float(np.percentile(np.abs(fc[fc[:,1]<fc[:,1].min()+.05,0]),99))
    mask=np.abs(fc[:,0])<=hw
    cells=lambda p:len(np.unique(np.floor(p[:,:2]/.01).astype(np.int64),axis=0))
    return float(cells(final[mask])/cells(flat[mask]))


def tri_and(values):
    if any(v is False for v in values):return False
    if any(v is None for v in values):return None
    return True


def apply_review(uid, fingerprint, reviews, policy):
    entry=reviews.get(uid)
    fields={k:None for k in policy['manual_fields']}
    if not entry:return fields,'NOT_REVIEWED'
    if entry.get('source_fingerprint')!=fingerprint:return fields,'STALE_REVIEW_FINGERPRINT'
    if not entry.get('reviewer') or not entry.get('reviewed_at'):return fields,'MISSING_REVIEW_ATTRIBUTION'
    for k in fields:
        value=entry.get('checks',{}).get(k)
        if value is not None and type(value) is not bool:raise ValueError('Review checks must be true/false/null')
        fields[k]=value
    return fields,'COMPLETE' if all(v is not None for v in fields.values()) else 'PARTIAL'


def load_reviews(path):
    if not path:return {}
    obj=json.loads(Path(path).read_text())
    rows=obj.get('episodes',[])
    if len({e['uid'] for e in rows})!=len(rows):raise ValueError('Duplicate human review UID')
    return {e['uid']:e for e in rows}


def rate(values):
    return {'pass':sum(v is True for v in values),'fail':sum(v is False for v in values),
            'unknown':sum(v is None for v in values),'denominator':len(values)}


def command_instability(widths,fps,policy):
    closed=np.asarray(widths)<=policy['close_width_m']
    def spans(active):
        edge=np.diff(np.r_[False,active,False].astype(int));out=[]
        for a,b in zip(np.flatnonzero(edge==1),np.flatnonzero(edge==-1)):
            if a>0 and b<len(active) and (b-a)/fps<policy['short_pulse_s']:
                out.append({'start_frame':int(a),'end_frame_exclusive':int(b),'duration_s':float((b-a)/fps)})
        return out
    return {'short_completed_close_pulses':spans(closed),'brief_reopenings':spans(~closed)}
