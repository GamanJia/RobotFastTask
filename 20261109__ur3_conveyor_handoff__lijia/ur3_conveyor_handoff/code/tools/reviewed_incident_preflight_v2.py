"""Require explicit, expiring review of one exact historical process-correlated Xid."""
import datetime
import hashlib
from pathlib import Path

from supervise_d65_training import FAULT


def validate_reviewed_history(kernel, review, approval, *, protocol_sha256, boot_id, now):
    assert approval.get('approved') is True and approval.get('approved_by') == 'user', 'Explicit recovery approval missing'
    assert approval.get('user_statement'), 'Recovery approval must record the actual user statement'
    assert approval['scope'] == 'one_paired_source_replay' and approval['physical_gpus'] == [2, 3]
    assert approval['protocol_sha256'] == protocol_sha256, 'Approval belongs to another protocol'
    assert approval['boot_id'] == review['boot_id'] == boot_id, 'Recovery review does not survive reboot'
    created = datetime.datetime.fromisoformat(approval['created_utc'])
    expires = datetime.datetime.fromisoformat(approval['expires_utc'])
    assert created.tzinfo and expires.tzinfo and now.tzinfo
    assert created <= now < expires <= created + datetime.timedelta(minutes=45), 'Recovery approval expired or too broad'
    assert review['classification'] == 'PROCESS_CORRELATED_CUDA700_NOT_HARDWARE_CERTIFICATION'
    assert review['requires_user_review'] is True and review['hardware_repaired'] is False
    assert review['expected_paired_jobs'] == 2
    known = review['accepted_historical_kernel_line']
    assert 'NVRM: Xid' in known and f"pid={review['offending_pid']}," in known
    stamp = datetime.datetime.strptime(known.split()[0], '%Y-%m-%dT%H:%M:%S%z')
    assert stamp < created, 'Only an already recorded historical event can be reviewed'
    faults = [line for line in kernel.splitlines() if FAULT.search(line)]
    assert faults == [known], 'Additional or changed kernel fault; stop without retry'
    assert not Path(f"/proc/{review['offending_pid']}").exists(), 'Offending PID is still present or reused'
    for path, digest in review['evidence_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, f'Review evidence changed: {path}'
    assert review['retirement_assertion'] in Path(review['retired_entry']).read_text(), 'Unsafe compatibility experiment is no longer retired'
    return dict(status='PASS_EXACT_HISTORICAL_EVENT_REVIEW', accepted_events=1,
        future_fault_monitor_unchanged=True, hardware_health_certified=False)
