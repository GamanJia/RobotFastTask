"""Bound a local full-parameter pilot and review one exact historical Xid."""
import datetime
import hashlib
from pathlib import Path

from supervise_d65_training import FAULT


def validate_training_history(kernel, review, approval, *, protocol, protocol_sha256, boot_id, now):
    assert approval.get('approved') is True and approval.get('approved_by') == 'user'
    assert approval.get('user_statement') and approval['scope'] == 'bounded_full_parameter_h20_pilot'
    assert approval['physical_gpus'] == protocol['physical_gpus'] == [2, 3]
    assert protocol['operations'] == ['training', 'evaluation']
    assert protocol['short_horizon']['action_horizon'] == 20
    assert review['expected_optimizer_updates'] == 500
    command = protocol['training_command']

    def value(flag):
        assert command.count(flag) == 1, flag
        return command[command.index(flag) + 1]

    for flag, expected in [('--tuning-mode', 'full'), ('--steps', '2000'), ('--stop-after', '500'),
                           ('--batch-size', '4'), ('--fsdp-devices', '2'), ('--expected-train-episodes', '52'),
                           ('--expected-validation-episodes', '6'), ('--loss-profile', 'native_tcp_first5_v1')]:
        assert value(flag) == expected, flag
    assert '--resume' not in command and '--continue-state' not in command
    assert float(value('--learning-rate')) == 3e-6 and float(value('--feedback-noise-probability')) == 0
    i = command.index('--training-gpus') + 1
    selected = []
    while i < len(command) and not command[i].startswith('--'):
        selected.append(command[i]); i += 1
    assert selected == ['2', '3']
    assert protocol['environment']['NCCL_SOCKET_IFNAME'] == '=lo'
    assert protocol['environment']['NCCL_IB_DISABLE'] == '1'
    assert approval['protocol_sha256'] == protocol_sha256
    assert approval['boot_id'] == review['boot_id'] == boot_id
    created = datetime.datetime.fromisoformat(approval['created_utc'])
    expires = datetime.datetime.fromisoformat(approval['expires_utc'])
    assert created.tzinfo and expires.tzinfo and now.tzinfo
    assert created <= now < expires <= created + datetime.timedelta(minutes=45)
    assert review['classification'] == 'PROCESS_CORRELATED_CUDA700_NOT_HARDWARE_CERTIFICATION'
    assert review['requires_user_review'] is True and review['hardware_repaired'] is False
    known = review['accepted_historical_kernel_line']
    assert 'NVRM: Xid' in known and f"pid={review['offending_pid']}," in known
    assert datetime.datetime.strptime(known.split()[0], '%Y-%m-%dT%H:%M:%S%z') < created
    assert [line for line in kernel.splitlines() if FAULT.search(line)] == [known], 'New or changed kernel fault'
    assert not Path(f"/proc/{review['offending_pid']}").exists()
    for path, digest in review['evidence_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
    assert review['retirement_assertion'] in Path(review['retired_entry']).read_text()
    return dict(status='PASS_BOUNDED_TRAINING_HISTORICAL_REVIEW', accepted_events=1,
        maximum_optimizer_updates=500, new_fault_monitor_unchanged=True, hardware_health_certified=False)
