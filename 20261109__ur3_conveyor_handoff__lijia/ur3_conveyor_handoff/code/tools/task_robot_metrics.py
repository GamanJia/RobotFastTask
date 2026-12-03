"""CPU kinematic position errors for predicted physical UR3 action chunks."""
from pathlib import Path
import sys
import numpy as np


def tcp_metrics(predicted, expected):
    if predicted.shape != expected.shape or predicted.shape[1:] != (50, 14):
        raise ValueError('Expected matching (observations,50,14) physical action chunks')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'UR3_Conveyor_Scene/runtime'))
    from ag_trajectory_retarget import AGKinematics
    kin = AGKinematics()
    result = {}
    for side, start in [('left', 0), ('right', 7)]:
        errors = []
        closed_errors = []
        for a, b in zip(predicted[:, :5].reshape(-1, 14), expected[:, :5].reshape(-1, 14), strict=True):
            proposed = kin.forward(a[start:start+6], float(np.clip(a[start+6], 0, .145)))
            target = kin.forward(b[start:start+6], float(np.clip(b[start+6], 0, .145)))
            error = float(np.linalg.norm(proposed[:3, 3] - target[:3, 3]) * 1000)
            errors.append(error)
            if b[start+6] <= .008:
                closed_errors.append(error)
        result[side] = dict(first5_tcp_mean_error_mm=float(np.mean(errors)),
                            first5_tcp_p95_error_mm=float(np.percentile(errors, 95)),
                            closed_label_tcp_mean_error_mm=float(np.mean(closed_errors)) if closed_errors else None,
                            closed_label_actions=len(closed_errors))
    return dict(per_hand=result, calibration=kin.calibration,
                scope='Kinematic commanded pad-midpoint positions, not measured execution tracking. '
                      'Only FK width inputs clipped to physical0..145mm; raw action metrics remain unmodified.')
