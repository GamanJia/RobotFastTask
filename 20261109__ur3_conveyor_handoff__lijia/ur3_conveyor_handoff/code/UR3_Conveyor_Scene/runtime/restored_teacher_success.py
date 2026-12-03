"""NumPy port of the source LeHome top-long-sleeve geometric success checks.

Logic sources (local pinned lehome-challenge checkout):
  source/lehome/lehome/utils/success_checker_chanllege.py:check_top_sleeve
  source/lehome/lehome/tasks/bedroom/garment_bi_v2.py:
      _update_check_status_cache and _get_success

World positions are already in metres and already include the garment scale.
The source converts them to centimetres, while independently multiplying the
JSON success-distance thresholds by init_scale[0]. This port preserves that
convention, all five inclusive comparisons, and the value/threshold ratios.

This is a geometric criterion, not a claim to reproduce the original simulator
physics or prove a stable/visually satisfactory fold. It evaluates every call;
the caller controls evaluation cadence instead of the source cache/decorator.
No simulator, Torch, or USD imports are required.
"""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / 'assets/long_sleeve/TCLC_002_obj_exp.json'
DEFAULT_MAP = ROOT / 'assets/long_sleeve/source_to_converted_vertex_indices.npy'
SOURCE_VERTEX_COUNT = 14746
CONVERTED_VERTEX_COUNT = 14544
PAIRS = ((0, 4), (2, 3), (1, 5), (0, 1), (4, 5))
COMPARISONS = ('<=', '<=', '<=', '>=', '>=')
LOGIC_SOURCE = {
    'challenge_revision': '5ea947ed83abf414180f4c503dbb31b9d6aa39f8',
    'checker': 'source/lehome/lehome/utils/success_checker_chanllege.py:check_top_sleeve',
    'cache': 'source/lehome/lehome/tasks/bedroom/garment_bi_v2.py:_update_check_status_cache',
    'success': 'source/lehome/lehome/tasks/bedroom/garment_bi_v2.py:_get_success',
}


@lru_cache(maxsize=1)
def _default_config_values():
    return json.loads(DEFAULT_CONFIG.read_text())


def _config_values(garment_config=None):
    config = _default_config_values() if garment_config is None else garment_config
    indices = np.asarray(config['check_point'])
    raw_thresholds = np.asarray(config['success_distance'], dtype=np.float64)
    scale = np.asarray(config['scale'], dtype=np.float64)
    if (indices.shape != (6,) or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= SOURCE_VERTEX_COUNT)):
        raise ValueError('check_point must contain six original render-vertex indices')
    if (raw_thresholds.shape != (5,) or not np.isfinite(raw_thresholds).all()
            or np.any(raw_thresholds <= 0)):
        raise ValueError('success_distance must contain five finite positive thresholds')
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('scale must contain three finite positive values')
    return indices.astype(np.int64), raw_thresholds * float(scale[0]), scale


def _positions(value, count=None):
    points = np.asarray(value, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or (count is not None and len(points) != count)
            or not np.isfinite(points).all()):
        expected = 'N' if count is None else str(count)
        raise ValueError(f'Expected finite ({expected}, 3) positions in metres')
    return points


def _index_mapping(value, point_count):
    mapping = np.asarray(value)
    if (mapping.shape != (SOURCE_VERTEX_COUNT,)
            or not np.issubdtype(mapping.dtype, np.integer)
            or np.any(mapping < 0) or np.any(mapping >= point_count)):
        raise ValueError('Mapping must map every original render index to a valid input-point index')
    return mapping.astype(np.int64, copy=False)


def load_source_to_converted_mapping(path=DEFAULT_MAP):
    """Load the conversion map; it is NOT automatically a PhysX ordering map.

    A caller using a live solver must first verify that its points follow the
    converted USD vertex ordering. Matching vertex counts alone is not proof.
    """
    return _index_mapping(np.load(path, allow_pickle=False), CONVERTED_VERTEX_COUNT)


def validate_point_mapping(source_points_world_m, points_world_m,
                           source_to_point_indices, *, tolerance_m=5e-5):
    """Verify a proposed map using corresponding positions in the same frame.

    Use initial positions before a physics step changes one of the two sets.
    Raises on any unmatched vertex, so checkpoint membership is not inferred
    merely from the number of particles. Does not establish future correctness
    if the caller subsequently changes solver/mesh topology.
    """
    source = _positions(source_points_world_m, SOURCE_VERTEX_COUNT)
    points = _positions(points_world_m)
    mapping = _index_mapping(source_to_point_indices, len(points))
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError('tolerance_m must be finite and nonnegative')
    errors = np.linalg.norm(source - points[mapping], axis=1)
    maximum = float(errors.max())
    if maximum > tolerance_m:
        raise ValueError(f'Source-to-input mapping error {maximum:.9g} m exceeds {tolerance_m:.9g} m')
    return {'verified': True, 'source_vertices': len(source), 'input_points': len(points),
            'max_position_error_m': maximum,
            'rms_position_error_m': float(np.sqrt(np.mean(errors ** 2))),
            'tolerance_m': float(tolerance_m)}


def evaluate_top_long_checkpoints(checkpoints_world_m, *, garment_config=None):
    """Evaluate six already-selected checkpoints in the original JSON order."""
    points = _positions(checkpoints_world_m, 6)
    indices, thresholds_cm, scale = _config_values(garment_config)
    points_cm = points * 100.0
    distances_cm = np.asarray([np.linalg.norm(points_cm[a] - points_cm[b]) for a, b in PAIRS])
    passed = np.r_[distances_cm[:3] <= thresholds_cm[:3],
                   distances_cm[3:] >= thresholds_cm[3:]]
    status = passed.astype(np.float32)
    ratios = (distances_cm / thresholds_cm).astype(np.float32)
    details = {}
    for i, (pair, comparison) in enumerate(zip(PAIRS, COMPARISONS)):
        details[f'condition_{i + 1}'] = {
            'checkpoint_pair': list(pair), 'comparison': comparison,
            'description': f'dist(p[{pair[0]}], p[{pair[1]}]) {comparison} threshold',
            'value': float(distances_cm[i]), 'threshold': float(thresholds_cm[i]),
            'units': 'cm', 'distance_m': float(distances_cm[i] / 100.0),
            'threshold_m': float(thresholds_cm[i] / 100.0),
            'distance_ratio': float(ratios[i]), 'passed': bool(passed[i]),
        }
    success = bool(status.min() > 0.5)
    return {
        'official_style_success': success,
        'garment_type': 'top-long-sleeve',
        'check_status': status.tolist(), 'check_distances': ratios.tolist(),
        'distances_m': (distances_cm / 100.0).tolist(),
        'thresholds_m': (thresholds_cm / 100.0).tolist(),
        'thresholds': thresholds_cm.tolist(), 'threshold_units': 'cm',
        'checkpoint_indices_source': indices.tolist(),
        'checkpoint_positions_world_m': points.tolist(),
        'scale_used_for_thresholds': float(scale[0]),
        'details': details, 'logic_source': dict(LOGIC_SOURCE),
        'evaluation_scope': 'Source geometric criterion only; no physics-equivalence or stable-fold claim',
        'evaluation_cadence': 'Every call, no cache and no 50-call decorator',
    }


def evaluate_top_long(points_world_m, *, source_to_point_indices=None,
                      garment_config=None):
    """Evaluate original render points, or explicitly mapped solver points.

    With no map, exactly 14,746 points in original render-index order are
    required. For the converted 6.1 surface use the verified conversion map;
    never pass unmapped solver points using source checkpoint indices.
    """
    points = _positions(points_world_m)
    indices, _, _ = _config_values(garment_config)
    if source_to_point_indices is None:
        if len(points) != SOURCE_VERTEX_COUNT:
            raise ValueError('Non-source point arrays require an explicit, verified source-to-point mapping')
        selected = indices
        mapping_kind = 'Original render-vertex ordering declared by caller'
    else:
        mapping = _index_mapping(source_to_point_indices, len(points))
        selected = mapping[indices]
        mapping_kind = 'Explicit source-render-to-input mapping supplied by caller'
    result = evaluate_top_long_checkpoints(points[selected], garment_config=garment_config)
    result.update(input_point_count=len(points), checkpoint_indices_input=selected.tolist(),
                  input_indexing=mapping_kind)
    return result
