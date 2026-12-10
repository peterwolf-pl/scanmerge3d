"""Publication boundary for metric submap BA; a solver result is only a proposal."""
import hashlib
import json
from math import isfinite

import numpy as np


MAX_SHIFT_M = 0.10             # displacement at the measured submap pivot, not world origin
MAX_ANGLE_DEG = 5.0
MAX_REPROJECTION_PX = 3.0     # engineering guards, not absolute accuracy targets


def metric_pose(value):
    T = np.asarray(value, dtype=np.float64)
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-6, rtol=0)):
        raise ValueError('Expected finite metric SE(3), without scale or reflection')
    return T


def _xyz(v):
    p = np.asarray(v, dtype=np.float64)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError('Expected a finite metric point')
    return p


def diagnostic(v):
    """Strict JSON, retaining the location and kind of invalid proposal values."""
    if isinstance(v, dict):
        return {k: diagnostic(x) for k, x in v.items()}
    if isinstance(v, (tuple, list)):
        return [diagnostic(x) for x in v]
    if isinstance(v, (np.generic, np.ndarray)):
        return diagnostic(v.tolist())
    return str(v) if isinstance(v, float) and not isfinite(v) else v


def _finite_rmse(metrics, key):
    v = metrics[key]
    if type(v) not in (int, float) or not isfinite(v) or v < 0:
        raise ValueError(f'Invalid or missing {key}')
    return v


def _corrections(records):
    by_range = {}
    last_hi = {}
    for r in records:
        segment, lo, hi = r['segment'], r['index_lo'], r['index_hi']
        if (not isinstance(segment, str) or type(lo) is not int or type(hi) is not int
                or lo < 0 or hi < lo or lo <= last_hi.get(segment, -1)):
            raise ValueError('Invalid, overlapping, or unordered correction ranges')
        last_hi[segment] = hi
        by_range[segment, lo, hi] = metric_pose(r['M'])
    return by_range


def _check_rigid(network):
    poses = network['T_reference_session']
    if network.get('ready_for_export') is not True or network.get('units', 'm') != 'm' or network.get('disconnected'):
        raise ValueError('Rigid network not ready for export')
    if network.get('optimizer_converged') is False or any(e.get('consistent') is False for e in network.get('edges', [])):
        raise ValueError('Rejected rigid network optimization')
    for T in poses.values():
        metric_pose(T)
    if not np.allclose(metric_pose(poses[network['reference']]), np.eye(4), atol=1e-7, rtol=0):
        raise ValueError('Invalid reference gauge')


def _digest(network, receipt):
    # Bind the accepted geometry to the exact input frame and test evidence.
    # This is accidental-change detection, not a cryptographic signature.
    data = [network['reference'], {s: network['T_reference_session'][s] for s in receipt['sessions']},
            network['submap_corrections'], network['landmarks'], network['submap_metrics'], receipt['validation']]
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_saved_network(network):
    """Never consume legacy ungated corrections or a changed accepted proposal."""
    try:
        _check_rigid(network)
        if network.get('submap_corrections') or network.get('landmarks') or 'submap_acceptance' in network:
            receipt = network['submap_acceptance']
            if (receipt.get('version') != 1 or receipt['validation'].get('accepted') is not True
                    or receipt.get('sha256') != _digest(network, receipt)):
                raise ValueError('Submap acceptance evidence missing or changed; recompute alignment')
    except (KeyError, AttributeError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError('Incomplete network or missing submap acceptance evidence; recompute alignment') from exc


def _checkpoint_errors(points, poses, before, after):
    # Independent points are *never* passed to the optimizer. Match the same
    # source measurement and frame on both sides; no nearest-neighbour rematch.
    report = []
    for cp in points:
        s, seg, i = cp['session'], cp['segment'], cp['frame_index']
        p = metric_pose(poses[s]) @ np.r_[_xyz(cp['session_xyz_m']), 1.]
        ref = _xyz(cp['reference_xyz_m'])
        errors = []
        for mapping in (before, after):
            matches = [r for r in mapping.get(s, []) if r['segment'] == seg and r['index_lo'] <= i <= r['index_hi']]
            if len(matches) > 1 or (mapping is after and not matches):
                raise ValueError('Checkpoint outside a unique proposed submap')
            q = metric_pose(matches[0]['M']) @ p if matches else p
            errors.append(float(np.linalg.norm(q[:3] - ref)))
        report.append({**cp, 'before_m': errors[0], 'after_m': errors[1]})
    return report


def apply_submap_proposal(network, proposal, *, fixed_sessions=(), checkpoints=()):
    """Publish all or none. Preserve prior accepted geometry/evidence on rejection."""
    fixed = set(fixed_sessions)
    check = {'accepted': False, 'checkpoint_errors': None, 'reason': None}
    try:
        validate_saved_network(network)
        m = proposal['metrics']
        if m.get('converged') is not True:
            raise ValueError(m.get('reason') or 'Optimizer did not converge')
        for key, minimum in [('submaps', 2), ('free_submaps', 1), ('evaluations', 1), ('active_tags', 3), ('tag_observations', 3)]:
            if type(m.get(key)) is not int or m[key] < minimum:
                raise ValueError(f'Missing or insufficient {key}')
        if m.get('unsupported_submaps') != [] or m.get('positive_depth') is not True:
            raise ValueError('Degenerate/disconnected tag support or non-positive depth')
        if m.get('degenerate') is True:
            reasons = '; '.join(m.get('degeneracy_reasons') or []) or 'Degenerate Hessian conditioning'
            raise ValueError(reasons)
        b, a = (_finite_rmse(m, k + '_reproj_rmse_px') for k in ('initial', 'final'))
        if a > min(b + 1e-8, MAX_REPROJECTION_PX):
            raise ValueError('Reprojection worsened or exceeds pixel bound')
        if type(m.get('overlap_pairs')) is not int or m['overlap_pairs'] < 0:
            raise ValueError('Missing overlap count')
        if m['overlap_pairs']:
            b, a = (_finite_rmse(m, k + '_icp_rmse_m') for k in ('initial', 'final'))
            if a > b + 1e-8:
                raise ValueError('Fitted overlap error worsened')
        poses, corrections = network['T_reference_session'], proposal['submap_corrections']
        if set(corrections) != set(poses) or sum(map(len, corrections.values())) != m['submaps']:
            raise ValueError('Incomplete proposed submaps')
        previous = network.get('submap_corrections', {})
        for s, records in corrections.items():
            if not isinstance(records, list) or not records:
                raise ValueError('Empty submap corrections')
            transforms = _corrections(records)
            old = _corrections(previous.get(s, []))
            if s in fixed and old.keys() - transforms.keys():
                raise ValueError('Fixed submap omitted')
            for i, (r, (key, T)) in enumerate(zip(records, transforms.items())):
                if s in fixed:
                    if not np.array_equal(T, old.get(key, np.eye(4))):
                        raise ValueError('Changed a fixed submap')
                    continue
                if not fixed and s == network['reference'] and i == 0 and not np.array_equal(T, np.eye(4)):
                    raise ValueError('Changed the reference anchor')
                pivot = _xyz(r['pivot_reference_m'])
                angle = np.degrees(np.arccos(np.clip((T[:3, :3].trace() - 1.) / 2., -1., 1.)))
                shift = np.linalg.norm(T[:3, :3] @ pivot + T[:3, 3] - pivot)
                if shift > MAX_SHIFT_M or angle > MAX_ANGLE_DEG:
                    raise ValueError('Submap correction exceeds safety bounds')
        landmarks = proposal['landmarks']
        if len(landmarks) != m['active_tags']:
            raise ValueError('Incomplete optimized landmarks')
        for pts in landmarks.values():
            p = np.asarray(pts, float)
            if p.shape != (4, 3) or not np.isfinite(p).all() or np.linalg.matrix_rank(p - p.mean(0)) < 2:
                raise ValueError('Invalid optimized tag corners')
        errors = _checkpoint_errors(checkpoints, poses, previous, corrections)
        check['checkpoint_errors'] = errors or None
        if any(not isfinite(e['before_m']) or not isfinite(e['after_m']) or e['after_m'] > e['before_m'] + 1e-8 for e in errors):
            raise ValueError('Independent checkpoint worsened')
        # Preserve fixed records byte-for-byte, including absence (important for
        # incremental tile reuse); synthetic identity records are not base data.
        published = {**previous, **{s: rows for s, rows in corrections.items() if s not in fixed}}
        check['accepted'] = True
        receipt = {'version': 1, 'sessions': sorted(poses), 'validation': check}
        accepted = {**network, 'submap_corrections': published, 'landmarks': {**network.get('landmarks', {}), **landmarks}, 'submap_metrics': m}
        receipt['sha256'] = _digest(accepted, receipt)
        network.pop('rejected_submap_proposal', None)
        network.update(accepted, submap_acceptance=receipt)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, np.linalg.LinAlgError) as exc:
        check.update(accepted=False, reason=str(exc))
        if isinstance(proposal, dict) and 'metrics' in proposal:
            check['metrics'] = diagnostic(proposal['metrics'])
        network['rejected_submap_proposal'] = diagnostic(proposal)
        network.setdefault('submap_metrics', diagnostic(proposal.get('metrics', {})) if isinstance(proposal, dict) else {})
    network['submap_validation'] = diagnostic(check)
    return check['accepted']
