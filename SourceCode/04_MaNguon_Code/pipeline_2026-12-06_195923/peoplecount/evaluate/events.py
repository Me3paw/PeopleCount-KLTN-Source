"""Event matching and event/count metrics (protocol "Events" and "Metrics"; FR-028-FR-032).

Matching is per input, line and direction, on the estimated crossing time (DEC-017).
- pm1s (CCTV, DEC-018): pairs within 1 s; the most pairs first, then the least total time.
- ma_chan_2s (UCSD, Grand Central; Ma and Chan 2016 §IV-A, DEC-062/070): Hungarian matching
  on time over all pairs, then a pair is a hit when its gap is less than 2 s.
Ambiguous labels are "don't care" (DEC-050). Count units are input x line x direction:
clip x direction on CCTV and line x direction over the line's test frames on UCSD and Grand
Central (DEC-111). Test sets are never pooled together here: callers score one set at a time.
"""
from collections import defaultdict
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

RULES = ('pm1s', 'ma_chan_2s')
# DEC-116: Camera 1's labels mark a person visibly through the line, about 0.45 s after the
# box centre crosses it (EVD-031, development clips only). Predicted crossing times of
# Camera 1 are shifted by this before matching; stored times never change. Other sets: 0.
SHIFT_S = {'camera1': 0.45}
DIRECTIONS = ('IN', 'OUT')
NA = 'n/a'


def match_pm1s(true_t, pred_t, tol=1.0):
    """Most pairs within tol, then least total |dt| (DEC-018). Returns [(i, j, dt)]."""
    n, m = len(true_t), len(pred_t)
    if n == 0 or m == 0:
        return []
    dt = np.abs(np.subtract.outer(np.asarray(true_t, float), np.asarray(pred_t, float)))
    allowed = dt <= tol + 1e-9
    big = tol * min(n, m) + 1.0          # more than any total of allowed costs
    cost = np.where(allowed, dt, big)
    r, c = linear_sum_assignment(cost)
    return [(int(i), int(j), float(dt[i, j])) for i, j in zip(r, c) if allowed[i, j]]


def match_ma_chan(true_t, pred_t, d=2.0):
    """Hungarian on |dt| over all pairs; hits are pairs with |dt| < d (strict, as the paper)."""
    n, m = len(true_t), len(pred_t)
    if n == 0 or m == 0:
        return []
    dt = np.abs(np.subtract.outer(np.asarray(true_t, float), np.asarray(pred_t, float)))
    r, c = linear_sum_assignment(dt)
    return [(int(i), int(j), float(dt[i, j])) for i, j in zip(r, c) if dt[i, j] < d]


MATCHERS = {'pm1s': match_pm1s, 'ma_chan_2s': match_ma_chan}


def in_windows(t, windows):
    return windows is None or any(s <= t < e for s, e in windows)


def _ratio(a, b):
    return a / b if b else NA


def event_scores(tp, fp, fn):
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': _ratio(tp, tp + fp), 'recall': _ratio(tp, tp + fn),
            'f1': _ratio(2 * tp, 2 * tp + fp + fn)}


def count_scores(units):
    """units: [(true, pred)] per input x line x direction."""
    if not units:
        return {'true_count': 0, 'pred_count': 0, 'mae': NA, 'rmse': NA, 'wape': NA, 'total_abs_error': 0}
    y = np.array([u[0] for u in units], float)
    p = np.array([u[1] for u in units], float)
    err = np.abs(y - p)
    return {'true_count': int(y.sum()), 'pred_count': int(p.sum()), 'mae': float(err.mean()),
            'rmse': float(math.sqrt(float(np.mean((y - p) ** 2)))),
            'wape': float(100 * err.sum() / y.sum()) if y.sum() > 0 else NA,
            'total_abs_error': int(err.sum())}


def shift_for(set_name):
    return SHIFT_S.get(set_name, 0.0)


def score(preds, labels, inputs, lines_by_input, rule, ambiguous_as_normal=False, shift=True, shift_value=None):
    """Score one set of predicted events against its labels.

    preds: predicted events (input_id, line_id, direction, crossing_time_s).
    labels: label events (input_id, line_id, direction, time_s, ambiguous).
    inputs: the inputs scored (quiet inputs included); lines_by_input: windows per line.
    shift: add the set's DEC-116 shift to predicted crossing times before matching (on a copy).
    shift_value: with shift, use this shift for every input instead of the set's (DEC-118's
    Camera 2 sensitivity row, +0.45 s); None keeps the per-set rule.
    Returns a dict with 'units' (per input x line x direction) and 'matches'.
    """
    set_of = {i.input_id: i.set for i in inputs}
    shifts = {i.input_id: ((shift_for(i.set) if shift_value is None else float(shift_value)) if shift else 0.0)
              for i in inputs}
    if shift:
        preds = [dict(e, crossing_time_s=e['crossing_time_s'] + shifts[e['input_id']])
                 if shifts.get(e['input_id']) else e for e in preds]
    matcher = MATCHERS[rule]
    windows = {(i, l.line_id): l.scored_windows for i, ls in lines_by_input.items() for l in ls}
    groups = defaultdict(lambda: {'true': [], 'amb': [], 'pred': []})
    for inp in inputs:
        for l in lines_by_input[inp.input_id]:
            for d in DIRECTIONS:
                groups[(inp.input_id, l.line_id, d)]
    known = set(groups)
    for e in labels:
        key = (e['input_id'], e['line_id'], e['direction'])
        if key not in known:
            continue                       # a label for an input or line not being scored
        if not in_windows(e['time_s'], windows.get(key[:2])):
            continue
        amb = bool(e.get('ambiguous')) and not ambiguous_as_normal
        groups[key]['amb' if amb else 'true'].append(e)
    for e in preds:
        key = (e['input_id'], e['line_id'], e['direction'])
        if key not in known:
            continue
        if not in_windows(e['crossing_time_s'], windows.get(key[:2])):
            continue
        groups[key]['pred'].append(e)
    units, matches = [], []
    for key in sorted(groups):
        g = groups[key]
        pt = [e['crossing_time_s'] for e in g['pred']]
        pairs = matcher([e['time_s'] for e in g['true']], pt)
        used = {j for _, j, _ in pairs}
        left = [j for j in range(len(pt)) if j not in used]
        # DEC-050: leftover predictions matching an ambiguous label are dropped with it;
        # unmatched ambiguous labels are dropped too.
        amb_pairs = matcher([e['time_s'] for e in g['amb']], [pt[j] for j in left]) if g['amb'] else []
        dropped_pred = {left[j] for _, j, _ in amb_pairs}
        tp = len(pairs)
        fp = len(pt) - tp - len(dropped_pred)
        fn = len(g['true']) - tp
        units.append({'input_id': key[0], 'line_id': key[1], 'direction': key[2], 'tp': tp, 'fp': fp, 'fn': fn,
                      'true': len(g['true']), 'pred': len(pt) - len(dropped_pred),
                      'ambiguous_dropped_true': len(g['amb']), 'ambiguous_dropped_pred': len(dropped_pred)})
        for i, j, dt in pairs:
            matches.append({'input_id': key[0], 'line_id': key[1], 'direction': key[2],
                            'label_event_id': g['true'][i]['event_id'], 'pred_event_id': g['pred'][j]['event_id'],
                            'dt_s': dt})
    used_shift = {set_of[k]: v for k, v in shifts.items()}
    return {'rule': rule, 'ambiguous_as_normal': ambiguous_as_normal, 'shift': bool(shift),
            'shift_s': dict(sorted(used_shift.items())), 'units': units, 'matches': matches}


def summarise(units, scope, **labels):
    tp = sum(u['tp'] for u in units)
    fp = sum(u['fp'] for u in units)
    fn = sum(u['fn'] for u in units)
    row = dict(labels, scope=scope)
    row.update(event_scores(tp, fp, fn))
    row.update(count_scores([(u['true'], u['pred']) for u in units]))
    row['ambiguous_dropped_true'] = sum(u['ambiguous_dropped_true'] for u in units)
    row['ambiguous_dropped_pred'] = sum(u['ambiguous_dropped_pred'] for u in units)
    row['units'] = len(units)
    return row


def table(result, config_name='', set_name=''):
    """Rows: per input, per line (both pooled over inputs) and pooled; IN, OUT and both."""
    units = result['units']
    base = {'config': config_name, 'set': set_name, 'rule': result['rule'],
            'ambiguous_as_normal': result['ambiguous_as_normal'],
            'shift_s': ';'.join(f'{k}={v:g}' for k, v in result.get('shift_s', {}).items())}
    rows = []
    by_input = defaultdict(list)
    by_line = defaultdict(list)
    for u in units:
        by_input[u['input_id']].append(u)
        by_line[u['line_id']].append(u)
    for direction in DIRECTIONS + ('both',):
        pick = (lambda us: us) if direction == 'both' else (lambda us, d=direction: [u for u in us if u['direction'] == d])
        rows.append(summarise(pick(units), 'pooled', direction=direction, input_id='', line_id='', **base))
        for line_id, us in sorted(by_line.items()):
            if len(by_line) > 1:
                rows.append(summarise(pick(us), 'line', direction=direction, input_id='', line_id=line_id, **base))
        for input_id, us in sorted(by_input.items()):
            rows.append(summarise(pick(us), 'input', direction=direction, input_id=input_id, line_id='', **base))
    return rows


def mean_line_direction_f1(result):
    """Grand Central's averaging: Event-F1 averaged over lines and directions (DEC-079).

    A line-direction with no events at all has no F1 and is left out of the mean.
    """
    vals = []
    by = defaultdict(list)
    for u in result['units']:
        by[(u['line_id'], u['direction'])].append(u)
    for us in by.values():
        f1 = event_scores(sum(u['tp'] for u in us), sum(u['fp'] for u in us), sum(u['fn'] for u in us))['f1']
        if f1 != NA:
            vals.append(f1)
    return float(np.mean(vals)) if vals else NA
