"""Paired cluster bootstrap (DEC-008/027/028/101; FR-038).

1,000 resamples (seed 42) of whole units: one CCTV recording (source_id, all its clips
together) or one MOT20 sequence. One index matrix per set, drawn from the sorted unit list, so
every configuration scored on that set uses the same resamples and differences are paired.
Intervals are 95% percentile intervals (Huang 2018 describes these and normal-approximation
intervals; we use the percentile form). A resample with TP = FP = FN = 0 scores F1 = 1 and its
share is reported. UCSD and Grand Central get point estimates only.
"""
import numpy as np

from . import events as ev

RESAMPLES = 1000
SEED = 42
NO_INTERVALS = ('ucsd', 'grandcentral')


def index_matrix(units, resamples=RESAMPLES, seed=SEED):
    """(resamples x n) unit indices, from the sorted unit list."""
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.integers(0, len(units), size=(resamples, len(units)))


def _cluster_sums(result, unit_of, units, direction='both'):
    """Per-unit sums: tp, fp, fn, |err|, err^2, true, count units."""
    pos = {u: k for k, u in enumerate(units)}
    sums = np.zeros((len(units), 7))
    for u in result['units']:
        if direction != 'both' and u['direction'] != direction:
            continue
        k = pos[unit_of[u['input_id']]]
        err = u['true'] - u['pred']
        sums[k] += (u['tp'], u['fp'], u['fn'], abs(err), err * err, u['true'], 1)
    return sums


def _metrics(totals):
    tp, fp, fn, abs_err, sq_err, true, n = (totals[..., i] for i in range(7))
    with np.errstate(divide='ignore', invalid='ignore'):
        denom = 2 * tp + fp + fn
        f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 1.0)   # all-zero -> 1
        precision = np.where(tp + fp > 0, tp / np.where(tp + fp > 0, tp + fp, 1), np.nan)
        recall = np.where(tp + fn > 0, tp / np.where(tp + fn > 0, tp + fn, 1), np.nan)
        wape = np.where(true > 0, 100 * abs_err / np.where(true > 0, true, 1), np.nan)
        mae = np.where(n > 0, abs_err / np.where(n > 0, n, 1), np.nan)
        rmse = np.sqrt(np.where(n > 0, sq_err / np.where(n > 0, n, 1), np.nan))
    return {'f1': f1, 'precision': precision, 'recall': recall, 'wape': wape, 'mae': mae, 'rmse': rmse,
            'all_zero': denom == 0}


def resampled(result, unit_of, set_name, direction='both', resamples=RESAMPLES, seed=SEED):
    if set_name in NO_INTERVALS:
        raise ValueError(f'{set_name}: one scene and video, point estimates only (protocol)')
    units = sorted(set(unit_of[u['input_id']] for u in result['units']))
    idx = index_matrix(units, resamples, seed)
    counts = np.zeros((resamples, len(units)))
    for r in range(resamples):
        counts[r] = np.bincount(idx[r], minlength=len(units))
    sums = _cluster_sums(result, unit_of, units, direction)
    point = _metrics(sums.sum(axis=0))
    return units, point, _metrics(counts @ sums)


def interval(values):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return ev.NA, ev.NA, 0
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi), int(len(v))


def intervals(result, unit_of, set_name, config_name='', direction='both',
              metrics=('f1', 'precision', 'recall', 'wape', 'mae', 'rmse')):
    units, point, boot = resampled(result, unit_of, set_name, direction)
    rows = []
    for m in metrics:
        lo, hi, n = interval(boot[m])
        p = float(point[m]) if not np.isnan(point[m]) else ev.NA
        if m == 'f1' and bool(point['all_zero']):
            p = ev.NA                      # the point estimate keeps "n/a"; only resamples score 1
        rows.append({'metric': m, 'config': config_name, 'config_b': '', 'direction': direction, 'point': p,
                     'lo': lo, 'hi': hi, 'resamples': n, 'units': len(units),
                     'all_zero_share': float(np.mean(boot['all_zero']))})
    return rows


def paired_difference(result_a, result_b, unit_of, set_name, name_a='', name_b='', direction='both',
                      metrics=('f1', 'wape')):
    """Interval of metric(a) - metric(b) over the same resamples."""
    units_a, pa, ba = resampled(result_a, unit_of, set_name, direction)
    units_b, pb, bb = resampled(result_b, unit_of, set_name, direction)
    if units_a != units_b:
        raise ValueError('the two configurations were scored on different units')
    rows = []
    for m in metrics:
        diff = ba[m] - bb[m]
        lo, hi, n = interval(diff)
        rows.append({'metric': f'{m}_difference', 'config': name_a, 'config_b': name_b, 'direction': direction,
                     'point': float(pa[m] - pb[m]), 'lo': lo, 'hi': hi, 'resamples': n, 'units': len(units_a),
                     'all_zero_share': float(np.mean(ba['all_zero'] | bb['all_zero']))})
    return rows
