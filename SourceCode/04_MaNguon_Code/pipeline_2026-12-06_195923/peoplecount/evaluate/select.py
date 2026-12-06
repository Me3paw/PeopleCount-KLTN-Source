"""Selection rules (DEC-048/114/115; FR-039). A10 runs them; this package writes and checks them.

Two stages (DEC-115):
- select_tracker: each detector-tracker pair's tracker settings by HOTA on MOT17's second
  half; ties at three decimals go to higher IDF1 (DEC-115), then to the
  conservative order below.
- select: each counter's settings (dead band, confirmation, area share; DEC-117) by
  pooled Event-F1 (TP/FP/FN summed over clips) on Camera 1 validation; ties at three
  decimals go to lower pooled WAPE, then to the conservative order.
Conservative order: higher confidence or threshold, smaller distance gate, shorter max_age,
larger dead band, longer confirmation, larger area share and stronger EMA.
"""
import math

# (setting, +1 = higher is more conservative, -1 = lower is)
CONSERVATIVE = (('conf', +1), ('high_thresh', +1), ('gate', -1), ('max_age', -1),
                ('dead_band', +1), ('confirm', +1), ('min_area', +1), ('ema_alpha', +1))


def average_f1(f1_values):
    """Mean of pooled F1 values (C0-C5 for shared settings); "n/a" counts as 0."""
    vals = [0.0 if v == 'n/a' else float(v) for v in f1_values]
    return sum(vals) / len(vals)


def _wape_key(w):
    return math.inf if w in (None, 'n/a') else float(w)


def _conservative(pool, steps):
    for key, direction in CONSERVATIVE:
        if len(pool) == 1:
            break
        if not all(key in c['settings'] for c in pool):
            continue
        target = (max if direction > 0 else min)(c['settings'][key] for c in pool)
        pool = [c for c in pool if c['settings'][key] == target]
        steps.append({'rule': f"{'higher' if direction > 0 else 'lower'} {key}", 'value': target, 'left': len(pool)})
    if len(pool) > 1:
        raise ValueError('candidates are identical in every rule; the tie cannot be broken')
    return pool


def select_tracker(candidates):
    """candidates: [{'settings': {...}, 'hota': float, 'idf1': float}] for one detector-tracker pair.

    Returns (chosen candidate, steps).
    """
    if not candidates:
        raise ValueError('no candidates')
    steps = []
    best = max(round(c['hota'], 3) for c in candidates)
    pool = [c for c in candidates if round(c['hota'], 3) == best]
    steps.append({'rule': 'MOT17 second-half HOTA at three decimals', 'value': best, 'left': len(pool)})
    if len(pool) > 1:
        top = max(round(c['idf1'], 3) for c in pool)
        pool = [c for c in pool if round(c['idf1'], 3) == top]
        steps.append({'rule': 'higher IDF1 at three decimals', 'value': top, 'left': len(pool)})
    return _conservative(pool, steps)[0], steps


def select(candidates):
    """candidates: [{'settings': {...}, 'f1': float, 'wape': float or 'n/a'}].

    Returns (chosen candidate, steps), where steps record how the tie was broken.
    """
    if not candidates:
        raise ValueError('no candidates')
    steps = []
    best = max(round(c['f1'], 3) for c in candidates)
    pool = [c for c in candidates if round(c['f1'], 3) == best]
    steps.append({'rule': 'pooled Event-F1 at three decimals', 'value': best, 'left': len(pool)})
    if len(pool) > 1:
        low = min(_wape_key(c['wape']) for c in pool)
        pool = [c for c in pool if _wape_key(c['wape']) == low]
        steps.append({'rule': 'lower pooled WAPE', 'value': low, 'left': len(pool)})
    return _conservative(pool, steps)[0], steps
