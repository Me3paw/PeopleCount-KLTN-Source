"""RQ1 pass counter (DEC-069/079; research.md "RQ1"; FR-040).

For each test set, T0 and T1 are judged separately against matched T2 (same detector and
counter) over the 48 detector x counter pairs (D0-D7 x C0-C5, DEC-117):
- Camera 2: Event-F1 (±1 s) at most 0.05 below T2 and WAPE at most 5 points above T2.
- UCSD: Event-F1 at 2 s at least 0.77 walking right (IN) and 0.79 walking left (OUT),
  pooled WAPE at most 15%, and Event-F1 at most 0.05 below T2.
- Grand Central: Event-F1 at 2 s averaged over lines and directions at least 0.72, pooled
  WAPE at most 15%, and that average at most 0.05 below T2's.
A tracker passes a test set at PAIRS_TO_PASS or more of 48 pairs and RQ1 at 2 or more of 3 test
sets. PAIRS_TO_PASS = 24 keeps the earlier half (8 of 16, 12 of 24), confirmed by the owner (DEC-117).
Values are compared unrounded; EPS only absorbs floating-point noise at a bar. "n/a" fails.
"""
DETECTORS = ('D0', 'D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7')
COUNTERS = ('C0', 'C1', 'C2', 'C3', 'C4', 'C5')
PAIRS = len(DETECTORS) * len(COUNTERS)
PAIRS_TO_PASS = PAIRS // 2   # 24 of 48, DEC-117
SETS = ('camera2', 'ucsd', 'grandcentral')
EPS = 1e-9


def _num(v):
    return None if v in (None, 'n/a') else float(v)


def _ge(a, b):
    return a is not None and b is not None and a >= b - EPS


def _le(a, b):
    return a is not None and b is not None and a <= b + EPS


def pair_checks(set_name, own, t2):
    """own/t2: dicts with f1, wape and, per set, f1_in/f1_out (UCSD) or f1_avg (Grand Central)."""
    f = {k: _num(own.get(k)) for k in ('f1', 'wape', 'f1_in', 'f1_out', 'f1_avg')}
    g = {k: _num(t2.get(k)) for k in ('f1', 'wape', 'f1_avg')}
    if set_name == 'camera2':
        checks = {'f1_vs_t2': _ge(f['f1'], None if g['f1'] is None else g['f1'] - 0.05),
                  'wape_vs_t2': _le(f['wape'], None if g['wape'] is None else g['wape'] + 5)}
    elif set_name == 'ucsd':
        checks = {'f1_right_0.77': _ge(f['f1_in'], 0.77), 'f1_left_0.79': _ge(f['f1_out'], 0.79),
                  'wape_15': _le(f['wape'], 15.0),
                  'f1_vs_t2': _ge(f['f1'], None if g['f1'] is None else g['f1'] - 0.05)}
    elif set_name == 'grandcentral':
        checks = {'f1_avg_0.72': _ge(f['f1_avg'], 0.72), 'wape_15': _le(f['wape'], 15.0),
                  'f1_avg_vs_t2': _ge(f['f1_avg'], None if g['f1_avg'] is None else g['f1_avg'] - 0.05)}
    else:
        raise ValueError(f'RQ1 has no rule for {set_name}')
    return checks


def verdict(rows):
    """rows: [{'set', 'detector', 'tracker', 'counter', 'f1', 'wape', ...}] for T0, T1, T2.

    Returns (pair rows, per tracker-set counts, per tracker verdict).
    """
    table = {(r['set'], r['tracker'], r['detector'], r['counter']): r for r in rows}
    pairs, counts, final = [], [], []
    for tracker in ('T0', 'T1'):
        sets_passed = 0
        for s in SETS:
            passed = 0
            for d in DETECTORS:
                for c in COUNTERS:
                    own, t2 = table.get((s, tracker, d, c)), table.get((s, 'T2', d, c))
                    if own is None or t2 is None:
                        raise ValueError(f'RQ1 needs {s} {tracker} and T2 for {d}/{c}')
                    checks = pair_checks(s, own, t2)
                    ok = all(checks.values())
                    passed += ok
                    pairs.append({'set': s, 'tracker': tracker, 'detector': d, 'counter': c, 'pass': ok,
                                  **{f'check_{k}': v for k, v in checks.items()},
                                  **{f'own_{k}': own.get(k) for k in ('f1', 'wape', 'f1_in', 'f1_out', 'f1_avg') if k in own},
                                  **{f't2_{k}': t2.get(k) for k in ('f1', 'wape', 'f1_avg') if k in t2}})
            set_pass = passed >= PAIRS_TO_PASS
            sets_passed += set_pass
            counts.append({'set': s, 'tracker': tracker, 'pairs_passed': passed, 'pairs': PAIRS, 'set_pass': set_pass})
        final.append({'tracker': tracker, 'sets_passed': sets_passed, 'sets': 3, 'rq1_pass': sets_passed >= 2})
    return pairs, counts, final
