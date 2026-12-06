"""A13 analysis of the frozen results (specs/008-freeze-final-run, US5; FR-014-FR-016).

Reads only a final-run (or rehearsal) folder, its manifest copy and the frozen labels; never
changes or re-chooses anything. Rules were fixed before the final run (research R7):
- intervals: 1,000 paired resamples of whole recordings (seed 42, 95% percentile), on the
  headline rule of the set (Camera 2: +-1 s unshifted; rehearsal: Camera 1 +-1 s with its
  shift); UCSD and Grand Central get point estimates only;
- comparisons: every configuration; T0/T1/T3/T4 against T2 for each detector x counter; the RQ4
  detector contrasts and the counter-family contrasts at RT's and Acc's other parts; RT - Acc;
- strata: the H6 detection strata already scored by the final run;
- failure tags for every false or missed event of RT and Acc (rules below);
- tables (CSV) and figures (PNG).
"""
import csv
import json
from pathlib import Path

import numpy as np

from . import config, final_run, io
from .evaluate import bootstrap, events as ev

TAG_HEIGHT = 0.10        # 10% of the image height (the EVD-027 distance)
TAG_SECONDS = 1.0
DETECTOR_CONTRASTS = [('D1', 'D0'), ('D3', 'D1'), ('D4', 'D2'), ('D2', 'D1'), ('D4', 'D3'),
                      ('D5', 'D1'), ('D5', 'D3'), ('D6', 'D2'), ('D6', 'D4'), ('D7', 'D3'), ('D7', 'D4')]
COUNTER_CONTRASTS = [('C1', 'C0'), ('C2', 'C0'), ('C4', 'C3'), ('C5', 'C3'), ('C3', 'C0')]
HEADLINE = {'camera1': ('pm1s', True, None), 'camera2': ('pm1s', False, None)}


def _read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def _write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load(run_dir):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / 'manifest_used.json').read_text())
    status = json.loads((run_dir / 'STATUS.json').read_text())
    if status.get('state') != 'done':
        raise io.PipelineError(f'{run_dir} is not a finished run')
    sets = [s for s in ('camera1', 'camera2', 'ucsd', 'grandcentral') if (run_dir / 'scores' / f'summary_{s}.csv').is_file()]
    return manifest, sets


def results(run_dir, set_name, manifest):
    """ev.score results on the headline rule for every configuration of an interval set."""
    inputs, lines, labels, _ = final_run.set_data(set_name, manifest)
    rule, shift, value = HEADLINE[set_name]
    out = {}
    for d in config.DETECTORS:
        for t in config.TRACKERS:
            for c in config.MAIN_COUNTERS:
                name = f'{d}_{t}_{c}'
                evs = io.read_events(Path(run_dir) / 'events' / set_name / name / 'events.csv')
                out[name] = ev.score(evs, labels, inputs, lines, rule, shift=shift, shift_value=value)
    return inputs, labels, lines, out


def comparisons(rt, acc):
    pairs = []
    for d in config.DETECTORS:
        for c in config.MAIN_COUNTERS:
            for t in ('T0', 'T1', 'T3', 'T4'):
                pairs.append(('tracker', f'{d}_{t}_{c}', f'{d}_T2_{c}'))
    for preset in (rt, acc):
        d, t, c = preset.split('_')
        for a, b in DETECTOR_CONTRASTS:
            pairs.append(('detector', f'{a}_{t}_{c}', f'{b}_{t}_{c}'))
        for a, b in COUNTER_CONTRASTS:
            pairs.append(('counter', f'{d}_{t}_{a}', f'{d}_{t}_{b}'))
    pairs.append(('preset', rt, acc))
    seen, out = set(), []
    for p in pairs:
        if p[1:] not in seen:
            seen.add(p[1:])
            out.append(p)
    return out


def intervals(run_dir, set_name, manifest, out):
    inputs, _, _, res = results(run_dir, set_name, manifest)
    unit_of = {i.input_id: i.unit_id for i in inputs}
    rows = []
    for name, r in res.items():
        rows += bootstrap.intervals(r, unit_of, set_name, name, metrics=('f1', 'precision', 'recall', 'wape'))
    sel = manifest['selections']
    diff_rows = []
    for kind, a, b in comparisons(sel['RT'], sel['Acc']):
        for row in bootstrap.paired_difference(res[a], res[b], unit_of, set_name, a, b):
            diff_rows.append(dict(row, comparison=kind))
    _write_csv(out / f'intervals_{set_name}.csv', rows)
    _write_csv(out / f'paired_differences_{set_name}.csv', diff_rows)
    return res, len(rows), len(diff_rows)


def _boxes_near_line(det, frames, line, height, conf):
    """Detections at or above conf whose centre lies within TAG_HEIGHT of the line segment."""
    for f in frames:
        if f < 0 or f >= len(det):
            continue
        xyxy, c = det[f]
        for (x1, y1, x2, y2), s in zip(xyxy, c):
            if s >= conf and _seg_dist(((x1 + x2) / 2, (y1 + y2) / 2), line) <= TAG_HEIGHT * height:
                return True
    return False


def _seg_dist(p, line):
    (ax, ay), (bx, by) = line.a, line.b
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)))
    return float(np.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy)))


def failure_tags(run_dir, set_name, manifest, res, inputs, labels, lines, out):
    """One tag per false or missed event of RT and Acc (research R7)."""
    from .diagnostics import duplicate_candidates
    sel = manifest['selections']
    by_input = {i.input_id: i for i in inputs}
    fps = {i.input_id: i.fps for i in inputs}
    rows = []
    for preset, name in (('RT', sel['RT']), ('Acc', sel['Acc'])):
        d, t, c = name.split('_')
        conf = final_run.stage1_settings(d, t).get('conf', final_run.stage1_settings(d, t).get('high_thresh', 0.5))
        cache = io.Cache(Path(run_dir) / 'caches' / set_name / d) if set_name != 'camera1' else io.Cache(
            final_run.pipeline.cache_for(d, 'camera1'))
        tdir = Path(run_dir) / 'tracks' / set_name / f'{d}_{t}'
        evs = io.read_events(Path(run_dir) / 'events' / set_name / name / 'events.csv')
        r = res[name]
        matched_l = {m['label_event_id'] for m in r['matches']}
        matched_p = {m['pred_event_id'] for m in r['matches']}
        tracks = {i: io.read_mot(tdir / f'{i}.txt') for i in by_input}
        dups = duplicate_candidates(evs, tracks, {i: by_input[i].height for i in by_input})
        dup_ids = {x['event_b'] for x in dups} | {x['event_a'] for x in dups}
        ids = set(by_input)
        for l in labels:
            if l['input_id'] not in ids or l.get('ambiguous') or l['event_id'] in matched_l:
                continue
            inp = by_input[l['input_id']]
            line = lines[l['input_id']][0]
            f0 = int(round(l['time_s'] * fps[l['input_id']]))
            win = range(f0 - int(TAG_SECONDS * inp.fps), f0 + int(TAG_SECONDS * inp.fps) + 1)
            det = cache.load(l['input_id']).per_frame()
            rows_t = tracks[l['input_id']]
            near = [rr for rr in rows_t if win.start <= rr[0] < win.stop
                    and _seg_dist(((rr[2] + rr[4]) / 2, (rr[3] + rr[5]) / 2), line) <= TAG_HEIGHT * inp.height]
            ids_near = {int(rr[1]) for rr in near}
            frag = False
            if len(ids_near) > 1:
                span = {k: (rows_t[rows_t[:, 1] == k][:, 0].min(), rows_t[rows_t[:, 1] == k][:, 0].max()) for k in ids_near}
                frag = any(span[a][1] < span[b][0] and win.start <= span[a][1] and span[b][0] < win.stop
                           for a in ids_near for b in ids_near if a != b)
            if not _boxes_near_line(det, win, line, inp.height, conf):
                tag = 'missed detection'
            elif frag:
                tag = 'fragmentation'
            else:
                tag = 'counter refused'
            rows.append({'preset': preset, 'config': name, 'kind': 'FN', 'input_id': l['input_id'], 'event_id': l['event_id'],
                         'direction': l['direction'], 'time_s': l['time_s'], 'tag': tag, 'tracks_near': len(ids_near)})
        for e in evs:
            if e['input_id'] not in ids or e['event_id'] in matched_p:
                continue
            same = [x for x in evs if x['input_id'] == e['input_id'] and x['track_id'] == e['track_id']
                    and x['direction'] != e['direction'] and abs(float(x['crossing_time_s']) - float(e['crossing_time_s'])) <= 2.0]
            trk = tracks[e['input_id']]
            confs = trk[trk[:, 1] == int(e['track_id'])][:, 6]
            if e['event_id'] in dup_ids:
                tag = 'duplicate count'
            elif same:
                tag = 'line jitter'
            elif len(confs) and float(np.median(confs)) < conf + 0.1:
                tag = 'false positive detection'
            else:
                tag = 'other'
            rows.append({'preset': preset, 'config': name, 'kind': 'FP', 'input_id': e['input_id'], 'event_id': e['event_id'],
                         'direction': e['direction'], 'time_s': e['crossing_time_s'], 'tag': tag, 'track_id': e['track_id']})
    _write_csv(out / f'failure_tags_{set_name}.csv', rows)
    counts = {}
    for r in rows:
        k = (r['preset'], r['kind'], r['tag'])
        counts[k] = counts.get(k, 0) + 1
    _write_csv(out / f'failure_counts_{set_name}.csv',
               [{'preset': k[0], 'kind': k[1], 'tag': k[2], 'events': v} for k, v in sorted(counts.items())])
    return rows


def tables(run_dir, sets, manifest, out):
    """Headline tables per set, RQ1, strata and the speed-accuracy fronts."""
    run_dir = Path(run_dir)
    speed = {}
    for p in sorted((io.ROOT / '05_KetQuaThucNghiem/speed_2026-11-03_200003').glob('D*/speed.csv')):
        for r in _read_csv(p):
            speed[(r['detector'], r['tracker'])] = float(r['fps'])
    head = {'camera1': ('pm1s', 'shift_0.45'), 'camera2': ('pm1s', 'unshifted'), 'ucsd': ('ma_chan_2s', 'unshifted'),
            'grandcentral': ('ma_chan_2s', 'unshifted')}
    fronts = {}
    for s in sets:
        summ = _read_csv(run_dir / 'scores' / f'summary_{s}.csv')
        rule, label = head[s]
        rows = [dict(r, fps=speed[(r['detector'], r['tracker'])]) for r in summ
                if r['rule'] == rule and r['shift_label'] == label and r['ablation'] == 'False']
        rows.sort(key=lambda r: -_f(r['f1']))
        _write_csv(out / f'table_{s}.csv', rows)
        fronts[s] = rows
        abl = [r for r in summ if r['rule'] == rule and r['shift_label'] == label and
               (r['ablation'] == 'True' or r['config'] in (manifest['selections']['RT'], manifest['selections']['Acc']))]
        _write_csv(out / f'ablation_failsafe_{s}.csv', abl)
    det = run_dir / 'scores'
    for p in det.glob('detection_*.csv'):
        _write_csv(out / f'strata_{p.stem}.csv', [r for r in _read_csv(p) if r.get('stratum')])
    if (run_dir / 'rq1' / 'rq1.json').is_file():
        (out / 'rq1.json').write_text((run_dir / 'rq1' / 'rq1.json').read_text())
    return fronts


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def figures(fronts, manifest, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sel = manifest['selections']
    for s, rows in fronts.items():
        fig, ax = plt.subplots(figsize=(7, 4.5))
        colors = {c: plt.cm.tab10(k) for k, c in enumerate(config.MAIN_COUNTERS)}
        for c in config.MAIN_COUNTERS:
            pts = [(r['fps'], _f(r['f1'])) for r in rows if r['counter'] == c]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, color=colors[c], label=c, alpha=0.8)
        for key in ('RT', 'Acc'):
            r = next((r for r in rows if r['config'] == sel[key]), None)
            if r:
                ax.scatter([r['fps']], [_f(r['f1'])], s=90, facecolors='none', edgecolors='black')
                ax.annotate(f"{key} {r['config']}", (r['fps'], _f(r['f1'])), textcoords='offset points', xytext=(6, -12), fontsize=8)
        ax.set_xlabel('processing FPS, RTX 2070 (A11)')
        ax.set_ylabel('Event-F1 (headline rule)')
        ax.set_title(f'Speed and accuracy, 240 configurations: {s}')
        ax.legend(title='counter', fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f'front_{s}.png', dpi=150)
        plt.close(fig)


def analyse(run_dir, out):
    run_dir = Path(run_dir).resolve()
    out = io.new_dir(out)
    manifest, sets = load(run_dir)
    record = {'run': str(run_dir.relative_to(io.ROOT)), 'sets': sets, 'rules': 'specs/008-freeze-final-run research R7'}
    for s in sets:
        if s in HEADLINE:
            res, n, nd = intervals(run_dir, s, manifest, out)
            inputs, lines, labels, _ = final_run.set_data(s, manifest)
            tags = failure_tags(run_dir, s, manifest, res, inputs, labels, lines, out)
            record[s] = {'interval_rows': n, 'paired_difference_rows': nd, 'failure_tags': len(tags)}
    fronts = tables(run_dir, sets, manifest, out)
    figures(fronts, manifest, out)
    io.write_json(out / 'run.json', io.run_record('analyse', **record))
    return out
