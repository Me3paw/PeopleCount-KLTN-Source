"""A10 diagnostics that choose nothing (FR-012-FR-015; DEC-115/116; EVD-027).

Run only after the stage-1 and stage-2 choices are stored. With the chosen settings:
- tracking (HOTA/IDF1/MOTA, TrackEval) for the 40 pairs on MOT17's first half and on MOT20;
- detection (AP50, and precision and recall at 0.25; DEC-095/112) for D0-D7 on both sets,
  pooled over each set's sequences, with per-sequence rows;
- the EVD-027 rechecks on Camera 1 validation: duplicate-count candidates (same input and
  direction, different tracks, crossing times within 2 s and crossing points within 10% of
  the image height) and the counted-minus-label crossing-time quantiles, raw and with the
  DEC-116 shift (nearest same-direction counted event within 3 s of each label, as EVD-031);
- a hash check: every choice file's SHA-256 recomputed before and after, and equal.
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

from . import config, io, pipeline, timebase, trackers, tuning
from .evaluate import detection, events as ev, groundtruth, tracking

DUP_SECONDS = 2.0
DUP_HEIGHT = 0.10
OFFSET_WINDOW_S = 3.0
QUANTILES = (10, 25, 50, 75, 90)
COUNTERS = config.MAIN_COUNTERS   # C0-C5 (DEC-117)


# ---------------------------------------------------------------------------- hash check

def hash_check(paths):
    """{file: (stored sha256, recomputed sha256, equal)} for every *choices*.json under paths."""
    out = {}
    for root in paths:
        root = Path(root)
        files = [root] if root.is_file() else sorted(root.rglob('*choices*.json'))
        for p in files:
            c = json.loads(p.read_text())
            out[str(p)] = {'stored': c.get('sha256'), 'recomputed': tuning.choices_sha256(c),
                           'file_sha256': io.sha256(p)}
    return out


def hashes_equal(before, after):
    return before.keys() == after.keys() and all(
        before[k]['file_sha256'] == after[k]['file_sha256'] and after[k]['stored'] == after[k]['recomputed']
        for k in before)


# ---------------------------------------------------------------------------- EVD-027 rechecks

def centroid_at(rows, track_id, frame):
    """Centroid of one track at a (fractional) frame, interpolated between observations."""
    r = rows[rows[:, 1] == track_id]
    if not len(r):
        return None
    f = r[:, 0]
    cx, cy = (r[:, 2] + r[:, 4]) / 2, (r[:, 3] + r[:, 5]) / 2
    return float(np.interp(frame, f, cx)), float(np.interp(frame, f, cy))


def duplicate_candidates(events, rows_by_input, height_by_input, seconds=DUP_SECONDS, height=DUP_HEIGHT):
    """Pairs of counted events that may be one person counted twice (EVD-027)."""
    by = {}
    for e in events:
        by.setdefault((e['input_id'], e['direction']), []).append(e)
    out = []
    for (inp, d), es in sorted(by.items()):
        es = sorted(es, key=lambda e: e['crossing_time_s'])
        rows = rows_by_input.get(inp)
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                a, b = es[i], es[j]
                if b['crossing_time_s'] - a['crossing_time_s'] > seconds:
                    break
                if int(a['track_id']) == int(b['track_id']):
                    continue
                pa = centroid_at(rows, int(a['track_id']), a['crossing_frame']) if rows is not None else None
                pb = centroid_at(rows, int(b['track_id']), b['crossing_frame']) if rows is not None else None
                if pa is None or pb is None:
                    continue
                if np.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= height * height_by_input[inp]:
                    out.append({'input_id': inp, 'direction': d, 'event_a': a['event_id'], 'event_b': b['event_id'],
                                'dt_s': round(b['crossing_time_s'] - a['crossing_time_s'], 3)})
    return out


def offsets(events, labels, inputs, window=OFFSET_WINDOW_S):
    """Counted minus label time for each label's nearest same-direction event within window."""
    ids = {i.input_id for i in inputs}
    by = {}
    for e in events:
        by.setdefault((e['input_id'], e['direction']), []).append(float(e['crossing_time_s']))
    out = []
    for l in labels:
        if l['input_id'] not in ids or l.get('ambiguous'):
            continue
        ts = by.get((l['input_id'], l['direction']), [])
        if not ts:
            continue
        dts = np.array(ts) - l['time_s']
        k = int(np.argmin(np.abs(dts)))
        if abs(dts[k]) <= window:
            out.append(float(dts[k]))
    return out


def offset_rows(detector, tracker, counter, dts, shift):
    rows = []
    for q in QUANTILES:
        raw = float(np.percentile(dts, q)) if dts else 'n/a'
        rows.append({'detector': detector, 'tracker': tracker, 'counter': counter, 'quantile': q,
                     'raw_s': round(raw, 3) if dts else raw, 'shifted_s': round(raw + shift, 3) if dts else raw,
                     'n': len(dts)})
    return rows


def validation_rechecks(stage2_dir, choices):
    inputs = io.camera1_inputs('validation')
    labels = io.cctv_label_events(io.CAMERA1_EVENTS)
    heights = {i.input_id: i.height for i in inputs}
    shift = ev.shift_for('camera1')
    dup_rows, dup_detail, off_rows = [], [], []
    for d in config.DETECTORS:
        for t in config.TRACKERS:
            tdir = Path(stage2_dir) / d / 'tracks' / f'{d}_{t}'
            rows = {i.input_id: io.read_mot(tdir / f'{i.input_id}.txt') for i in inputs}
            for c in COUNTERS:
                name = f'{d}_{t}_{c}'
                if name not in choices:
                    raise io.PipelineError(f'no choice {name}')
                evs = io.read_events(Path(stage2_dir) / d / 'events' / name / 'events.csv')
                dups = duplicate_candidates(evs, rows, heights)
                dup_rows.append({'detector': d, 'tracker': t, 'counter': c, 'candidates': len(dups), 'events': len(evs)})
                dup_detail += [dict(x, config=name) for x in dups]
                off_rows += offset_rows(d, t, c, offsets(evs, labels, inputs), shift)
    return dup_rows, dup_detail, off_rows


# ---------------------------------------------------------------------------- MOT diagnostics

def mot_ranges(set_name):
    inputs = io.mot_inputs(set_name)
    if set_name == 'mot17':
        return inputs, {i.input_id: io.mot17_half_range(i.n_frames, 1) for i in inputs}
    return inputs, {i.input_id: (0, i.n_frames) for i in inputs}


def _diag_job(args):
    cfg, cache_dir, inp, start, stop, out_file = args
    per_frame = io.Cache(cache_dir).load(inp.input_id).per_frame()
    conv = timebase.convert(config.tracker_part(cfg), inp.fps)
    rows, _, _ = trackers.run(cfg['tracker'], per_frame[start:stop], conv, inp.width, inp.height)
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    io.write_mot(out_file, io.round_tracks(rows), frame_base=1)
    return inp.input_id


def tracking_diagnostics(choices, set_name, work, workers):
    """HOTA/IDF1/MOTA of the 40 pairs with their chosen tracker settings on one MOT set."""
    bench = 'MOT17' if set_name == 'mot17' else 'MOT20'
    inputs, ranges = mot_ranges(set_name)
    jobs, roots = [], {}
    for d in config.DETECTORS:
        root = Path(work) / f'{set_name}_{d}'
        roots[d] = root
        tuning._write_gt(root, bench, inputs, ranges)
        cache_dir = pipeline.cache_for(d, set_name)
        for t in config.TRACKERS:
            cfg = config.validate(dict(choices[f'{d}_{t}_C0']['configuration']))
            for i in inputs:
                s, e = ranges[i.input_id]
                jobs.append((cfg, str(cache_dir), i, s, e,
                             str(root / 'trackers' / f'{bench}-{tracking.SPLIT}' / t / 'data' / f'{i.input_id}.txt')))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_diag_job, jobs))
    rows = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        res = {d: ex.submit(tracking.run, roots[d], bench, list(config.TRACKERS)) for d in config.DETECTORS}
        for d in config.DETECTORS:
            for t, rs in res[d].result().items():
                comb = next(r for r in rs if r['seq'] == 'COMBINED')
                rows.append({'set': set_name if set_name == 'mot20' else 'mot17_half1', 'detector': d, 'tracker': t,
                             'hota': comb['HOTA'], 'idf1': comb['IDF1'], 'mota': comb['MOTA']})
    return rows


def concat_gt(parts):
    """Join several GroundTruth objects end to end (frames offset), for pooled AP."""
    n, fr, tid, xy, mk, cl, vi = 0, [], [], [], [], [], []
    for g in parts:
        fr.append(g.frame + n)
        tid.append(g.track_id)
        xy.append(g.xyxy.reshape(-1, 4))
        mk.append(g.mark)
        cl.append(g.cls)
        vi.append(g.vis)
        n += g.n_frames
    return groundtruth.GroundTruth(n, *(np.concatenate(a) for a in (fr, tid, xy, mk, cl, vi)))


def _det_job(args):
    d, set_name, cache_dir, inputs, ranges = args
    cache = io.Cache(cache_dir)
    gts, dets, rows = [], [], []
    for i in inputs:
        s, e = ranges[i.input_id]
        gt = groundtruth.read_gt(Path(i.media_ref) / 'gt/gt.txt', i.n_frames).frame_slice(s, e)
        det = cache.load(i.input_id).per_frame()[s:e]
        r = detection.score(det, gt)
        rows.append({'set': set_name, 'detector': d, 'seq': i.input_id, 'ap50': r['ap50'],
                     'precision_025': r['precision'], 'recall_025': r['recall']})
        gts.append(gt)
        dets.extend(det)
    r = detection.score(dets, concat_gt(gts))
    rows.insert(0, {'set': set_name, 'detector': d, 'seq': 'pooled', 'ap50': r['ap50'],
                    'precision_025': r['precision'], 'recall_025': r['recall']})
    return rows


def detection_diagnostics(set_name, workers):
    inputs, ranges = mot_ranges(set_name)
    label = set_name if set_name == 'mot20' else 'mot17_half1'
    jobs = [(d, label, str(pipeline.cache_for(d, set_name)), inputs, ranges) for d in config.DETECTORS]
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        for r in ex.map(_det_job, jobs):
            rows += r
    return rows


# ---------------------------------------------------------------------------- command

def diagnose(stage2_dir, out_dir, stage1_dir=None, work_dir=None, workers=None, sets=('mot17', 'mot20')):
    from .presets import load_choices
    t_start = time.time()
    choices_path, choices = load_choices(stage2_dir)           # refuses before choices exist
    stage2_dir = Path(choices_path).parent
    hash_paths = [stage2_dir] + ([Path(stage1_dir)] if stage1_dir else [])
    before = hash_check(hash_paths)
    out = io.new_dir(out_dir)
    work = io.new_dir(work_dir or io.ROOT / 'temp' / 'tuning_work' / f'diag_{Path(out_dir).name}')
    workers = workers or pipeline.default_workers()
    timing = {}
    track_rows, det_rows = [], []
    for s in sets:
        t0 = time.time()
        track_rows += tracking_diagnostics(choices, s, work, workers)
        det_rows += detection_diagnostics(s, workers)
        timing[s] = round(time.time() - t0, 1)
    t0 = time.time()
    dup_rows, dup_detail, off_rows = validation_rechecks(stage2_dir, choices)
    timing['validation_rechecks'] = round(time.time() - t0, 1)
    tuning.write_rows(out / 'diag_tracking.csv', track_rows)
    tuning.write_rows(out / 'diag_detection.csv', det_rows)
    tuning.write_rows(out / 'diag_duplicates.csv', dup_rows)
    tuning.write_rows(out / 'diag_duplicate_pairs.csv', dup_detail,
                      ['config', 'input_id', 'direction', 'event_a', 'event_b', 'dt_s'])
    tuning.write_rows(out / 'diag_offset.csv', off_rows)
    after = hash_check(hash_paths)
    equal = hashes_equal(before, after)
    io.write_json(out / 'hash_check.json', {'before': before, 'after': after, 'equal': equal})
    io.write_json(out / 'run.json', io.run_record(
        'diagnose', choices=str(choices_path), choices_sha256=choices['sha256'], stage1=str(stage1_dir),
        sets={s: [i.input_id for i in mot_ranges(s)[0]] for s in sets},
        mot17_half=1, mot20_caches={d: str(pipeline.MOT20_CACHES[d]) for d in config.DETECTORS},
        validation_inputs=[i.input_id for i in io.camera1_inputs('validation')],
        allow_validation=True, rules={'duplicate_s': DUP_SECONDS, 'duplicate_height': DUP_HEIGHT,
                                      'offset_window_s': OFFSET_WINDOW_S, 'shift_s': ev.SHIFT_S},
        work_dir=str(work), hash_equal=equal, timing=timing, elapsed_s=round(time.time() - t_start, 1)))
    if not equal:
        raise io.PipelineError('a choice file changed during the diagnostics')
    return out
