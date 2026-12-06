"""A10 tuning in two stages (specs/007-tuning-runtime-presets; DEC-048/114/115/116/117).

Stage 1 chooses each detector-tracker pair's tracker settings on MOT17's second half by
TrackEval HOTA over all seven sequences combined, ties to higher IDF1, then the conservative
order (DEC-115). T0, T1 and T2 are tuned first; T3 and T4 then take the same detector's
chosen T2 high threshold as their track-start threshold (protocol: T2-T4 share it).

Stage 2 keeps each pair's stage-1 setting, tracks the 43 Camera 1 validation clips once and
chooses each counter's settings by pooled Event-F1 with the DEC-116 shift, ties to lower
pooled WAPE, then the conservative order (DEC-048/114/117): C2's area share, C3's and C4's
dead band and confirmation, and all three for C5. C0 and C1 have no settings. The failsafe
ablation runs only for the chosen RT and Acc configurations (presets.py, DEC-117).

Every choice file carries a SHA-256 of its sorted contents, so the diagnostics can show that
they changed nothing (FR-015).
"""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np

from . import config, counters, io, pipeline, timebase, trackers
from .evaluate import events as ev
from .evaluate import groundtruth, select, tracking

STAGE1_TRACKERS = ('T0', 'T1', 'T2')    # tuned first; T3/T4 inherit T2's high threshold
INHERITING = ('T3', 'T4')
GRID_SIZES = {'T0': 48, 'T1': 48, 'T2': 12, 'T3': 3, 'T4': 9}
NA = 'n/a'


# ---------------------------------------------------------------------------- shared

def choices_sha256(choices):
    """Hash of a choice table without its own hash field, keys sorted."""
    body = {k: v for k, v in choices.items() if k != 'sha256'}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=io._jsonable).encode()).hexdigest()


def with_sha(choices):
    out = dict(choices)
    out['sha256'] = choices_sha256(out)
    return out


def _num(v):
    """n/a (or a missing value) counts as 0 when choosing (DEC-048)."""
    return 0.0 if v in (None, NA, '') else float(v)


def write_rows(path, rows, fields=None):
    keys = list(fields or [])
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def setting_label(settings):
    return '_'.join(f'{k}{settings[k]:g}' for k in sorted(settings))


# ---------------------------------------------------------------------------- stage 1

def tracker_grid(tracker, t2_high=None):
    """Every grid setting of one tracker at 10 FPS (config.GRIDS; 48/48/12/3/9)."""
    G = config.GRIDS
    if tracker in ('T0', 'T1'):
        return [{'conf': c, 'gate': g, 'max_age': m} for c, g, m in itertools.product(G['conf'], G['gate'], G['max_age'])]
    if tracker == 'T2':
        return [{'high_thresh': h, 'max_age': m} for h, m in itertools.product(G['high_thresh'], G['max_age'])]
    if t2_high is None:
        raise ValueError(f'{tracker} needs the detector\'s chosen T2 high threshold')
    if tracker == 'T3':
        return [{'max_age': m, 'new_track_thresh': t2_high} for m in G['max_age']]
    if tracker == 'T4':
        return [{'max_age': m, 'new_track_thresh': t2_high, 'ema_alpha': a}
                for m, a in itertools.product(G['max_age'], G['ema_alpha'])]
    raise ValueError(f'unknown tracker {tracker}')


def tracker_cfg(detector, tracker, settings):
    return config.validate({'detector': detector, 'tracker': tracker, 'counter': 'C0', 'settings_10fps': settings})


def trackeval_name(cfg):
    """TrackEval folder name of one setting: the tracker key without the detector."""
    return config.tracker_key(cfg).split('_', 1)[1]


_PER_FRAME = {}


def _per_frame(cache_dir, input_id):
    key = (cache_dir, input_id)
    if key not in _PER_FRAME:
        _PER_FRAME[key] = io.Cache(cache_dir).load(input_id).per_frame()
    return _PER_FRAME[key]


def _stage1_job(args):
    """Track one sequence's scored frames with one setting; frames written relative to them."""
    cfg, cache_dir, inp, start, stop, out_file = args
    per_frame = _per_frame(cache_dir, inp.input_id)
    if len(per_frame) != inp.n_frames:
        raise io.PipelineError(f'{inp.input_id}: cache has {len(per_frame)} frames, sequence {inp.n_frames}')
    conv = timebase.convert(config.tracker_part(cfg), inp.fps)
    t0 = time.perf_counter()
    rows, _, _ = trackers.run(cfg['tracker'], per_frame[start:stop], conv, inp.width, inp.height)
    seconds = time.perf_counter() - t0
    rows = io.round_tracks(rows)
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    io.write_mot(out_file, rows, frame_base=1)
    return trackeval_name(cfg), inp.input_id, conv, seconds


def _write_gt(root, benchmark, inputs, ranges):
    seqs = []
    for inp in inputs:
        start, stop = ranges[inp.input_id]
        gt = groundtruth.read_gt(Path(inp.media_ref) / 'gt/gt.txt', inp.n_frames).frame_slice(start, stop)
        tracking.write_gt(root, benchmark, inp.input_id, gt, inp.fps, inp.width, inp.height)
        seqs.append(inp.input_id)
    tracking.write_seqmap(root, benchmark, seqs)


def score_settings(root, benchmark, names, seqs):
    """One TrackEval call for one pair's settings; {name: {'hota', 'idf1', 'mota', per seq}}."""
    res = tracking.run(root, benchmark, names)
    out = {}
    for name in names:
        by_seq = {r['seq']: r for r in res.get(name, [])}
        comb = by_seq.get('COMBINED')
        out[name] = {
            'hota': comb.get('HOTA', NA) if comb else NA,
            'idf1': comb.get('IDF1', NA) if comb else NA,
            'mota': comb.get('MOTA', NA) if comb else NA,
            'per_seq_hota': {s: by_seq[s].get('HOTA', NA) if s in by_seq else NA for s in seqs},
        }
    return out


def choose_tracker(candidates):
    """select.select_tracker with n/a HOTA or IDF1 as 0; refuses a partial table."""
    pool = [{'settings': c['settings_10fps'], 'hota': _num(c['hota']), 'idf1': _num(c['idf1']), 'row': c}
            for c in candidates]
    chosen, steps = select.select_tracker(pool)
    return chosen['row'], steps


def check_complete(tracker, candidates, expected=None):
    want = expected if expected is not None else GRID_SIZES[tracker]
    if len(candidates) != want:
        raise io.PipelineError(f'{tracker}: {len(candidates)} of {want} settings scored; no choice from a partial table')


def tune_trackers(detector, out_dir, work_dir, half=2, workers=None, only=None, max_frames=None,
                  settings_limit=None, te_threads=3):
    """Stage 1 for one detector's five pairs. Returns the output folder.

    only / max_frames / settings_limit are for smoke runs and are recorded; a real run uses
    the seven sequences, the whole second half and every grid setting.
    """
    if half != 2:
        raise io.PipelineError("MOT17's first half is a diagnostic (DEC-115); tune-trackers uses the second half")
    t_start = time.time()
    out = io.new_dir(out_dir)
    work = io.new_dir(work_dir)
    inputs = io.mot_inputs('mot17')
    if only:
        inputs = [i for i in inputs if i.input_id in set(only)]
    if not inputs:
        raise io.PipelineError('no MOT17 sequences selected')
    cache_dir = pipeline.cache_for(detector, 'mot17')
    cache = io.Cache(cache_dir)
    io.check_not_frozen([i.set for i in inputs], [cache_dir] + [i.media_ref for i in inputs])
    if pipeline.cache_detector(cache) and pipeline.cache_detector(cache) != detector:
        raise io.PipelineError(f'cache {cache_dir} holds {pipeline.cache_detector(cache)}, not {detector}')
    ranges = {}
    for i in inputs:
        start, stop = io.mot17_half_range(i.n_frames, 2)
        if max_frames:
            stop = min(stop, start + int(max_frames))
        ranges[i.input_id] = (start, stop)
    seqs = [i.input_id for i in inputs]
    workers = workers or pipeline.default_workers()
    timing = {}

    def grid(tracker, t2_high=None):
        g = tracker_grid(tracker, t2_high)
        return g[:settings_limit] if settings_limit else g

    def run_phase(tracker_list, t2_high=None):
        cfgs = {t: [tracker_cfg(detector, t, s) for s in grid(t, t2_high)] for t in tracker_list}
        roots = {t: work / f'trackeval_{t}' for t in tracker_list}
        for t in tracker_list:
            _write_gt(roots[t], 'MOT17', inputs, ranges)
        jobs = []
        for t in tracker_list:
            for cfg in cfgs[t]:
                d = roots[t] / 'trackers' / f'MOT17-{tracking.SPLIT}' / trackeval_name(cfg) / 'data'
                for i in inputs:
                    start, stop = ranges[i.input_id]
                    jobs.append((cfg, str(cache_dir), i, start, stop, str(d / f'{i.input_id}.txt')))
        t0 = time.time()
        conv_of, secs = {}, 0.0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for name, seq, conv, s in ex.map(_stage1_job, jobs, chunksize=4):
                conv_of.setdefault(name, {})[seq] = conv
                secs += s
        timing[f"track_{'_'.join(tracker_list)}_s"] = round(time.time() - t0, 1)
        timing[f"track_{'_'.join(tracker_list)}_cpu_s"] = round(secs, 1)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=te_threads) as ex:
            futs = {t: ex.submit(score_settings, roots[t], 'MOT17', [trackeval_name(c) for c in cfgs[t]], seqs)
                    for t in tracker_list}
            scores = {t: f.result() for t, f in futs.items()}
        timing[f"trackeval_{'_'.join(tracker_list)}_s"] = round(time.time() - t0, 1)
        result = {}
        for t in tracker_list:
            rows = []
            for cfg in cfgs[t]:
                name = trackeval_name(cfg)
                sc = scores[t].get(name)
                if sc is None or sc['hota'] == NA:
                    continue                      # missing or failed: the completeness check stops the pair
                rows.append({'detector': detector, 'tracker': t, 'settings_10fps': cfg['settings_10fps'],
                             'settings_converted': conv_of.get(name, {}), 'trackeval_name': name, **sc})
            check_complete(t, rows, len(cfgs[t]))
            chosen, steps = choose_tracker(rows)
            result[t] = (rows, chosen, steps)
        return result

    res = run_phase(STAGE1_TRACKERS)
    t2_high = res['T2'][1]['settings_10fps']['high_thresh']
    res.update(run_phase(INHERITING, t2_high))

    candidates, choices = [], {}
    for t in config.TRACKERS:
        rows, chosen, steps = res[t]
        candidates.extend(rows)
        choices[f'{detector}_{t}'] = {
            'detector': detector, 'tracker': t, 'settings_10fps': chosen['settings_10fps'],
            'settings_converted': chosen['settings_converted'], 'hota': chosen['hota'], 'idf1': chosen['idf1'],
            'mota': chosen['mota'], 'steps': steps,
            'inherited_t2_high_thresh': t2_high if t in INHERITING else None}
    choices = with_sha(choices)
    write_rows(out / 'tracker_candidates.csv', [_candidate_csv(r, seqs) for r in candidates])
    io.write_json(out / 'tracker_choices.json', choices)
    smoke = bool(only or max_frames or settings_limit)
    io.write_json(out / 'run.json', io.run_record(
        'tune-trackers', detector=detector, set='mot17', half=2, smoke=smoke,
        smoke_limits={'only': only, 'max_frames': max_frames, 'settings_limit': settings_limit},
        inputs={i.input_id: {'frames_0based': list(ranges[i.input_id]), 'n_frames': i.n_frames, 'fps': i.fps,
                             'gt': str(Path(i.media_ref) / 'gt/gt.txt')} for i in inputs},
        cache=str(cache_dir), cache_manifest_sha256=io.sha256(Path(cache_dir) / 'manifest.jsonl'),
        cache_settings_sha256=io.sha256(Path(cache_dir) / 'settings.json'),
        work_dir=str(work), candidates=len(candidates), choices_sha256=choices['sha256'],
        timing=timing, elapsed_s=round(time.time() - t_start, 1), workers=workers,
        device='cpu (cached boxes; no detector runs)'))
    return out


def _candidate_csv(r, seqs):
    row = {'detector': r['detector'], 'tracker': r['tracker'],
           'settings_json': json.dumps(r['settings_10fps'], sort_keys=True),
           'hota': r['hota'], 'idf1': r['idf1'], 'mota': r['mota']}
    for s in seqs:
        row[f'hota_{s}'] = r['per_seq_hota'].get(s, NA)
    return row


def choices_from_candidates_csv(path):
    """Re-run the stage-1 selection from a candidate table (SC-002)."""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    by = {}
    for r in rows:
        by.setdefault((r['detector'], r['tracker']), []).append(
            {'settings_10fps': json.loads(r['settings_json']), 'hota': r['hota'], 'idf1': r['idf1']})
    return {f'{d}_{t}': choose_tracker(c)[0]['settings_10fps'] for (d, t), c in by.items()}


# ---------------------------------------------------------------------------- stage 2

TUNED_COUNTERS = config.MAIN_COUNTERS          # C0-C5 (DEC-117)
COUNTER_GRID_SIZES = {'C0': 1, 'C1': 1, 'C2': 3, 'C3': 6, 'C4': 6, 'C5': 18}
PER_DETECTOR = len(config.TRACKERS) * len(TUNED_COUNTERS)   # 30 configuration choices


def counter_grid(counter):
    G = config.GRIDS
    if counter in ('C0', 'C1'):
        return [{}]
    if counter == 'C2':
        return [{'min_area': a} for a in G['min_area']]
    base = [{'dead_band': d, 'confirm': c} for d, c in itertools.product(G['dead_band'], G['confirm'])]
    if counter in ('C3', 'C4'):
        return base
    if counter == 'C5':
        return [dict(b, min_area=a) for b in base for a in G['min_area']]
    raise ValueError(f'unknown counter {counter}')


def find_tracker_choices(path, detector):
    """Stage-1 choices of one detector from DIR/<Dk>/ or DIR/; checks the hash and all 5 pairs."""
    path = Path(path)
    for p in (path / detector / 'tracker_choices.json', path / 'tracker_choices.json'):
        if p.is_file():
            choices = json.loads(p.read_text())
            break
    else:
        raise io.PipelineError(f'no stage-1 tracker_choices.json for {detector} under {path}; run tune-trackers first')
    if choices.get('sha256') != choices_sha256(choices):
        raise io.PipelineError(f'{p}: stage-1 choice hash does not match its contents')
    missing = [t for t in config.TRACKERS if f'{detector}_{t}' not in choices]
    if missing:
        raise io.PipelineError(f'{p} lacks stage-1 choices for {detector} {missing}; no stage 2 without all five')
    return p, choices


def full_cfg(detector, tracker, tracker_settings, counter, counter_settings):
    return config.validate({'detector': detector, 'tracker': tracker, 'counter': counter,
                            'settings_10fps': dict(tracker_settings, **counter_settings)})


def pooled_scores(preds, labels, inputs, lines):
    out = {}
    for tag, shift in (('', True), ('_raw', False)):
        res = ev.score(preds, labels, inputs, lines, 'pm1s', shift=shift)
        row = ev.summarise(res['units'], 'pooled')
        out.update({f'tp{tag}': row['tp'], f'fp{tag}': row['fp'], f'fn{tag}': row['fn'],
                    f'f1{tag}': row['f1'], f'wape{tag}': row['wape']})
    return out


def _count_all(cfg, tracks, lines, inputs):
    events = []
    for inp in inputs:
        rows, ends = tracks[inp.input_id]
        evs, _ = pipeline.count_input(cfg, rows, ends, lines[inp.input_id], inp)
        events.extend(evs)
    return events


def load_tracks(tracks_dir, inputs):
    out = {}
    for inp in inputs:
        rows = io.read_mot(Path(tracks_dir) / f'{inp.input_id}.txt', frame_base=1)
        ends = {int(k): v for k, v in json.loads((Path(tracks_dir) / f'{inp.input_id}.ends.json').read_text()).items()}
        out[inp.input_id] = (rows, ends)
    return out


def choose_counter(rows):
    """select.select on shifted pooled Event-F1 (n/a as 0), then WAPE, then conservative."""
    pool = [{'settings': r['counter_settings'], 'f1': _num(r['f1']), 'wape': r['wape'], 'row': r} for r in rows]
    chosen, steps = select.select(pool)
    return chosen['row'], steps


def _stage2_pair(args):
    """Count and score every counter setting of one pair on its saved validation tracks."""
    detector, tracker, tsettings, tracks_dir, inputs, lines, labels, events_dir = args
    tracks = load_tracks(tracks_dir, inputs)
    candidates, choices = [], {}
    for counter in TUNED_COUNTERS:
        rows = []
        for cs in counter_grid(counter):
            cfg = full_cfg(detector, tracker, tsettings, counter, cs)
            sc = pooled_scores(_count_all(cfg, tracks, lines, inputs), labels, inputs, lines)
            rows.append({'detector': detector, 'tracker': tracker, 'counter': counter, 'counter_settings': cs,
                         'configuration': cfg, **sc})
        if len(rows) != COUNTER_GRID_SIZES[counter]:
            raise io.PipelineError(f'{detector}_{tracker}_{counter}: partial candidate table')
        candidates.extend(rows)
        chosen, steps = choose_counter(rows)
        choices[f'{detector}_{tracker}_{counter}'] = (chosen, steps, False)
    # events of every chosen configuration, for presets and diagnostics
    for name, (row, _, _) in choices.items():
        d = Path(events_dir) / name
        d.mkdir(parents=True, exist_ok=True)
        io.write_events(d / 'events.csv', _count_all(row['configuration'], tracks, lines, inputs))
        io.write_json(d / 'configuration.json', row['configuration'])
    return candidates, choices


def tune_counters(stage1, detector, out_dir, workers=None, only=None, trackers_only=None):
    """Stage 2 for one detector: 30 configuration choices (5 trackers x C0-C5)."""
    t_start = time.time()
    choices_path, t_choices = find_tracker_choices(stage1, detector)
    inputs = io.camera1_inputs('validation')
    if only:
        inputs = [i for i in inputs if i.input_id in set(only)]
    if not inputs:
        raise io.PipelineError('no Camera 1 validation clips selected')
    out = io.new_dir(out_dir)
    lines = {i.input_id: io.load_lines(io.CAMERA1_LINE, i.width, i.height, 'camera1') for i in inputs}
    labels = io.cctv_label_events(io.CAMERA1_EVENTS)
    cache_dir = pipeline.cache_for(detector, 'camera1')
    workers = workers or pipeline.default_workers()
    pairs = [t for t in config.TRACKERS if not trackers_only or t in trackers_only]
    timing, track_recs, jobs = {}, {}, []
    for t in pairs:
        tsettings = t_choices[f'{detector}_{t}']['settings_10fps']
        cfg = full_cfg(detector, t, tsettings, 'C0', {})
        t0 = time.time()
        tdir, rec = pipeline.track(cfg, cache_dir, inputs, out / 'tracks' / f'{detector}_{t}', workers=workers)
        timing[f'track_{detector}_{t}_s'] = round(time.time() - t0, 1)
        track_recs[f'{detector}_{t}'] = {'dir': str(tdir.relative_to(out)), 'run_sha256': io.sha256(tdir / 'run.json')}
        jobs.append((detector, t, tsettings, str(tdir), inputs, lines, labels, str(out / 'events')))
    t0 = time.time()
    candidates, choices = [], {}
    with ProcessPoolExecutor(max_workers=min(len(jobs), workers)) as ex:
        for cands, chs in ex.map(_stage2_pair, jobs):
            candidates.extend(cands)
            choices.update(chs)
    timing['count_and_score_s'] = round(time.time() - t0, 1)
    table = {name: _choice_entry(name, row, steps, ablation) for name, (row, steps, ablation) in sorted(choices.items())}
    table = with_sha(table)
    write_rows(out / 'counter_candidates.csv', [_counter_csv(r) for r in candidates])
    io.write_json(out / 'config_choices.json', table)
    smoke = bool(only or trackers_only)
    io.write_json(out / 'run.json', io.run_record(
        'tune-counters', detector=detector, set='camera1', split='validation', smoke=smoke,
        smoke_limits={'only': only, 'trackers': trackers_only}, allow_validation=True,
        permission='scoring Camera 1 validation in A10 (owner, 3 Nov 2026; spec 007 Clarifications)',
        shift_s=ev.SHIFT_S, rule='pm1s', inputs=[i.input_id for i in inputs],
        labels=str(io.CAMERA1_EVENTS), labels_sha256=io.sha256(io.CAMERA1_EVENTS),
        line=str(io.CAMERA1_LINE), line_sha256=io.sha256(io.CAMERA1_LINE),
        cache=str(cache_dir), cache_manifest_sha256=io.sha256(Path(cache_dir) / 'manifest.jsonl'),
        tracker_choices=str(choices_path), tracker_choices_sha256=t_choices['sha256'], tracks=track_recs,
        candidates=len(candidates), choices_sha256=table['sha256'], timing=timing,
        elapsed_s=round(time.time() - t_start, 1), device='cpu (cached boxes; no detector runs)'))
    return out


def _choice_entry(name, row, steps, ablation):
    return {'name': name, 'configuration': row['configuration'], 'f1': row['f1'], 'wape': row['wape'],
            'f1_raw': row['f1_raw'], 'wape_raw': row['wape_raw'], 'tp': row['tp'], 'fp': row['fp'], 'fn': row['fn'],
            'ablation': ablation, 'steps': steps}


def _counter_csv(r):
    out = {'detector': r['detector'], 'tracker': r['tracker'], 'counter': r['counter'],
           'settings_json': json.dumps(r['counter_settings'], sort_keys=True)}
    for k in ('tp', 'fp', 'fn', 'f1', 'wape', 'tp_raw', 'fp_raw', 'fn_raw', 'f1_raw', 'wape_raw'):
        out[k] = r[k]
    return out


def counter_choices_from_csv(path):
    """Re-run the stage-2 selection from a candidate table (SC-002): {name: settings}."""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    by = {}
    for r in rows:
        if r['counter'] not in TUNED_COUNTERS:
            continue
        by.setdefault((r['detector'], r['tracker'], r['counter']), []).append(
            {'counter_settings': json.loads(r['settings_json']), 'f1': r['f1'],
             'wape': NA if r['wape'] in ('', NA) else float(r['wape'])})
    return {f'{d}_{t}_{c}': choose_counter(rs)[0]['counter_settings'] for (d, t, c), rs in by.items()}


def merge_choices(stage2_dir, out_path=None, expect=len(config.DETECTORS)):
    """One table of the 240 configurations from the per-detector files."""
    stage2_dir = Path(stage2_dir)
    merged, sources = {}, {}
    for det in config.DETECTORS[:expect]:
        p = stage2_dir / det / 'config_choices.json'
        if not p.is_file():
            raise io.PipelineError(f'missing {p}')
        c = json.loads(p.read_text())
        if c.get('sha256') != choices_sha256(c):
            raise io.PipelineError(f'{p}: hash does not match its contents')
        sources[det] = c['sha256']
        merged.update({k: v for k, v in c.items() if k != 'sha256'})
    main = [k for k, v in merged.items() if not v['ablation']]
    if len(main) != PER_DETECTOR * expect:
        raise io.PipelineError(f'{len(main)} configuration choices, expected {PER_DETECTOR * expect}')
    merged = with_sha(merged)
    out_path = Path(out_path or stage2_dir / 'config_choices.json')
    if out_path.exists():
        raise io.PipelineError(f'{out_path} exists')
    io.write_json(out_path, merged)
    return out_path, sources, merged['sha256']
