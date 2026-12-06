"""Command entry (specs/004-counting-pipeline-evaluator/contracts/cli.md).

Run from the workspace root:
    PYTHONPATH=04_MaNguon_Code/pipeline_2026-11-03_171843 .venv/bin/python -m peoplecount <command> ...
Every command refuses an existing non-empty output folder and writes a run record.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from . import config, fusion, io, pipeline

CAMERA1_CLIPS, CAMERA1_EVENTS = io.CAMERA1_CLIPS, io.CAMERA1_EVENTS      # DEC-084
CAMERA1_LINE, CAMERA1_CLIP_DIR = io.CAMERA1_LINE, io.CAMERA1_CLIP_DIR      # DEC-083


# ---------------------------------------------------------------------------- inputs

def add_inputs(p):
    g = p.add_argument_group('inputs (one of)')
    g.add_argument('--inputs', help='inputs table CSV (contracts/files.md)')
    g.add_argument('--camera1', choices=('development', 'validation', 'all'),
                   help='locked Camera 1 clips (DEC-084) of this split')
    g.add_argument('--mot17', action='store_true', help='MOT17 training sequences')
    p.add_argument('--half', type=int, choices=(1, 2), help='MOT17 half: 2 tunes trackers, 1 debugging and diagnostic (DEC-112/115)')
    p.add_argument('--only', nargs='*', help='input ids to keep')
    p.add_argument('--final-run-record', help='frozen final-run record (A12) for frozen test sets')


def resolve_inputs(a):
    if a.inputs:
        inputs = io.read_inputs(a.inputs)
    elif a.camera1:
        line = json.loads(CAMERA1_LINE.read_text())
        inputs = io.cctv_inputs(CAMERA1_CLIPS, 'camera1', line['width'], line['height'], CAMERA1_CLIP_DIR)
        if a.camera1 != 'all':
            inputs = [i for i in inputs if i.split == a.camera1]
    elif a.mot17:
        inputs = io.mot_inputs('mot17')
    else:
        raise io.PipelineError('give --inputs, --camera1 or --mot17')
    if a.only:
        inputs = [i for i in inputs if i.input_id in set(a.only)]
    ranges = None
    if a.half:
        if any(i.set != 'mot17' for i in inputs):
            raise io.PipelineError('--half applies to MOT17 only')
        ranges = {i.input_id: io.mot17_half_range(i.n_frames, a.half) for i in inputs}
    return inputs, ranges


def lines_for(inputs, line_path):
    out = {}
    cache = {}
    for i in inputs:
        key = (i.width, i.height, i.set)
        if key not in cache:
            cache[key] = io.load_lines(line_path, i.width, i.height, i.set)
        lines = cache[key]
        if i.line_ids and i.line_ids != ['main']:
            lines = [l for l in lines if l.line_id in i.line_ids]
        out[i.input_id] = lines
    return out


def default_line(a):
    return a.lines or (str(CAMERA1_LINE) if a.camera1 else None)


# ---------------------------------------------------------------------------- commands

def cmd_fuse(a):
    pair = config.FUSED[a.detector]
    caches = a.caches or [str(pipeline.CANONICAL_CACHES[d]) for d in pair]
    sizes = {}
    line = json.loads(CAMERA1_LINE.read_text())
    for inp in io.cctv_inputs(CAMERA1_CLIPS, 'camera1', line['width'], line['height']):
        sizes[inp.input_id] = (inp.width, inp.height)
    for inp in io.mot_inputs('mot17') + io.mot_inputs('mot20'):   # MOT20: package 007, T031
        sizes[inp.input_id] = (inp.width, inp.height)
    out = fusion.write_fused_cache(a.out, a.detector, caches[0], caches[1], sizes, a.only or None)
    print(out)


def _cache_map(a):
    m = dict(pipeline.CANONICAL_CACHES)
    for spec in a.cache or []:
        det, path = spec.split('=', 1)
        m[det] = Path(path)
    return m


def cmd_track(a):
    cfg = config.load(a.config, check_mode=a.check_mode)
    inputs, ranges = resolve_inputs(a)
    cache = _cache_map(a)[cfg['detector']]
    out, rec = pipeline.track(cfg, cache, inputs, a.out, ranges, a.workers, a.final_run_record, a.check_mode)
    print(out)


def cmd_count(a):
    cfg = config.load(a.config, check_mode=a.check_mode)
    inputs, _ = resolve_inputs(a)
    out, events = pipeline.count(cfg, a.tracks, lines_for(inputs, default_line(a)), inputs, a.out)
    print(out, len(events), 'events')


def cmd_run(a):
    cfgs = []
    for p in a.config:
        data = json.loads(Path(p).read_text())
        for c in (data if isinstance(data, list) else [data]):
            cfgs.append(config.validate(c, check_mode=a.check_mode))
    inputs, ranges = resolve_inputs(a)
    summary = pipeline.run_many(cfgs, _cache_map(a), inputs, lines_for(inputs, default_line(a)), a.out, ranges,
                                a.workers, a.final_run_record, a.check_mode)
    io.write_json(Path(a.out) / 'summary.json', summary)
    print(Path(a.out) / 'summary.json')


def cmd_run_video(a):
    from . import video
    cfg = config.load(a.config, check_mode=a.check_mode)
    device = 'cpu' if a.device == 'cpu' else int(a.device)
    out, rec, events, _ = video.run_video(cfg, a.video, a.line, a.out, a.set, device, a.warmup,
                                          final_run_record=a.final_run_record, max_frames=a.max_frames)
    print(out, len(events), 'events', f"{rec['processing_fps']:.1f} FPS" if rec['processing_fps'] else '')


def cmd_score_events(a):
    from .evaluate import events as ev
    inputs, _ = resolve_inputs(a)
    io.check_not_frozen([i.set for i in inputs], [a.labels or ''], a.final_run_record)
    if a.camera1 and a.camera1 != 'development' and not a.final_run_record and not a.allow_validation:
        raise io.PipelineError('scoring Camera 1 validation belongs to A10; pass --allow-validation there')
    labels = io.read_label_events(a.labels) if a.labels else io.cctv_label_events(CAMERA1_EVENTS)
    preds = io.read_events(Path(a.pred) / 'events.csv')
    lines = lines_for(inputs, default_line(a))
    out = io.new_dir(a.out)
    name = json.loads((Path(a.pred) / 'run.json').read_text()).get('config_name', '') if (Path(a.pred) / 'run.json').is_file() else ''
    shift = not a.no_shift
    main = ev.score(preds, labels, inputs, lines, a.rule, shift=shift)
    sens = ev.score(preds, labels, inputs, lines, a.rule, ambiguous_as_normal=True, shift=shift)
    rows = ev.table(main, name, a.set or '') + [r for r in ev.table(sens, name, a.set or '') if r['scope'] == 'pooled']
    _write_rows(out / 'scores.csv', rows)
    unit_of = {i.input_id: i.unit_id for i in inputs}
    io.write_json(out / 'scores.json', io.run_record(
        'score-events', config_name=name, set=a.set, rule=a.rule, shift_s=main['shift_s'], pred=str(a.pred),
        pred_events_sha256=io.sha256(Path(a.pred) / 'events.csv'),
        labels=str(a.labels or CAMERA1_EVENTS), labels_sha256=io.sha256(a.labels or CAMERA1_EVENTS),
        rows=rows, result=main, sensitivity=sens, unit_of=unit_of,
        grand_central_mean_f1=ev.mean_line_direction_f1(main)))
    print(out / 'scores.csv')


def _write_rows(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def cmd_bootstrap(a):
    from .evaluate import bootstrap
    out = io.new_dir(a.out)
    results = [json.loads((Path(d) / 'scores.json').read_text()) for d in a.scores]
    rows = []
    for r in results:
        for d in ('both', 'IN', 'OUT'):
            rows += bootstrap.intervals(r['result'], r['unit_of'], a.set, r['config_name'], d)
    if a.pairs:
        by = {r['config_name']: r for r in results}
        for spec in a.pairs:
            x, y = spec.split(':')
            rows += bootstrap.paired_difference(by[x]['result'], by[y]['result'], by[x]['unit_of'], a.set, x, y)
    _write_rows(out / 'intervals.csv', rows)
    io.write_json(out / 'run.json', io.run_record('bootstrap', set=a.set, scores=a.scores, resamples=1000, seed=42))
    print(out / 'intervals.csv')


def cmd_select(a):
    from .evaluate import select
    out = io.new_dir(a.out)
    cands = json.loads(Path(a.candidates).read_text())
    chosen, steps = select.select(cands)
    io.write_json(out / 'selection.json', io.run_record('select', setting=a.setting, candidates=cands,
                                                        chosen=chosen, steps=steps))
    print(out / 'selection.json')


def cmd_rq1(a):
    from .evaluate import rq1
    out = io.new_dir(a.out)
    with open(a.table, newline='') as f:
        rows = list(csv.DictReader(f))
    pairs, counts, final = rq1.verdict(rows)
    _write_rows(out / 'rq1.csv', pairs)
    io.write_json(out / 'rq1.json', io.run_record('rq1', table=a.table, table_sha256=io.sha256(a.table),
                                                  counts=counts, verdict=final, pairs=pairs))
    print(out / 'rq1.json')


def _mot_gt(inp, half):
    from .evaluate import groundtruth
    gt = groundtruth.read_gt(Path(inp.media_ref) / 'gt/gt.txt', inp.n_frames)
    start = 0
    if half:
        start, stop = io.mot17_half_range(inp.n_frames, half)
        gt = gt.frame_slice(start, stop)
    return gt, start


def cmd_score_detection(a):
    from .evaluate import detection
    inputs, _ = resolve_inputs(a)
    if not a.mot17:
        raise io.PipelineError('score-detection in package 004 reads MOT17; CCTV full-MOT labels come with A4')
    out = io.new_dir(a.out)
    cache = io.Cache(a.cache)
    rows = []
    for inp in inputs:
        gt, start = _mot_gt(inp, a.half)
        det = cache.load(inp.input_id).per_frame()[start:start + gt.n_frames]
        r = detection.score(det, gt)
        rows.append({'input_id': inp.input_id, **{k: v for k, v in r.items() if k != 'strata'}})
        for s in r['strata']:
            rows.append({'input_id': inp.input_id, 'stratum': s['stratum'], 'value': s['value'],
                         **{k: s[k] for k in ('units', 'tp', 'fp', 'fn', 'precision', 'recall')}})
    _write_rows(out / 'detection.csv', rows)
    io.write_json(out / 'run.json', io.run_record('score-detection', cache=str(a.cache), half=a.half, rows=rows))
    print(out / 'detection.csv')


def cmd_score_tracking(a):
    from .evaluate import tracking
    inputs, _ = resolve_inputs(a)
    if not a.mot17:
        raise io.PipelineError('score-tracking in package 004 reads MOT17; CCTV full-MOT labels come with A4')
    out = io.new_dir(a.out)
    root = out / 'trackeval'
    seqs = []
    for inp in inputs:
        gt, start = _mot_gt(inp, a.half)
        tracking.write_gt(root, 'MOT17', inp.input_id, gt, inp.fps, inp.width, inp.height)
        rows = io.read_mot(Path(a.tracks) / f'{inp.input_id}.txt')
        rows = rows[(rows[:, 0] >= start) & (rows[:, 0] < start + gt.n_frames)]
        rows[:, 0] -= start
        tracking.write_tracker(root, 'MOT17', 'pipeline', inp.input_id, rows)
        seqs.append(inp.input_id)
    tracking.write_seqmap(root, 'MOT17', seqs)
    res = tracking.run(root, 'MOT17', ['pipeline'])['pipeline']
    _write_rows(out / 'tracking.csv', res)
    io.write_json(out / 'run.json', io.run_record('score-tracking', tracks=str(a.tracks), half=a.half, rows=res))
    print(out / 'tracking.csv')


def cmd_score_visible(a):
    from .evaluate import visible
    inputs, _ = resolve_inputs(a)
    if not a.mot17:
        raise io.PipelineError('score-visible in package 004 reads MOT17; CCTV full-MOT labels come with A4')
    out = io.new_dir(a.out)
    rows = []
    for inp in inputs:
        gt, start = _mot_gt(inp, a.half)
        tr = io.read_mot(Path(a.tracks) / f'{inp.input_id}.txt')
        tr = tr[(tr[:, 0] >= start) & (tr[:, 0] < start + gt.n_frames)]
        tr[:, 0] -= start
        r = visible.score(tr, gt)
        rows.append({'input_id': inp.input_id, **{k: v for k, v in r.items() if k != 'strata'}})
        for st in r['strata']:
            rows.append({'input_id': inp.input_id, **st})
    _write_rows(out / 'visible.csv', rows)
    io.write_json(out / 'run.json', io.run_record('score-visible', tracks=str(a.tracks), half=a.half, rows=rows))
    print(out / 'visible.csv')


# ---------------------------------------------------------------------------- package 007

def _work_dir(a, default_name):
    return Path(a.work) if a.work else io.ROOT / 'temp' / 'tuning_work' / default_name


def cmd_tune_trackers(a):
    from . import tuning
    out = tuning.tune_trackers(a.detector, a.out, _work_dir(a, f'{Path(a.out).parent.name}_{Path(a.out).name}'),
                               half=a.half, workers=a.workers, only=a.only, max_frames=a.max_frames,
                               settings_limit=a.settings_limit)
    print(out / 'tracker_choices.json')


def cmd_tune_counters(a):
    from . import tuning
    out = tuning.tune_counters(a.tracker_choices, a.detector, a.out, workers=a.workers, only=a.only,
                               trackers_only=a.trackers)
    print(out / 'config_choices.json')


def cmd_merge_choices(a):
    from . import tuning
    path, sources, digest = tuning.merge_choices(a.stage2)
    print(path, digest)


def cmd_measure_speed(a):
    from . import presets, speed
    _, choices = presets.load_choices(a.choices)
    device = 'cpu' if a.device == 'cpu' else int(a.device)
    out = speed.measure_detector(choices, a.detector, a.out, device, trackers=a.trackers, max_clips=a.max_clips)
    print(out / 'speed.csv')


def cmd_presets(a):
    from . import presets
    out = presets.write_presets(a.choices, a.speed, a.out)
    print(out / 'presets.json')


def cmd_diagnose(a):
    from . import diagnostics
    out = diagnostics.diagnose(a.choices, a.out, stage1_dir=a.stage1, work_dir=a.work, workers=a.workers,
                               sets=tuple(a.sets))
    print(out / 'hash_check.json')


def cmd_freeze_manifest(a):
    from . import freeze
    print(freeze.write_manifest(a.out, a.clips, a.h6, a.ucsd, a.grandcentral))


def cmd_freeze_check(a):
    from . import freeze
    bad = freeze.check_manifest(a.manifest)
    for rel, problem in bad:
        print(f'{problem}: {rel}')
    print('manifest check:', 'pass' if not bad else f'FAIL ({len(bad)} files)')
    sys.exit(1 if bad else 0)


def cmd_final_run_record(a):
    from . import final_run
    print(final_run.write_record(a.manifest, a.go, a.out))


def cmd_final_run(a):
    from . import final_run
    print(final_run.run(a.manifest, out=a.out, record=a.record, rehearsal=a.rehearsal, workers=a.workers))


def cmd_checks(a):
    from . import checks
    sys.exit(checks.main(a.out, gpu=a.gpu))


def main(argv=None):
    p = argparse.ArgumentParser(prog='peoplecount')
    sub = p.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('fuse')
    s.add_argument('--detector', required=True, choices=sorted(config.FUSED))
    s.add_argument('--caches', nargs=2)
    s.add_argument('--only', nargs='*')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_fuse)

    for name, fn in (('track', cmd_track), ('count', cmd_count), ('run', cmd_run)):
        s = sub.add_parser(name)
        s.add_argument('--config', required=True, nargs='+' if name == 'run' else None)
        add_inputs(s)
        s.add_argument('--cache', nargs='*', help='DETECTOR=folder overrides of the canonical caches')
        s.add_argument('--tracks')
        s.add_argument('--lines')
        s.add_argument('--workers', type=int, default=pipeline.default_workers())
        s.add_argument('--check-mode', action='store_true')
        s.add_argument('--out', required=True)
        s.set_defaults(fn=fn)

    s = sub.add_parser('run-video')
    s.add_argument('--config', required=True)
    s.add_argument('--video', required=True)
    s.add_argument('--line', required=True)
    s.add_argument('--set', default='camera1')
    s.add_argument('--device', default='0')
    s.add_argument('--warmup', type=int, default=10)
    s.add_argument('--max-frames', type=int)
    s.add_argument('--final-run-record')
    s.add_argument('--check-mode', action='store_true')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_run_video)

    s = sub.add_parser('score-events')
    s.add_argument('--pred', required=True)
    s.add_argument('--labels')
    add_inputs(s)
    s.add_argument('--lines')
    s.add_argument('--rule', choices=('pm1s', 'ma_chan_2s'), default='pm1s')
    s.add_argument('--set')
    s.add_argument('--allow-validation', action='store_true', help='A10 only')
    s.add_argument('--no-shift', action='store_true', help='score without the Camera 1 shift (DEC-116)')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_score_events)

    s = sub.add_parser('bootstrap')
    s.add_argument('--scores', nargs='+', required=True)
    s.add_argument('--set', required=True)
    s.add_argument('--pairs', nargs='*', help='configA:configB paired differences')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_bootstrap)

    s = sub.add_parser('select')
    s.add_argument('--candidates', required=True)
    s.add_argument('--setting', required=True)
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_select)

    s = sub.add_parser('rq1')
    s.add_argument('--table', required=True)
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_rq1)

    for name, fn in (('score-detection', cmd_score_detection), ('score-tracking', cmd_score_tracking),
                     ('score-visible', cmd_score_visible)):
        s = sub.add_parser(name)
        add_inputs(s)
        s.add_argument('--cache')
        s.add_argument('--tracks')
        s.add_argument('--out', required=True)
        s.set_defaults(fn=fn)

    s = sub.add_parser('tune-trackers', help='A10 stage 1: tracker settings on MOT17 second half (DEC-115)')
    s.add_argument('--detector', required=True, choices=config.DETECTORS)
    s.add_argument('--half', type=int, default=2, choices=(1, 2), help='2 only; 1 is refused (diagnostic)')
    s.add_argument('--workers', type=int, default=pipeline.default_workers())
    s.add_argument('--work', help='TrackEval working folder (default temp/tuning_work/...; git-ignored)')
    s.add_argument('--only', nargs='*', help='smoke: sequences to keep')
    s.add_argument('--max-frames', type=int, help='smoke: first N second-half frames')
    s.add_argument('--settings-limit', type=int, help='smoke: first N grid settings per tracker')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_tune_trackers)

    s = sub.add_parser('tune-counters', help='A10 stage 2: C0-C5 settings on Camera 1 validation (DEC-048/114/116/117)')
    s.add_argument('--tracker-choices', required=True, help='stage-1 folder (or one detector folder)')
    s.add_argument('--detector', required=True, choices=config.DETECTORS)
    s.add_argument('--workers', type=int, default=pipeline.default_workers())
    s.add_argument('--only', nargs='*', help='smoke: validation clip ids to keep')
    s.add_argument('--trackers', nargs='*', choices=config.TRACKERS, help='smoke: pairs to run')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_tune_counters)

    s = sub.add_parser('merge-choices', help='merge the eight stage-2 tables into one (T020)')
    s.add_argument('--stage2', required=True)
    s.set_defaults(fn=cmd_merge_choices)

    s = sub.add_parser('measure-speed', help='A11: speed of one detector\'s five pairs (FR-009)')
    s.add_argument('--choices', required=True, help='configuration choices (file or folder)')
    s.add_argument('--detector', required=True, choices=config.DETECTORS)
    s.add_argument('--device', default='0')
    s.add_argument('--trackers', nargs='*', choices=config.TRACKERS, help='smoke: pairs to run')
    s.add_argument('--max-clips', type=int, help='smoke: first N runtime clips')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_measure_speed)

    s = sub.add_parser('presets', help='A11: Acc, Pareto-knee RT, matched T0/T1/T2 rows and the failsafe ablation (FR-010, FR-011; DEC-117)')
    s.add_argument('--choices', required=True, help='merged configuration choices (240)')
    s.add_argument('--speed', required=True, help='speed folder (40 rows)')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_presets)

    s = sub.add_parser('freeze-manifest', help='package 008: the frozen manifest (US3)')
    s.add_argument('--clips', required=True, help='Camera 2 clips folder (03_DuLieu/private/d02/clips_<stamp>)')
    s.add_argument('--h6', nargs=2, required=True, help='the two full_mot_<stamp> folders (d01, d02)')
    s.add_argument('--ucsd', required=True)
    s.add_argument('--grandcentral', required=True)
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_freeze_manifest)

    s = sub.add_parser('freeze-check', help='package 008: re-hash every file of the manifest')
    s.add_argument('--manifest', required=True)
    s.set_defaults(fn=cmd_freeze_check)

    s = sub.add_parser('final-run-record', help='package 008: the record that opens the frozen tests')
    s.add_argument('--manifest', required=True)
    s.add_argument('--go', required=True, help="the owner's freeze and final-run go, verbatim")
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_final_run_record)

    s = sub.add_parser('final-run', help='package 008: the single final run, or its rehearsal')
    s.add_argument('--manifest', required=True)
    s.add_argument('--record')
    s.add_argument('--rehearsal', action='store_true')
    s.add_argument('--out', help='rehearsal output folder (the final run writes beside its record)')
    s.add_argument('--workers', type=int, default=pipeline.default_workers())
    s.set_defaults(fn=cmd_final_run)

    s = sub.add_parser('diagnose', help='A10 diagnostics that choose nothing (FR-012-FR-015)')
    s.add_argument('--choices', required=True, help='stage-2 folder with the merged config_choices.json')
    s.add_argument('--stage1', help='stage-1 folder, included in the hash check')
    s.add_argument('--sets', nargs='+', default=['mot17', 'mot20'], choices=('mot17', 'mot20'))
    s.add_argument('--workers', type=int, default=pipeline.default_workers())
    s.add_argument('--work', help='TrackEval working folder (default temp/tuning_work/...; git-ignored)')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_diagnose)

    s = sub.add_parser('checks')
    s.add_argument('--gpu', action='store_true')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_checks)

    a = p.parse_args(argv)
    try:
        a.fn(a)
    except (io.PipelineError, config.ConfigError) as e:
        print(f'refused: {e}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
