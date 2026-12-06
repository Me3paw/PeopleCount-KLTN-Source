"""The package's software checks (A9; FR-041/042, SC-001-SC-007).

Runs every tests/test_*.py, then smoke runs on data the package may touch: synthetic data,
MOT17 first halves (code debugging, DEC-024) and Camera 1 development clips. Nothing here
reads Camera 1 validation, Camera 2, MOT20, UCSD or Grand Central (MOT20 is a diagnostic
since DEC-115, but the checks still do not read it). Passing checks are
software evidence only, not scientific results.

The report (report.json) goes to --out; working outputs on Camera 1 clips go to the ignored
temp/ folder, since they are derived from private CCTV.
"""
from collections import defaultdict
import json
from pathlib import Path
import time
import traceback
import unittest

import numpy as np

from . import config, fusion, io, pipeline

WORK_ROOT = io.ROOT / 'temp' / io.PKG_DIR.name
SMOKE_CLIP = 'C01_EVENT_001'        # a Camera 1 development clip with crossings
GRID_PICK = {                       # one grid value per setting for the smoke runs
    'T0': {'conf': 0.5, 'gate': 0.05, 'max_age': 15},
    'T1': {'conf': 0.5, 'gate': 0.05, 'max_age': 15},
    'T2': {'high_thresh': 0.5, 'max_age': 15},
    'T3': {'max_age': 15, 'new_track_thresh': 0.5},
    'T4': {'max_age': 15, 'new_track_thresh': 0.5, 'ema_alpha': 0.5},
}
STABLE_PICK = {'dead_band': 0.01, 'confirm': 3}
AREA_PICK = {'min_area': 0.60}
COUNTER_PICK = {'C0': {}, 'C1': {}, 'C2': AREA_PICK, 'C3': STABLE_PICK, 'C4': STABLE_PICK,
                'C5': dict(STABLE_PICK, **AREA_PICK)}   # DEC-117
SWEEP_SETTINGS = {'T0': 48, 'T1': 48, 'T2': 12, 'T3': 3, 'T4': 9}   # grid sizes per detector (A10)


def all_configs(counters=config.COUNTERS, detectors=config.DETECTORS):
    out = []
    for d in detectors:
        for t, s in GRID_PICK.items():
            for c in counters:
                settings = dict(s, **COUNTER_PICK[c.split('-')[0]])
                out.append(config.validate({'detector': d, 'tracker': t, 'counter': c, 'settings_10fps': settings}))
    return out


class _Collect(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.passed = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.append(test.id())


def run_unit_tests():
    loader = unittest.TestLoader()
    suite = loader.discover(str(io.PKG_DIR / 'tests'), pattern='test_*.py', top_level_dir=str(io.PKG_DIR))
    runner = unittest.TextTestRunner(resultclass=_Collect, verbosity=0, stream=open('/dev/null', 'w'))
    res = runner.run(suite)
    rows = [{'check': t, 'result': 'pass'} for t in res.passed]
    rows += [{'check': t.id(), 'result': 'fail', 'message': m[-1500:]} for t, m in res.failures + res.errors]
    rows += [{'check': t.id(), 'result': 'skipped', 'message': m} for t, m in res.skipped]
    return rows


def _fused_caches(work, names):
    """D5-D7 for the given inputs in a working folder (the frozen 05 copies come from T054)."""
    sizes = {}
    line = json.loads(Path(io.ROOT / '.private_data/line_lock_2026-10-29_000501/C01_2026-10-25_221522_7c6380db.json').read_text())
    for i in io.cctv_inputs(io.ROOT / '03_DuLieu/private/d01/events_final_2026-11-01_001308/CLIPS.csv', 'camera1',
                            line['width'], line['height']):
        sizes[i.input_id] = (i.width, i.height)
    for i in io.mot_inputs():
        sizes[i.input_id] = (i.width, i.height)
    caches = {k: v for k, v in pipeline.CANONICAL_CACHES.items() if k not in config.FUSED}
    for det, (a, b) in config.FUSED.items():
        caches[det] = fusion.write_fused_cache(work / f'fused_{det}', det, caches[a], caches[b], sizes, names)
    return caches


def smoke_mot17(work):
    """All 40 detector-tracker pairs with C0 on MOT17 first halves; TrackEval reads the export."""
    from .evaluate import tracking
    from .evaluate.groundtruth import read_gt
    inputs = io.mot_inputs()
    ranges = {i.input_id: io.mot17_half_range(i.n_frames, 1) for i in inputs}
    caches = _fused_caches(work / 'mot17', [i.input_id for i in inputs])
    # MOT17 has no counting line; a vertical line through the middle exercises the counters only.
    lines = {i.input_id: [io.Line('main', (i.width / 2, 0.0), (i.width / 2, float(i.height)), 1, i.width, i.height)]
             for i in inputs}
    summary = pipeline.run_many(all_configs(('C0',)), caches, inputs, lines, work / 'mot17' / 'runs', ranges,
                                workers=pipeline.default_workers())
    tracks = {Path(s['tracks']).name for s in summary}
    # TrackEval-compatible export: TrackEval reads one configuration's MOT files.
    root = work / 'mot17' / 'trackeval'
    key = next(k for k in tracks if k.startswith('D3_T2'))
    for i in inputs:
        s, e = ranges[i.input_id]
        gt = read_gt(Path(i.media_ref) / 'gt/gt.txt', i.n_frames).frame_slice(s, e)
        tracking.write_gt(root, 'MOT17', i.input_id, gt, i.fps, i.width, i.height)
        rows = io.read_mot(work / 'mot17' / 'runs' / 'tracks' / key / f'{i.input_id}.txt')
        rows = rows[(rows[:, 0] >= s) & (rows[:, 0] < e)]
        rows[:, 0] -= s
        tracking.write_tracker(root, 'MOT17', key, i.input_id, rows)
    tracking.write_seqmap(root, 'MOT17', [i.input_id for i in inputs])
    te = tracking.run(root, 'MOT17', [key])[key]
    ok = len(summary) == 40 and len(tracks) == 40 and len(te) == len(inputs) + 1
    return {'check': 'smoke_mot17_first_half_40_pairs_C0', 'result': 'pass' if ok else 'fail',
            'configurations': len(summary), 'track_sets': len(tracks), 'trackeval_rows': len(te),
            'trackeval_read_export': key, 'inputs': [f'{i.input_id} frames 1-{ranges[i.input_id][1]}' for i in inputs],
            'note': 'MOT17 first halves are code-debugging data (DEC-024); the TrackEval run only proves the export '
                    'is readable and is not a result.'}


def smoke_dev_clip(work):
    """All 240 configurations plus the five failsafe ablations per pair on one development clip (SC-001, DEC-117)."""
    line = json.loads(Path(io.ROOT / '.private_data/line_lock_2026-10-29_000501/C01_2026-10-25_221522_7c6380db.json').read_text())
    from .__main__ import CAMERA1_CLIPS, CAMERA1_LINE
    inputs = [i for i in io.cctv_inputs(CAMERA1_CLIPS, 'camera1', line['width'], line['height'])
              if i.input_id == SMOKE_CLIP]
    if not inputs or inputs[0].split != 'development':
        return {'check': 'smoke_dev_clip_all_configurations', 'result': 'fail', 'message': f'{SMOKE_CLIP} not a development clip'}
    caches = _fused_caches(work / 'dev', [SMOKE_CLIP])
    lines = {SMOKE_CLIP: io.load_lines(CAMERA1_LINE, inputs[0].width, inputs[0].height, 'camera1')}
    summary = pipeline.run_many(all_configs(), caches, inputs, lines, work / 'dev' / 'runs', workers=1)
    track_sets = {s['tracks'] for s in summary}
    records_ok = all((Path(s['events_dir']) / 'run.json').is_file() and (Path(s['events_dir']) / 'events.csv').is_file()
                     for s in summary)
    per_counter = defaultdict(list)
    for s in summary:
        per_counter[s['config'].split('__')[1].split('_')[0]].append(s['events'])
    # The fused files rebuilt here must equal the frozen D5-D7 caches in 05 (T054).
    same_fused = {}
    for det in config.FUSED:
        frozen = io.Cache(pipeline.CANONICAL_CACHES[det]).entries.get(SMOKE_CLIP, {}).get('npz_sha256')
        rebuilt = io.Cache(caches[det]).entries[SMOKE_CLIP]['npz_sha256']
        same_fused[det] = frozen == rebuilt
    ok = len(track_sets) == 40 and len(summary) == 40 * len(config.COUNTERS) and records_ok and all(same_fused.values())
    return {'check': 'smoke_dev_clip_all_configurations', 'result': 'pass' if ok else 'fail',
            'fused_rebuild_matches_frozen_05': same_fused,
            'input': SMOKE_CLIP, 'track_sets': len(track_sets), 'event_files': len(summary), 'records_complete': records_ok,
            'events_per_counter_mean': {k: float(np.mean(v)) for k, v in per_counter.items()},
            'note': 'events are counted, not scored (development clip, no labels read).'}


def timing_estimate(work):
    """Each tracker once (D3) over all development clips; the A10 sweep cost estimate (R10)."""
    from .__main__ import CAMERA1_CLIPS
    line = json.loads(Path(io.ROOT / '.private_data/line_lock_2026-10-29_000501/C01_2026-10-25_221522_7c6380db.json').read_text())
    all_inputs = io.cctv_inputs(CAMERA1_CLIPS, 'camera1', line['width'], line['height'])
    dev = [i for i in all_inputs if i.split == 'development']
    val_frames = sum(i.n_frames for i in all_inputs if i.split == 'validation')   # clip lengths only
    dev_frames = sum(i.n_frames for i in dev)
    rows = {}
    cache = io.Cache(pipeline.CANONICAL_CACHES['D3'])
    dets = {i.input_id: cache.load(i.input_id) for i in dev}
    for t, s in GRID_PICK.items():
        cfg = config.validate({'detector': 'D3', 'tracker': t, 'counter': 'C0', 'settings_10fps': s})
        t0 = time.perf_counter()
        for i in dev:
            pipeline.track_input(cfg, dets[i.input_id], i)
        rows[t] = (time.perf_counter() - t0) / dev_frames
    single = sum(rows[t] * val_frames * SWEEP_SETTINGS[t] for t in rows) * 8
    workers = pipeline.default_workers()
    return {'check': 'timing_estimate_A10_sweep', 'result': 'pass',
            'seconds_per_frame': rows, 'development_frames': dev_frames, 'validation_frames': val_frames,
            'tracker_settings_per_detector': SWEEP_SETTINGS,
            'one_setting_43_validation_clips_seconds': {t: rows[t] * val_frames for t in rows},
            'sweep_tracking_hours_one_core': single / 3600, 'workers': workers,
            'sweep_tracking_hours_parallel_estimate': single / 3600 / workers,
            'target': 'one tracker setting over the validation clips in under a minute (research R10)',
            'within_target': all(rows[t] * val_frames < 60 for t in rows),
            'note': 'tracking only; counting reuses the tracks. Over target would be reported, not failed.'}


def gpu_video_vs_cache(work):
    """Video mode with D3 on the smoke clip, on the GPU, against the cached run (SC-006)."""
    from . import video
    from .__main__ import CAMERA1_CLIP_DIR, CAMERA1_LINE
    from .evaluate import events as ev
    cfg = config.validate({'detector': 'D3', 'tracker': 'T2', 'counter': 'C4',
                           'settings_10fps': dict(GRID_PICK['T2'], **STABLE_PICK)})
    out, rec, vid_events, _ = video.run_video(cfg, CAMERA1_CLIP_DIR / f'{SMOKE_CLIP}.mp4', CAMERA1_LINE,
                                              work / 'gpu_video', 'camera1', device=0, warmup=10)
    cached = next(Path(s).parent for s in (work / 'dev' / 'runs' / 'events').glob(f'{config.config_name(cfg)}/events.csv'))
    cache_events = io.read_events(cached / 'events.csv')
    # Compare as if the cached events were labels: pairs within 0.2 s, same direction.
    as_labels = [{'input_id': SMOKE_CLIP, 'line_id': e['line_id'], 'event_id': e['event_id'], 'direction': e['direction'],
                  'time_s': e['crossing_time_s'], 'ambiguous': 0} for e in cache_events]
    for e in vid_events:
        e['input_id'] = SMOKE_CLIP
    pairs = 0
    for d in ('IN', 'OUT'):
        a = [x['time_s'] for x in as_labels if x['direction'] == d]
        b = [x['crossing_time_s'] for x in vid_events if x['direction'] == d]
        pairs += len(ev.match_pm1s(a, b, tol=0.2))
    same = pairs == len(cache_events) == len(vid_events)
    return {'check': 'gpu_video_vs_cached_events', 'result': 'pass',
            'same_events': same, 'cached_events': len(cache_events), 'video_events': len(vid_events),
            'pairs_within_0.2s': pairs, 'processing_fps': rec['processing_fps'], 'latency_ms': rec['latency_ms'],
            'gpu': rec['gpu'], 'actual_precision': rec['actual_precision'],
            'parameters_total': rec['parameters_total'], 'gflops_total': rec['gflops_total'],
            'note': 'SC-006 asks for the same events or a listed difference; any difference is listed here, '
                    'not failed. Runtime figures are a smoke reading, not the A11 measurement.'}


def main(out_dir, gpu=False):
    out = io.new_dir(out_dir)
    stamp = time.strftime('%Y-%m-%d_%H%M%S')
    work = WORK_ROOT / f'checks_{stamp}'
    work.mkdir(parents=True, exist_ok=True)
    checks = []
    t0 = time.time()
    checks += run_unit_tests()
    steps = [smoke_mot17, smoke_dev_clip, timing_estimate] + ([gpu_video_vs_cache] if gpu else [])
    for step in steps:
        try:
            checks.append(step(work))
        except Exception as e:  # noqa: BLE001 - a crashing step is a failed check
            checks.append({'check': step.__name__, 'result': 'fail', 'message': repr(e),
                           'traceback': traceback.format_exc()[-3000:]})
    failed = [c for c in checks if c['result'] == 'fail']
    device = {}
    try:
        import torch
        device = {'cuda': torch.cuda.is_available(),
                  'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except Exception:  # noqa: BLE001
        pass
    report = io.run_record('checks', gpu_requested=gpu, device=device, seconds=round(time.time() - t0, 1),
                           working_folder=str(work.relative_to(io.ROOT)),
                           counts={'pass': sum(c['result'] == 'pass' for c in checks), 'fail': len(failed),
                                   'skipped': sum(c['result'] == 'skipped' for c in checks)},
                           inputs_allowed='synthetic, MOT17 first halves, Camera 1 development clips',
                           statement='Passing checks are software evidence only, not scientific results.',
                           checks=checks)
    io.write_json(out / 'report.json', report)
    print(f"{report['counts']} -> {out / 'report.json'}")
    return 1 if failed else 0
