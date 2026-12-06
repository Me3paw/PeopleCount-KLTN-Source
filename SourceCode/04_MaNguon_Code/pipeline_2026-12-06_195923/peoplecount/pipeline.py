"""Run configurations on cached boxes: track once per tracker setting, count per counter.

Tracks of one detector-tracker setting are shared by C0-C5 and the failsafe ablations (FR-028 of the
tasks), so a sweep never re-tracks for a counter change.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np

from . import config, counters, io, timebase, trackers

FROZEN_CACHE_ROOT = io.ROOT / '05_KetQuaThucNghiem'
CANONICAL_CACHES = {   # DEC-107/108: canonical frozen folders in 05
    'D0': FROZEN_CACHE_ROOT / 'd0_2026-11-02_005524/cache',
    'D1': FROZEN_CACHE_ROOT / 'd1_2026-11-02_005524/cache',
    'D2': FROZEN_CACHE_ROOT / 'd2_2026-11-02_174122/cache',
    'D3': FROZEN_CACHE_ROOT / 'd3_2026-11-02_174122/cache',
    'D4': FROZEN_CACHE_ROOT / 'd4_2026-11-02_174122/cache',
    # D5-D7 fused by this package (T054, DEC-111); no model of their own.
    'D5': FROZEN_CACHE_ROOT / 'd5_2026-11-03_023418/cache',
    'D6': FROZEN_CACHE_ROOT / 'd6_2026-11-03_023418/cache',
    'D7': FROZEN_CACHE_ROOT / 'd7_2026-11-03_023418/cache',
}


# MOT20 caches (package 007, T031): a diagnostic only (DEC-115). D0-D4 from the frozen model.pt
# files with the A2 settings; D5-D7 fused from them by this package.
MOT20_CACHES = {d: FROZEN_CACHE_ROOT / f'{d.lower()}_mot20_2026-11-03_172515/cache' for d in ('D0', 'D1', 'D2', 'D3', 'D4')}
MOT20_CACHES.update({d: FROZEN_CACHE_ROOT / f'{d.lower()}_mot20_2026-11-03_174019/cache' for d in ('D5', 'D6', 'D7')})


def cache_for(detector, set_name):
    """The frozen cache of one detector for one set: MOT20 has its own, the rest share one."""
    if set_name == 'mot20':
        path = MOT20_CACHES.get(detector)
        if path is None:
            raise io.PipelineError(f'no MOT20 cache for {detector} yet (package 007, T031)')
        return path
    if detector not in CANONICAL_CACHES:
        raise io.PipelineError(f'unknown detector {detector}')
    return CANONICAL_CACHES[detector]


def cache_detector(cache):
    return cache.settings.get('detector')


def track_input(cfg, det, inp, frame_range=None):
    """Track one input. Returns rows, end frames, info and the converted settings."""
    conv = timebase.convert(config.tracker_part(cfg), inp.fps)
    per_frame = det.per_frame()
    offset = 0
    if frame_range is not None:
        offset, stop = frame_range
        per_frame = per_frame[offset:stop]
    rows, ends, info = trackers.run(cfg['tracker'], per_frame, conv, inp.width, inp.height)
    if offset:
        rows[:, 0] += offset
        ends = {k: v + offset for k, v in ends.items()}
    return io.round_tracks(rows), ends, info, conv


def count_input(cfg, rows, ends, lines, inp):
    conv = timebase.convert(config.counter_part(cfg), inp.fps)
    events = counters.count(rows, lines, inp.fps, cfg['counter'], conv, image_height=inp.height,
                            end_frames=ends, input_id=inp.input_id)
    return events, conv


def _track_job(args):
    cfg, cache_dir, inp, frame_range, out_dir = args
    det = io.Cache(cache_dir).load(inp.input_id)
    if det.n_frames != inp.n_frames:
        raise io.PipelineError(f'{inp.input_id}: cache has {det.n_frames} frames, inputs table {inp.n_frames}')
    t0 = time.perf_counter()
    rows, ends, info, conv = track_input(cfg, det, inp, frame_range)
    seconds = time.perf_counter() - t0
    base = 1 if inp.set in io.MOT_SETS else 0
    io.write_mot(Path(out_dir) / f'{inp.input_id}.txt', rows, frame_base=1)
    io.write_json(Path(out_dir) / f'{inp.input_id}.ends.json', {str(k): int(v) for k, v in ends.items()})
    return inp.input_id, {'tracker_info': info, 'settings_converted': conv, 'fps': inp.fps,
                          'frames': inp.n_frames, 'frame_range': frame_range, 'cache_frame_base': base,
                          'cache_npz_sha256': det.source.get('npz_sha256'), 'seconds': round(seconds, 4),
                          'tracks': int(len(np.unique(rows[:, 1]))) if len(rows) else 0}


def track(cfg, cache_dir, inputs, out_dir, frame_ranges=None, workers=None, final_run_record=None,
          check_mode=False):
    """Track every input with one configuration's tracker part; writes MOT files and a record."""
    cache = io.Cache(cache_dir)
    guard = io.check_not_frozen([i.set for i in inputs] + [cache.entries.get(i.input_id, {}).get('set', '')
                                                           for i in inputs],
                                [cache_dir] + [i.media_ref for i in inputs], final_run_record)
    if cache_detector(cache) and cache_detector(cache) != cfg['detector']:
        raise io.PipelineError(f"cache {cache_dir} holds {cache_detector(cache)}, configuration says {cfg['detector']}")
    out = io.new_dir(out_dir)
    jobs = [(cfg, str(cache_dir), i, (frame_ranges or {}).get(i.input_id), str(out)) for i in inputs]
    results = {}
    if workers and workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for name, res in ex.map(_track_job, jobs):
                results[name] = res
    else:
        for job in jobs:
            name, res = _track_job(job)
            results[name] = res
    rec = io.run_record('track', configuration=cfg, tracker_key=config.tracker_key(cfg),
                        cache=str(cache_dir), cache_settings_sha256=_maybe_sha(Path(cache_dir) / 'settings.json'),
                        cache_manifest_sha256=io.sha256(Path(cache_dir) / 'manifest.jsonl'),
                        inputs=results, frozen_guard=guard, check_mode=check_mode,
                        device='cpu (cached boxes; no detector runs)')
    io.write_json(out / 'run.json', rec)
    return out, rec


def count(cfg, tracks_dir, lines_by_input, inputs, out_dir):
    """Count events on saved tracks for one configuration's counter part."""
    tracks_dir = Path(tracks_dir)
    out = io.new_dir(out_dir)
    all_events, per_input = [], {}
    for inp in inputs:
        rows = io.read_mot(tracks_dir / f'{inp.input_id}.txt', frame_base=1)
        ends = {int(k): v for k, v in json.loads((tracks_dir / f'{inp.input_id}.ends.json').read_text()).items()}
        lines = lines_by_input[inp.input_id]
        events, conv = count_input(cfg, rows, ends, lines, inp)
        all_events.extend(events)
        per_input[inp.input_id] = {'events': len(events), 'settings_converted': conv,
                                   'lines': [{'line_id': l.line_id, 'path': l.path, 'sha256': l.sha256,
                                              'a': l.a, 'b': l.b, 'in_side_sign': l.in_side_sign}
                                             for l in lines]}
    io.write_events(out / 'events.csv', all_events)
    track_rec = json.loads((tracks_dir / 'run.json').read_text()) if (tracks_dir / 'run.json').is_file() else {}
    rec = io.run_record('count', configuration=cfg, config_name=config.config_name(cfg),
                        tracks=str(tracks_dir), tracks_run_sha256=_maybe_sha(tracks_dir / 'run.json'),
                        **_counter_record(cfg), inputs=per_input,
                        tracker_record_code_sha256=track_rec.get('code_sha256'))
    io.write_json(out / 'run.json', rec)
    return out, all_events


def _counter_record(cfg):
    """Family, box check and failsafe of a configuration's counter, for its run record (DEC-117)."""
    base = cfg['counter'].split('-')[0]
    if base == 'C0':
        return {'family': 'simple', 'box_check': False, 'box_rule': None, 'failsafe': False}
    family, box = counters.SPEC[base]
    rule = {'corners': f'{counters.MIN_CORNERS} corners',
            'area': f"area {cfg['settings_10fps'].get('min_area')}"}.get(box)
    return {'family': family, 'box_check': box is not None, 'box_rule': rule,
            'failsafe': not cfg['counter'].endswith('-nofailsafe')}


def run_many(cfgs, cache_for, inputs, lines_by_input, out_dir, frame_ranges=None, workers=None,
             final_run_record=None, check_mode=False):
    """Run several configurations: one tracking pass per distinct tracker setting.

    cache_for: {detector: cache folder}. Output: out/tracks/<tracker_key>/ and
    out/events/<config_name>/.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done = {}
    summary = []
    for cfg in cfgs:
        key = config.tracker_key(cfg)
        if key not in done:
            tdir, rec = track(cfg, cache_for[cfg['detector']], inputs, out / 'tracks' / key, frame_ranges,
                              workers, final_run_record, check_mode)
            done[key] = (tdir, rec)
        tdir, trec = done[key]
        edir, events = count(cfg, tdir, lines_by_input, inputs, out / 'events' / config.config_name(cfg))
        summary.append({'config': config.config_name(cfg), 'tracks': str(tdir), 'events_dir': str(edir),
                        'events': len(events),
                        'tracking_seconds': round(sum(v['seconds'] for v in trec['inputs'].values()), 3)})
    return summary


def _maybe_sha(path):
    path = Path(path)
    return io.sha256(path) if path.is_file() else None


def default_workers():
    return max(1, min(16, (os.cpu_count() or 2) - 2))
