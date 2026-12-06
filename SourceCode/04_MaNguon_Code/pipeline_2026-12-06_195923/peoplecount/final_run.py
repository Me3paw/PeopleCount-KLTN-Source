"""The single final run and its rehearsal (specs/008-freeze-final-run, US4; FR-009-FR-013).

final run: needs the frozen manifest and a final-run record ("final_run": true, the manifest's
hash and the owner's go). It checks the manifest, caches D0-D4 on Camera 2, UCSD and Grand
Central with the frozen checkpoints, fuses D5-D7, tracks the 40 detector-tracker pairs once per
set with their stage-1 settings, counts the 240 configurations, and scores:
- Camera 2: +-1 s unshifted (headline) and +0.45 s (DEC-118 sensitivity row);
- UCSD: +-1 s and Ma and Chan's 2 s; Grand Central: 2 s (headline) and +-1 s; no shift;
- the ambiguous sensitivity row; the failsafe ablation of RT and Acc (DEC-117);
- detection, tracking (TrackEval) and visible count on the H6 Camera 2 clips;
- the RQ1 verdict (24 of 48 pairs, 2 of 3 sets).
rehearsal: the same steps on Camera 1 validation, without a record, with the existing caches
and the Camera 1 shift; it must reproduce the 240 stage-2 scores exactly (FR-010).

Each step is recorded in STATUS.json with its outputs' hashes; a stopped run resumes the missing
steps only, under the same record, manifest and code; a finished run refuses to run again.
Tracks stay local (git-ignored) with their hashes in records/ (owner, 4 Nov 2026).
"""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

from . import config, freeze, fusion, io, pipeline, tuning
from .evaluate import detection, events as ev, groundtruth, rq1, tracking, visible

SETS = ('camera2', 'ucsd', 'grandcentral')
SINGLES = ('D0', 'D1', 'D2', 'D3', 'D4')
CAMERA2_SENSITIVITY_SHIFT = 0.45          # DEC-118, Camera 1's DEC-116 value
CAMERA1_H6 = 'C01_EVENT_029'              # CVAT task 68, validation scoring only


# ---------------------------------------------------------------------------- set definitions

def scoring_rules(set_name):
    """(rule, shift label, shift flag, explicit shift) per set; the first row is the headline."""
    if set_name == 'camera1':
        return [('pm1s', 'shift_0.45', True, None), ('pm1s', 'unshifted', False, None)]
    if set_name == 'camera2':
        return [('pm1s', 'unshifted', False, None),
                ('pm1s', 'sensitivity_0.45', True, CAMERA2_SENSITIVITY_SHIFT)]
    if set_name == 'ucsd':
        return [('ma_chan_2s', 'unshifted', False, None), ('pm1s', 'unshifted', False, None)]
    if set_name == 'grandcentral':
        return [('ma_chan_2s', 'unshifted', False, None), ('pm1s', 'unshifted', False, None)]
    raise io.PipelineError(f'no scoring rules for {set_name}')


def set_data(set_name, manifest):
    """inputs, lines per input, labels, H6 clips {input_id: gt path} for one set."""
    ins = manifest['inputs']
    if set_name == 'camera1':
        inputs = io.camera1_inputs('validation')
        lines = {i.input_id: io.load_lines(io.CAMERA1_LINE, i.width, i.height, 'camera1') for i in inputs}
        labels = io.cctv_label_events(io.CAMERA1_EVENTS)
        h6 = {CAMERA1_H6: _h6_path(ins['h6_gt'], CAMERA1_H6)}
    elif set_name == 'camera2':
        inputs = io.camera2_inputs(io.ROOT / ins['camera2_clips'])
        lines = {i.input_id: io.load_lines(io.CAMERA2_LINE, i.width, i.height, 'camera2') for i in inputs}
        labels = io.camera2_label_events()
        h6 = {c: _h6_path(ins['h6_gt'], c) for c in ('C02_PROPOSAL_002', 'C02_PROPOSAL_008', 'C02_PROPOSAL_041')}
    else:
        folder = io.ROOT / ins[set_name]
        inputs = io.read_inputs(folder / 'inputs.csv')
        lines = {i.input_id: io.load_lines(folder / 'lines.json', i.width, i.height, set_name) for i in inputs}
        labels = io.read_label_events(folder / 'labels.csv')
        h6 = {}
    return inputs, lines, labels, h6


def _h6_path(dirs, clip):
    for d in dirs:
        p = io.ROOT / d / clip / 'gt' / 'gt.txt'
        if p.is_file():
            return p
    raise io.PipelineError(f'no H6 ground truth for {clip}')


# ---------------------------------------------------------------------------- status

class Status:
    def __init__(self, out, identity):
        self.path = Path(out) / 'STATUS.json'
        if self.path.is_file():
            self.data = json.loads(self.path.read_text())
            if self.data['identity'] != identity:
                raise io.PipelineError('this folder belongs to another record, manifest or code; refusing to resume')
            if self.data.get('state') == 'done':
                raise io.PipelineError('this final run is finished; the tests are run once (FR-012)')
        else:
            self.data = {'identity': identity, 'state': 'running', 'steps': {}}
        self.save()

    def done(self, step):
        return self.data['steps'].get(step, {}).get('state') == 'done'

    def mark(self, step, **info):
        self.data['steps'][step] = {'state': 'done', 'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), **info}
        self.save()

    def finish(self):
        self.data['state'] = 'done'
        self.save()

    def save(self):
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data, indent=1, sort_keys=True) + '\n')
        tmp.replace(self.path)


# ---------------------------------------------------------------------------- steps

def make_caches(set_name, inputs, out, record, status, log):
    """D0-D4 on the GPU with the frozen checkpoints, then D5-D7 by WBF; returns {detector: folder}."""
    root = Path(out) / 'caches' / set_name
    tool = io.PKG_DIR / 'tools' / 'detector_cache.py'
    args = {'camera2': ['--clips-dir', str(io.ROOT / json.loads((Path(out) / 'manifest_used.json').read_text())
                                          ['inputs']['camera2_clips'])]}
    for d in SINGLES:
        step = f'cache_{set_name}_{d}'
        if status.done(step):
            continue
        extra = args.get(set_name) or ['--inputs', str(io.ROOT / json.loads((Path(out) / 'manifest_used.json')
                                                                           .read_text())['inputs'][set_name] / 'inputs.csv')]
        cmd = [sys.executable, str(tool), '--set', set_name, '--detectors', d, '--final-run-record', str(record),
               '--out', str(root)] + extra
        log(f'{step}: caching')
        subprocess.run(cmd, check=True, env={**_env()})
        man = root / d / 'manifest.jsonl'
        status.mark(step, manifest_sha256=io.sha256(man), inputs=len(man.read_text().splitlines()))
    sizes = {i.input_id: (i.width, i.height) for i in inputs}
    for d, (a, b) in config.FUSED.items():
        step = f'cache_{set_name}_{d}'
        if status.done(step):
            continue
        target = root / d
        if target.exists():
            import shutil
            shutil.rmtree(target)                  # an unfinished fusion from a stopped run
        fusion.write_fused_cache(target, d, root / a, root / b, sizes)
        status.mark(step, manifest_sha256=io.sha256(target / 'manifest.jsonl'))
    return {d: root / d for d in config.DETECTORS}


def _env():
    import os
    env = dict(os.environ)
    env['PYTHONPATH'] = str(io.PKG_DIR)
    return env


def stage1_settings(detector, tracker):
    p = freeze.STAGE1 / detector / 'tracker_choices.json'
    return json.loads(p.read_text())[f'{detector}_{tracker}']['settings_10fps']


def stage2_choices():
    return json.loads((freeze.STAGE2 / 'config_choices.json').read_text())


def make_tracks(set_name, inputs, caches, out, record, status, workers, log):
    """The 40 detector-tracker pairs once per set with their frozen stage-1 settings."""
    root = Path(out) / 'tracks' / set_name
    jobs = []
    for d in config.DETECTORS:
        for t in config.TRACKERS:
            step = f'tracks_{set_name}_{d}_{t}'
            if status.done(step):
                continue
            cfg = tuning.full_cfg(d, t, stage1_settings(d, t), 'C0', {})
            jobs.append((step, cfg, str(caches[d]), inputs, str(root / f'{d}_{t}'), str(record) if record else None))
    if not jobs:
        return root
    many = len(inputs) > 1
    if many:                                     # parallel over clips inside each pair
        for job in jobs:
            _track_job(job, workers)
            _mark_tracks(status, job)
            log(f'{job[0]} done')
    else:                                        # one input per set: parallel over pairs
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for job in ex.map(_track_job_single, jobs):
                _mark_tracks(status, job)
                log(f'{job[0]} done')
    return root


def _track_job(job, workers):
    step, cfg, cache, inputs, target, record = job
    if Path(target).exists():
        import shutil
        shutil.rmtree(target)                    # an unfinished pair from a stopped run
    pipeline.track(cfg, cache, inputs, target, workers=workers, final_run_record=record)
    return job


def _track_job_single(job):
    return _track_job(job, 1)


def _mark_tracks(status, job):
    step, _, _, inputs, target, _ = job
    hashes = {p.name: io.sha256(p) for p in sorted(Path(target).iterdir()) if p.is_file()}
    status.mark(step, files=hashes)


def _count_score_job(args):
    """Count every chosen configuration of one pair and score it by every rule of the set."""
    (set_name, d, t, tdir, inputs, lines, labels, choices, out, ablate) = args
    tracks = tuning.load_tracks(tdir, inputs)
    rows, summary = [], []
    names = [f'{d}_{t}_{c}' for c in config.MAIN_COUNTERS]
    runs = [(n, choices[n]['configuration'], False) for n in names]
    runs += [(f'{n}-nofailsafe', dict(choices[n]['configuration'], counter=choices[n]['configuration']['counter']
                                      + '-nofailsafe'), True) for n in names if n in ablate]
    for name, cfg, is_ablation in runs:
        cfg = config.validate(cfg)
        evs = tuning._count_all(cfg, tracks, lines, inputs)
        edir = Path(out) / 'events' / set_name / name
        edir.mkdir(parents=True, exist_ok=True)
        io.write_events(edir / 'events.csv', evs)
        for rule, label, shift, value in scoring_rules(set_name):
            for amb in (False, True):
                res = ev.score(evs, labels, inputs, lines, rule, ambiguous_as_normal=amb, shift=shift, shift_value=value)
                for r in ev.table(res, name, set_name):
                    rows.append(dict(r, shift_label=label, ablation=is_ablation, detector=d, tracker=t,
                                     counter=cfg['counter'].split('-')[0]))
                if not amb:
                    pooled = ev.summarise(res['units'], 'pooled')
                    s = {'config': name, 'set': set_name, 'rule': rule, 'shift_label': label, 'ablation': is_ablation,
                         'detector': d, 'tracker': t, 'counter': cfg['counter'].split('-')[0],
                         **{k: pooled[k] for k in ('tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'mae', 'rmse', 'wape',
                                                   'true_count', 'pred_count')}}
                    for direction in ('IN', 'OUT'):
                        p = ev.summarise([u for u in res['units'] if u['direction'] == direction], 'pooled')
                        s[f'f1_{direction.lower()}'] = p['f1']
                    s['f1_avg'] = ev.mean_line_direction_f1(res)
                    summary.append(s)
    return rows, summary


def count_and_score(set_name, inputs, lines, labels, out, status, workers, log, ablate):
    step = f'score_{set_name}'
    sdir = Path(out) / 'scores'
    sdir.mkdir(parents=True, exist_ok=True)
    if status.done(step):
        return _read_csv(sdir / f'summary_{set_name}.csv')
    choices = stage2_choices()
    tdir = Path(out) / 'tracks' / set_name
    jobs = [(set_name, d, t, str(tdir / f'{d}_{t}'), inputs, lines, labels, choices, str(out), ablate)
            for d in config.DETECTORS for t in config.TRACKERS]
    rows, summary = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, s in ex.map(_count_score_job, jobs):
            rows += r
            summary += s
    _write_csv(sdir / f'events_{set_name}.csv', rows)
    _write_csv(sdir / f'summary_{set_name}.csv', summary)
    status.mark(step, events=io.sha256(sdir / f'events_{set_name}.csv'), summary=io.sha256(sdir / f'summary_{set_name}.csv'),
                configurations=len({s['config'] for s in summary if not s['ablation']}))
    log(f'{step}: {len(summary)} summary rows')
    return _read_csv(sdir / f'summary_{set_name}.csv')


def h6_scores(set_name, inputs, caches, h6, out, status, log):
    """Detection (D0-D7), tracking (TrackEval) and visible count (40 pairs) on the H6 clips."""
    step = f'h6_{set_name}'
    if not h6 or status.done(step):
        return
    sdir = Path(out) / 'scores'
    by = {i.input_id: i for i in inputs}
    gts = {c: groundtruth.read_gt(p, by[c].n_frames) for c, p in h6.items()}
    det_rows = []
    for d in config.DETECTORS:
        cache = io.Cache(caches[d])
        for c, gt in gts.items():
            r = detection.score(cache.load(c).per_frame()[:gt.n_frames], gt)
            det_rows.append({'set': set_name, 'detector': d, 'input_id': c, **{k: v for k, v in r.items() if k != 'strata'}})
            for s in r['strata']:
                det_rows.append({'set': set_name, 'detector': d, 'input_id': c, 'stratum': s['stratum'], 'value': s['value'],
                                 **{k: s[k] for k in ('units', 'tp', 'fp', 'fn', 'precision', 'recall')}})
    _write_csv(sdir / f'detection_{set_name}.csv', det_rows)
    work = Path(out) / 'trackeval' / set_name
    tdir = Path(out) / 'tracks' / set_name
    vis_rows, trk_rows = [], []
    for c, gt in gts.items():
        tracking.write_gt(work, 'CCTV', c, gt, by[c].fps, by[c].width, by[c].height)
    tracking.write_seqmap(work, 'CCTV', list(gts))
    names = []
    for d in config.DETECTORS:
        for t in config.TRACKERS:
            name = f'{d}_{t}'
            names.append(name)
            for c, gt in gts.items():
                rows = io.read_mot(tdir / name / f'{c}.txt')
                rows = rows[rows[:, 0] < gt.n_frames]
                tracking.write_tracker(work, 'CCTV', name, c, rows)
                v = visible.score(rows, gt)
                vis_rows.append({'set': set_name, 'pair': name, 'input_id': c, **{k: x for k, x in v.items() if k != 'strata'}})
                for st in v['strata']:
                    vis_rows.append({'set': set_name, 'pair': name, 'input_id': c, **st})
    res = tracking.run(work, 'CCTV', names)
    for name, rs in res.items():
        for r in rs:
            trk_rows.append({'set': set_name, 'pair': name, **r})
    _write_csv(sdir / f'tracking_{set_name}.csv', trk_rows)
    _write_csv(sdir / f'visible_{set_name}.csv', vis_rows)
    status.mark(step, detection=io.sha256(sdir / f'detection_{set_name}.csv'),
                tracking=io.sha256(sdir / f'tracking_{set_name}.csv'), visible=io.sha256(sdir / f'visible_{set_name}.csv'))
    log(f'{step}: detection, tracking and visible count on {len(gts)} clips')


def rq1_verdict(summaries, out, status):
    """RQ1 over the 48 detector x counter pairs on each set (research.md; DEC-069/117)."""
    if status.done('rq1'):
        return
    headline = {'camera2': ('pm1s', 'unshifted'), 'ucsd': ('ma_chan_2s', 'unshifted'),
                'grandcentral': ('ma_chan_2s', 'unshifted')}
    rows = []
    for s, summary in summaries.items():
        rule, label = headline[s]
        for r in summary:
            if r['rule'] != rule or r['shift_label'] != label or r['ablation'] in (True, 'True'):
                continue
            if r['tracker'] not in ('T0', 'T1', 'T2'):
                continue
            rows.append({'set': s, 'detector': r['detector'], 'tracker': r['tracker'], 'counter': r['counter'],
                         'f1': r['f1'], 'wape': r['wape'], 'f1_in': r['f1_in'], 'f1_out': r['f1_out'],
                         'f1_avg': r['f1_avg']})
    pairs, counts, final = rq1.verdict(rows)
    d = Path(out) / 'rq1'
    d.mkdir(parents=True, exist_ok=True)
    _write_csv(d / 'rq1_pairs.csv', pairs)
    _write_csv(d / 'rq1_counts.csv', counts)
    io.write_json(d / 'rq1.json', {'counts': counts, 'verdict': final, 'rule': 'DEC-069/117: 24 of 48 pairs, 2 of 3 sets',
                                   'headline_rules': headline})
    status.mark('rq1', verdict=final)


def rehearsal_comparison(summary, out):
    """FR-010: shifted pooled TP/FP/FN/F1 of the 240 configurations against stage 2."""
    choices = stage2_choices()
    rows, bad = [], 0
    for r in summary:
        if r['rule'] != 'pm1s' or r['shift_label'] != 'shift_0.45' or r['ablation'] in (True, 'True'):
            continue
        c = choices[r['config']]
        same = all(int(float(r[k])) == int(c[k]) for k in ('tp', 'fp', 'fn'))
        bad += not same
        rows.append({'config': r['config'], 'tp': r['tp'], 'fp': r['fp'], 'fn': r['fn'], 'f1': r['f1'],
                     'stage2_tp': c['tp'], 'stage2_fp': c['fp'], 'stage2_fn': c['fn'], 'stage2_f1': c['f1'], 'same': same})
    _write_csv(Path(out) / 'comparison.csv', rows)
    return len(rows), bad


# ---------------------------------------------------------------------------- entry points

def write_record(manifest_path, go, out):
    """FR-009: the key that opens the tests, written only if the manifest checker passes."""
    manifest_path = Path(manifest_path).resolve()
    bad = freeze.check_manifest(manifest_path)
    if bad:
        raise io.PipelineError(f'manifest check failed: {bad[:10]}')
    digest = io.sha256(manifest_path)
    for other in sorted((io.ROOT / '05_KetQuaThucNghiem').glob('final_run_*/FINAL_RUN_RECORD.json')):
        if json.loads(other.read_text()).get('manifest_sha256') == digest:
            raise io.PipelineError(f'a final run for this manifest already exists: {other.parent}')
    m = json.loads(manifest_path.read_text())
    if m['code_sha256'] != io.code_sha256():
        raise io.PipelineError('the running code differs from the manifest\'s code')
    out = io.new_dir(out)
    rec = {'final_run': True, 'manifest': str(manifest_path.relative_to(io.ROOT)), 'manifest_sha256': digest,
           'owner_go': go, 'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'checker_result': 'pass',
           'code_sha256': io.code_sha256(), 'git_commit': io.git_revision()}
    path = out / 'FINAL_RUN_RECORD.json'
    io.write_json(path, rec)
    return path


def run(manifest_path, out=None, record=None, rehearsal=False, workers=None):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    workers = workers or pipeline.default_workers()
    if rehearsal:
        if record:
            raise io.PipelineError('a rehearsal takes no record')
        out = io.new_dir(out) if not (out and (Path(out) / 'STATUS.json').exists()) else Path(out)
        sets = ('camera1',)
        identity = {'mode': 'rehearsal', 'manifest_sha256': io.sha256(manifest_path), 'code_sha256': io.code_sha256()}
    else:
        if not record:
            raise io.PipelineError('frozen final-test input refused: the final run needs --record (A12)')
        record = Path(record).resolve()
        io.check_not_frozen(list(SETS), [], record)
        rec = json.loads(record.read_text())
        if rec.get('manifest_sha256') != io.sha256(manifest_path):
            raise io.PipelineError('the record names another manifest')
        if rec.get('code_sha256') != io.code_sha256():
            raise io.PipelineError('the running code differs from the record\'s code')
        bad = freeze.check_manifest(manifest_path)
        if bad:
            raise io.PipelineError(f'manifest check failed: {bad[:10]}')
        out = record.parent
        sets = SETS
        identity = {'mode': 'final', 'record_sha256': io.sha256(record), 'manifest_sha256': rec['manifest_sha256'],
                    'code_sha256': io.code_sha256()}
    out = Path(out)
    (out / 'manifest_used.json').write_text(manifest_path.read_text())
    status = Status(out, identity)
    log_path = out / 'run.log'

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, 'a') as f:
            f.write(line + '\n')

    ablate = {manifest['selections']['RT'], manifest['selections']['Acc']}
    summaries = {}
    t0 = time.time()
    for s in sets:
        inputs, lines, labels, h6 = set_data(s, manifest)
        log(f'{s}: {len(inputs)} inputs, {len(labels)} labels')
        if s == 'camera1':
            caches = {d: pipeline.cache_for(d, 'camera1') for d in config.DETECTORS}
        else:
            caches = make_caches(s, inputs, out, record, status, log)
        make_tracks(s, inputs, caches, out, record, status, workers, log)
        summaries[s] = count_and_score(s, inputs, lines, labels, out, status, workers, log, ablate)
        h6_scores(s, inputs, caches, h6, out, status, log)
    result = {}
    if rehearsal:
        n, bad = rehearsal_comparison(summaries['camera1'], out)
        result = {'compared': n, 'different': bad}
        log(f'rehearsal: {n} configurations compared with stage 2, {bad} different')
        if n != 240 or bad:
            raise io.PipelineError(f'rehearsal does not reproduce stage 2: {n} compared, {bad} different')
    else:
        rq1_verdict(summaries, out, status)
    io.write_json(out / 'run.json', io.run_record('final-run' if not rehearsal else 'final-run-rehearsal',
                                                  manifest=str(manifest_path.relative_to(io.ROOT)),
                                                  manifest_sha256=io.sha256(manifest_path),
                                                  record=str(record.relative_to(io.ROOT)) if record else None,
                                                  sets=list(sets), workers=workers, result=result,
                                                  elapsed_s=round(time.time() - t0, 1),
                                                  device='GPU for caching (RTX 2070), CPU for the rest'))
    status.finish()
    return out


def _write_csv(path, rows):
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


def _read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))
