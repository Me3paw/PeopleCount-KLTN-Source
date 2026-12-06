"""A11 presets (FR-010, FR-011; DEC-011/117; research R7).

PeopleCount-Acc is the configuration with the highest shifted validation Event-F1.
PeopleCount-RT is the knee of the Pareto front of measured FPS and Event-F1 over all 240
configurations, each with its detector-tracker pair's FPS (DEC-117, replacing DEC-034's
15 FPS floor): a configuration is on the front when no other has both higher-or-equal FPS and
higher-or-equal Event-F1 (three decimals) with one of them higher; FPS and Event-F1 are each
scaled 0-1 over the front, and RT is the front point other than Acc with the highest sum.
RT = Acc when the front has one point. There is no FPS floor.
Ties (Acc, and RT at equal sums): Event-F1 at three decimals, lower WAPE, the conservative
order on the settings the tied configurations share (FR-007), higher FPS, then the simpler
counter (lower number; two counters of one pair can tie on everything else). For each
preset the matched T0, T1 and T2 configurations with the same detector and counter are listed
(each with its own chosen settings); a preset may be one of its own matched rows, and a row
shared by RT and Acc is listed once. The failsafe ablation (DEC-117) counts RT and Acc again
with only the failsafe off, on the same validation tracks; C0 has no failsafe.
"""
import json
import math
from pathlib import Path

from . import config, io, speed
from .evaluate import select

MATCHED = ('T0', 'T1', 'T2')   # DEC-011
SUM_DECIMALS = 9               # knee sums equal to this many decimals are a tie


def _f1(v):
    return 0.0 if v in (None, 'n/a') else float(v)


def _wape(v):
    return math.inf if v in (None, 'n/a') else float(v)


def pick(cands):
    """cands: [{'name', 'f1', 'wape', 'fps', 'settings'}]. Returns (chosen, steps)."""
    if not cands:
        raise ValueError('no candidates')
    steps = []
    best = max(round(_f1(c['f1']), 3) for c in cands)
    pool = [c for c in cands if round(_f1(c['f1']), 3) == best]
    steps.append({'rule': 'shifted validation Event-F1 at three decimals', 'value': best, 'left': len(pool)})
    if len(pool) > 1:
        low = min(_wape(c['wape']) for c in pool)
        pool = [c for c in pool if _wape(c['wape']) == low]
        steps.append({'rule': 'lower pooled WAPE', 'value': low, 'left': len(pool)})
    for key, direction in select.CONSERVATIVE:
        if len(pool) == 1:
            break
        if not all(key in c['settings'] for c in pool):
            continue
        target = (max if direction > 0 else min)(c['settings'][key] for c in pool)
        pool = [c for c in pool if c['settings'][key] == target]
        steps.append({'rule': f"{'higher' if direction > 0 else 'lower'} {key}", 'value': target, 'left': len(pool)})
    if len(pool) > 1:
        top = max(c['fps'] for c in pool)
        pool = [c for c in pool if c['fps'] == top]
        steps.append({'rule': 'higher FPS', 'value': top, 'left': len(pool)})
    if len(pool) > 1:
        low = min(c['counter'] for c in pool)
        pool = [c for c in pool if c['counter'] == low]
        steps.append({'rule': 'simpler counter (lower number)', 'value': low, 'left': len(pool)})
    if len(pool) > 1:
        raise ValueError(f"tie not broken: {[c['name'] for c in pool]}")
    return pool[0], steps


def load_choices(path):
    path = Path(path)
    if path.is_dir():
        path = path / 'config_choices.json'
    if not path.is_file():
        raise io.PipelineError(f'no configuration choices at {path}; run tune-counters and merge-choices first')
    from .tuning import choices_sha256
    c = json.loads(path.read_text())
    if c.get('sha256') != choices_sha256(c):
        raise io.PipelineError(f'{path}: hash does not match its contents')
    return path, c


def candidates(choices, speeds):
    out = []
    for name, v in choices.items():
        if name == 'sha256' or v['ablation']:
            continue
        cfg = v['configuration']
        key = (cfg['detector'], cfg['tracker'])
        if key not in speeds:
            raise io.PipelineError(f'no speed record for {key}')
        out.append({'name': name, 'detector': cfg['detector'], 'tracker': cfg['tracker'], 'counter': cfg['counter'],
                    'f1': v['f1'], 'f1_raw': v['f1_raw'], 'wape': v['wape'], 'fps': float(speeds[key]['fps']),
                    'settings': cfg['settings_10fps']})
    return out


def pareto_front(cands):
    """Configurations no other beats on both FPS and Event-F1 (three decimals)."""
    def key(c):
        return round(_f1(c['f1']), 3), float(c['fps'])
    front = []
    for c in cands:
        f, v = key(c)
        if not any((g >= f and w >= v) and (g > f or w > v) for g, w in map(key, cands)):
            front.append(c)
    return sorted(front, key=lambda c: (-c['fps'], c['name']))


def knee(front, acc):
    """RT: the front point other than Acc with the highest scaled FPS + Event-F1 (DEC-117)."""
    f1s = [round(_f1(c['f1']), 3) for c in front]
    fpss = [float(c['fps']) for c in front]

    def scale(x, lo, hi):
        return (x - lo) / (hi - lo) if hi > lo else 0.0
    rows = [{'name': c['name'], 'f1': round(_f1(c['f1']), 3), 'fps': c['fps'],
             'score': scale(float(c['fps']), min(fpss), max(fpss)) + scale(round(_f1(c['f1']), 3), min(f1s), max(f1s))}
            for c in front]
    others = [c for c in front if c['name'] != acc['name']]
    if not others:
        return acc, [{'rule': 'the front has one point: RT = Acc', 'left': 1}], rows
    by = {r['name']: r['score'] for r in rows}
    top = max(round(by[c['name']], SUM_DECIMALS) for c in others)
    pool = [c for c in others if round(by[c['name']], SUM_DECIMALS) == top]
    steps = [{'rule': 'Pareto front of FPS and Event-F1', 'value': len(front), 'left': len(others)},
             {'rule': 'highest scaled FPS + Event-F1 (Acc excluded)', 'value': top, 'left': len(pool)}]
    if len(pool) > 1:
        chosen, more = pick(pool)
        return chosen, steps + more, rows
    return pool[0], steps, rows


def build(choices, speeds, n_configs=240, n_pairs=40):
    main = [k for k, v in choices.items() if k != 'sha256' and not v['ablation']]
    if len(main) != n_configs:
        raise io.PipelineError(f'{len(main)} configuration choices; presets need all {n_configs}')
    if len(speeds) != n_pairs:
        raise io.PipelineError(f'{len(speeds)} speed records; presets need all {n_pairs}')
    cands = candidates(choices, speeds)
    table = {}
    acc, acc_steps = pick(cands)
    front = pareto_front(cands)
    rt, rt_steps, front_rows = knee(front, acc)
    table['RT'] = _entry(rt, rt_steps)
    table['Acc'] = _entry(acc, acc_steps)
    table['front'] = front_rows
    table['matched'] = {}
    frozen = []
    for p in ('RT', 'Acc'):
        d, c = table[p]['detector'], table[p]['counter']
        names = [f'{d}_{t}_{c}' for t in MATCHED]
        table['matched'][p] = names
        for n in [table[p]['name']] + names:
            if n not in frozen:
                frozen.append(n)
    by = {c['name']: c for c in cands}
    table['frozen_rows'] = [{k: by[n][k] for k in ('name', 'f1', 'f1_raw', 'wape', 'fps')} for n in frozen]
    table['rt_rule'] = 'Pareto knee of FPS and Event-F1, no FPS floor (DEC-117)'
    return table


def failsafe_ablation(stage2_dir, choices, names, out_dir):
    """Count each named configuration again with only the failsafe off (DEC-117).

    Uses the stage-2 validation tracks of its detector-tracker pair; the configuration with the
    failsafe on is recounted too and must reproduce its stage-2 score.
    """
    from . import tuning
    from .evaluate import events as ev
    inputs = io.camera1_inputs('validation')
    lines = {i.input_id: io.load_lines(io.CAMERA1_LINE, i.width, i.height, 'camera1') for i in inputs}
    labels = io.cctv_label_events(io.CAMERA1_EVENTS)
    rows = {}
    for name in names:
        cfg = choices[name]['configuration']
        if cfg['counter'] == 'C0':
            rows[name] = {'none': 'C0 has no failsafe (DEC-117)'}
            continue
        d, t = cfg['detector'], cfg['tracker']
        tdir = Path(stage2_dir) / d / 'tracks' / f'{d}_{t}'
        tracks = tuning.load_tracks(tdir, inputs)
        on = tuning.pooled_scores(tuning._count_all(cfg, tracks, lines, inputs), labels, inputs, lines)
        if (on['tp'], on['fp'], on['fn']) != (choices[name]['tp'], choices[name]['fp'], choices[name]['fn']):
            raise io.PipelineError(f'{name}: recount with the failsafe on does not reproduce stage 2')
        off_cfg = config.validate(dict(cfg, counter=f"{cfg['counter']}-nofailsafe"))
        off_events = tuning._count_all(off_cfg, tracks, lines, inputs)
        off = tuning.pooled_scores(off_events, labels, inputs, lines)
        d_out = Path(out_dir) / 'ablation' / f'{name}-nofailsafe'
        d_out.mkdir(parents=True, exist_ok=True)
        io.write_events(d_out / 'events.csv', off_events)
        io.write_json(d_out / 'configuration.json', off_cfg)
        rows[name] = {'failsafe_on': on, 'failsafe_off': off, 'tracks': str(tdir),
                      'tracks_run_sha256': io.sha256(tdir / 'run.json'), 'shift_s': ev.SHIFT_S}
    return rows


def _entry(c, steps):
    return {k: c[k] for k in ('name', 'detector', 'tracker', 'counter', 'f1', 'f1_raw', 'wape', 'fps')} | {'steps': steps}


def write_presets(choices_path, speed_dir, out_dir):
    out = io.new_dir(out_dir)
    path, choices = load_choices(choices_path)
    speeds = speed.read_speed(speed_dir)
    table = build(choices, speeds)
    names = list(dict.fromkeys([table['RT']['name'], table['Acc']['name']]))
    table['failsafe_ablation'] = failsafe_ablation(path.parent, choices, names, out)
    io.write_json(out / 'presets.json', table)
    io.write_json(out / 'run.json', io.run_record(
        'presets', choices=str(path), choices_sha256=choices['sha256'], speed=str(speed_dir),
        speed_files={str(p): io.sha256(p) for p in sorted(Path(speed_dir).rglob('speed.csv'))},
        rt_rule=table['rt_rule'], matched=list(MATCHED), allow_validation=True,
        permission='scoring Camera 1 validation in A10 (owner, 3 Nov 2026; spec 007 Clarifications)'))
    return out
