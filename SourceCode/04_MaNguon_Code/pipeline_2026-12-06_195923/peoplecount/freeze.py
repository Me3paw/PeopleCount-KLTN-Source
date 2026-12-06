"""The frozen manifest (specs/008-freeze-final-run, US3; FR-007, FR-008).

One record of every file, rule and selection the final run uses, with SHA-256, and a checker
that re-hashes every file. The final-run record carries the manifest's own hash; nothing listed
here may change after that record exists (FR-013).
"""
import json
from pathlib import Path
import time

from . import config, io, pipeline

FROZEN = io.ROOT / '05_KetQuaThucNghiem'
STAGE1 = FROZEN / 'tuning_stage1_2026-11-03_175225'
STAGE2 = FROZEN / 'tuning_stage2_2026-11-03_233453'        # 240 choices (DEC-117, EVD-039)
PRESETS = FROZEN / 'presets_2026-11-03_234339'               # Acc and Pareto-knee RT (EVD-040)
SPEED = FROZEN / 'speed_2026-11-03_200003'                   # FPS per pair (EVD-036)
CHECKPOINTS = {'D0': 'd0_2026-11-02_005524', 'D1': 'd1_2026-11-02_005524', 'D2': 'd2_2026-11-02_174122',
               'D3': 'd3_2026-11-02_174122', 'D4': 'd4_2026-11-02_174122'}

RULES = [
    ('event matching, Camera 1 and Camera 2', 'pm1s: same direction within 1 s, most pairs then least total time', 'DEC-018'),
    ('event matching, UCSD', 'pm1s and ma_chan_2s (Hungarian on time, hit below 2 s), both reported', 'DEC-062'),
    ('event matching, Grand Central', 'ma_chan_2s headline, pm1s secondary', 'DEC-062/070'),
    ('time shift, Camera 1', '+0.45 s on predicted crossing times; scores also without it', 'DEC-116'),
    ('time shift, Camera 2', '0 s headline; +0.45 s as a fixed sensitivity row, never the headline', 'DEC-118'),
    ('time shift, UCSD and Grand Central', '0 s; no offset measured or corrected', 'DEC-070/116'),
    ('scored windows', 'UCSD frames outside 600-1399; Grand Central per line, first 8,000 frames minus training frames', 'DEC-062; package 005'),
    ('ambiguous labels', "don't care, plus a sensitivity row scoring them as normal", 'DEC-050'),
    ('count units', 'input x line x direction; UCSD and Grand Central line x direction over the test frames', 'DEC-111'),
    ('detector cache', 'image size 960, confidence floor 0.05, NMS IoU 0.7, FP16, person class', 'DEC-057/082'),
    ('fusion D5-D7', 'equal-weight WBF, IoU 0.55, skip 0.05', 'DEC-068/106'),
    ('detection operating confidence', '0.25 for precision and recall; AP50 and AP50:95 over all boxes', 'DEC-111'),
    ('tracking metrics', 'TrackEval 12c8791, HOTA and IDF1 primary', 'DEC-077/096'),
    ('RQ1', 'per set, a tracker passes at 24 of 48 detector x counter pairs; RQ1 at 2 of 3 sets', 'DEC-069/117'),
    ('failsafe ablation', 'RT and Acc counted again with only the failsafe off', 'DEC-117'),
    ('no change after results', 'no configuration, setting, preset, shift or rule is chosen or changed from test results', 'protocol'),
]


def _files(paths):
    out = {}
    for p in paths:
        p = Path(p)
        if not p.exists():
            raise io.PipelineError(f'manifest item missing: {p}')
        if p.is_dir():
            for q in sorted(x for x in p.rglob('*') if x.is_file() and '__pycache__' not in x.parts):
                out[str(q.relative_to(io.ROOT))] = io.sha256(q)
        else:
            out[str(p.relative_to(io.ROOT))] = io.sha256(p)
    return out


def _conversion_sources(folder):
    rec = json.loads((Path(folder) / 'conversion.json').read_text())
    return [io.ROOT / s for s in rec['sources']]


def items(clips_dir, h6_dirs, ucsd_dir, gc_dir):
    """The manifest's file groups (data-model.md)."""
    fused = [pipeline.CANONICAL_CACHES[d] / 'settings.json' for d in config.FUSED]
    ucsd_frames = []
    with open(Path(ucsd_dir) / 'frames.csv') as f:
        next(f)
        ucsd_frames = [io.ROOT / line.split(',')[1] for line in f if line.strip()]
    return {
        'code': [io.PKG_DIR],
        'checkpoints': [FROZEN / f / n for f in CHECKPOINTS.values() for n in ('model.pt', 'source.json')],
        'fusion': fused,
        'lines': [io.CAMERA1_LINE, io.CAMERA2_LINE],
        'camera1': [io.CAMERA1_CLIPS, io.CAMERA1_EVENTS],
        'camera2': [io.CAMERA2_LOCK],
        'camera2_clips': [clips_dir],
        'h6_gt': list(h6_dirs),
        'ucsd': [ucsd_dir] + _conversion_sources(ucsd_dir) + ucsd_frames,
        'grandcentral': [gc_dir] + _conversion_sources(gc_dir),
        'choices': sorted(STAGE1.glob('D*/tracker_choices.json')) + [STAGE2 / 'config_choices.json'],
        'presets': [PRESETS / 'presets.json'],
        'speed': sorted(SPEED.glob('D*/speed.csv')),
    }


def selections():
    p = json.loads((PRESETS / 'presets.json').read_text())
    c = json.loads((STAGE2 / 'config_choices.json').read_text())
    main = [k for k, v in c.items() if k != 'sha256' and not v['ablation']]
    if len(main) != 240:
        raise io.PipelineError(f'{len(main)} configuration choices, expected 240')
    return {'stage2_choices_sha256': c['sha256'], 'configurations': len(main),
            'RT': p['RT']['name'], 'Acc': p['Acc']['name'], 'matched': p['matched']}


def write_manifest(out, clips_dir, h6_dirs, ucsd_dir, gc_dir):
    out = io.new_dir(out)
    groups = items(clips_dir, h6_dirs, ucsd_dir, gc_dir)
    files = {g: _files(paths) for g, paths in groups.items()}
    if len([k for k in files['camera2_clips'] if k.endswith('.mp4')]) != 47:
        raise io.PipelineError('the Camera 2 clips folder does not hold 47 clips')
    manifest = {'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'code_sha256': io.code_sha256(),
                'git_commit': io.git_revision(), 'files': files,
                'rules': [{'rule': r, 'value': v, 'decision': d} for r, v, d in RULES],
                'selections': selections(),
                'inputs': {'camera2_clips': str(Path(clips_dir).resolve().relative_to(io.ROOT)),
                           'h6_gt': [str(Path(d).resolve().relative_to(io.ROOT)) for d in h6_dirs],
                           'ucsd': str(Path(ucsd_dir).resolve().relative_to(io.ROOT)),
                           'grandcentral': str(Path(gc_dir).resolve().relative_to(io.ROOT))},
                'counts': {g: len(v) for g, v in files.items()}}
    path = out / 'manifest.json'
    io.write_json(path, manifest)
    (out / 'manifest.sha256').write_text(f'{io.sha256(path)}  manifest.json\n')
    return path


def check_manifest(path):
    """Changed or missing files, as [(path, problem)]; empty when everything matches."""
    m = json.loads(Path(path).read_text())
    bad = []
    for group in m['files'].values():
        for rel, digest in group.items():
            p = io.ROOT / rel
            if not p.is_file():
                bad.append((rel, 'missing'))
            elif io.sha256(p) != digest:
                bad.append((rel, 'changed'))
    return bad
