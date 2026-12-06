"""Tracking metrics with official TrackEval at the pinned commit, unmodified (FR-033; DEC-077/096).

Writes a MOTChallenge folder (gt/<BENCH>-<SPLIT>/<seq>/{gt/gt.txt, seqinfo.ini}, a seqmap and
trackers/<BENCH>-<SPLIT>/<tracker>/data/<seq>.txt) and calls trackeval_runner.py in
.venv-trackeval. TrackEval's own preprocessing removes result boxes matched (Hungarian,
IoU >= 0.5) to classes 2, 7, 8, 12, and 6 on MOT20, and keeps class-1 labels not marked
zero (verified on install, research R3). The benchmark name selects MOT20's extra class.
"""
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from .. import io

RUNNER = io.PKG_DIR / 'trackeval_runner.py'
PYTHON = io.ROOT / '.venv-trackeval/bin/python'
SPLIT = 'eval'
REPORTED = ('HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA', 'IDSW', 'Frag', 'ML', 'MT', 'IDs', 'GT_IDs')


def write_gt(root, benchmark, seq, gt, fps, width, height):
    """gt: GroundTruth with 0-based frames; written 1-based with its own length."""
    d = Path(root) / 'gt' / f'{benchmark}-{SPLIT}' / seq
    (d / 'gt').mkdir(parents=True, exist_ok=True)
    (d / 'seqinfo.ini').write_text(
        f'[Sequence]\nname={seq}\nimDir=img1\nframeRate={fps:g}\nseqLength={gt.n_frames}\n'
        f'imWidth={width}\nimHeight={height}\nimExt=.jpg\n')
    with open(d / 'gt' / 'gt.txt', 'w') as f:
        order = np.lexsort((gt.track_id, gt.frame))
        for k in order:
            x1, y1, x2, y2 = gt.xyxy[k]
            f.write(f'{gt.frame[k] + 1},{gt.track_id[k]},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},'
                    f'{gt.mark[k]},{gt.cls[k]},{gt.vis[k]:.4f}\n')


def write_seqmap(root, benchmark, seqs):
    d = Path(root) / 'gt' / 'seqmaps'
    d.mkdir(parents=True, exist_ok=True)
    (d / f'{benchmark}-{SPLIT}.txt').write_text('name\n' + ''.join(f'{s}\n' for s in seqs))


def write_tracker(root, benchmark, tracker, seq, rows):
    """rows: (frame0, id, x1, y1, x2, y2, score) with frames relative to the gt's first frame."""
    d = Path(root) / 'trackers' / f'{benchmark}-{SPLIT}' / tracker / 'data'
    d.mkdir(parents=True, exist_ok=True)
    io.write_mot(d / f'{seq}.txt', rows, frame_base=1)


def run(root, benchmark, trackers):
    root = Path(root).resolve()          # TrackEval runs with root as its working folder
    cfg = {'gt_folder': str(Path(root) / 'gt'), 'trackers_folder': str(Path(root) / 'trackers'),
           'benchmark': benchmark, 'split': SPLIT, 'trackers': list(trackers)}
    cfg_path = Path(root) / 'trackeval_config.json'
    cfg_path.write_text(json.dumps(cfg, indent=2))
    if not PYTHON.exists():
        raise io.PipelineError(f'TrackEval environment missing: {PYTHON} (see requirements_trackeval.txt)')
    proc = subprocess.run([str(PYTHON), '-I', str(RUNNER), str(cfg_path)], capture_output=True, text=True,
                          cwd=str(Path(root)), timeout=3600)
    if proc.returncode != 0:
        raise io.PipelineError(f'TrackEval failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}')
    out = {}
    for t in trackers:
        detailed = Path(root) / 'trackers' / f'{benchmark}-{SPLIT}' / t / 'pedestrian_detailed.csv'
        if not detailed.is_file():
            raise io.PipelineError(f'TrackEval wrote no detailed results for {t}:\n{proc.stdout[-2000:]}')
        with open(detailed, newline='') as f:
            out[t] = [_pick(r) for r in csv.DictReader(f)]
    return out


def _pick(row):
    """Keep the reported metrics; HOTA, DetA and AssA are TrackEval's area-under-alpha values.

    The detailed CSV stores raw fractions (metrics/_base_metric.py _detailed_row), unlike the
    printed summary, which multiplies by 100.
    """
    out = {'seq': row['seq']}
    for name in REPORTED:
        for key in (f'{name}___AUC', name):
            if key in row:
                out[name] = float(row[key])
                break
    return out
