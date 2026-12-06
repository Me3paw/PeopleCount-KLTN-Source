"""A4 (specs/008-freeze-final-run, T008): H6 full boxes (CVAT tasks 68-71) to MOTChallenge gt.

Boxes per frame use the interpolation that built the Camera 1 training set (track_boxes in
build_d01_training_set_2026-11-01_015757.py, imported unchanged: linear between keyframes,
outside honoured, the last box held). Visibility (attribute 39, DEC-085 bands; "1" = 1.0) and
ignored (attribute 40) are held from the latest keyframe at or before the frame, as CVAT shows
them. Every stored keyframe must come back unchanged. Rows are frame,id,x,y,w,h,1,class,vis with
1-based frames, class 1 (8 if ignored). needs_visibility_review (attribute 41) is an unused
default (owner, 4 Nov 2026). Task 68 is validation scoring only; 69-71 are test scoring only.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TRS = ROOT / '04_MaNguon_Code/preprocessing/build_d01_training_set_2026-11-01_015757.py'
VIS, IGNORED, REVIEW = 39, 40, 41
USE = {68: 'validation_scoring_only', 69: 'test_scoring_only', 70: 'test_scoring_only', 71: 'test_scoring_only'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_trs():
    spec = importlib.util.spec_from_file_location('trs', TRS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def attr(shape, spec_id, default=None):
    return next((a['value'] for a in shape['attributes'] if a['spec_id'] == spec_id), default)


def held(shapes, frame, spec_id, default):
    """Attribute value of the latest keyframe at or before frame (CVAT does not interpolate them)."""
    value = default
    for s in shapes:
        if s['frame'] > frame:
            break
        value = attr(s, spec_id, value)
    return value


def task_rows(task, trs):
    a, n = task['annotations'], task['data_meta']['size']
    if a['shapes']:
        raise ValueError(f"task {task['task']['id']}: {len(a['shapes'])} single shapes; only tracks are expected")
    rows, keyframes, ignored, review = [], 0, 0, 0
    for tid, track in enumerate(sorted(a['tracks'], key=lambda t: t['id']), 1):
        shapes = sorted(track['shapes'], key=lambda s: s['frame'])
        boxes = trs.track_boxes(track, n)
        for s in shapes:
            keyframes += 1
            review += attr(s, REVIEW) == 'true'
            if not s['outside'] and not np.allclose(boxes[s['frame']], s['points']):
                raise ValueError(f"task {task['task']['id']}: keyframe {s['frame']} not reproduced")
        for f in sorted(boxes):
            x1, y1, x2, y2 = (float(v) for v in boxes[f])
            vis = float(held(shapes, f, VIS, '1.0'))
            ign = held(shapes, f, IGNORED, 'false') == 'true'
            ignored += ign
            rows.append((f + 1, tid, x1, y1, x2 - x1, y2 - y1, 1, 8 if ign else 1, vis))
    return rows, {'tracks': len(a['tracks']), 'keyframes': keyframes, 'boxes': len(rows),
                  'ignored_boxes': ignored, 'keyframes_flagged_needs_visibility_review': review, 'frames': n}


def write_seq(out, clip_id, rows, n):
    d = out / clip_id / 'gt'
    d.mkdir(parents=True, exist_ok=False)
    with open(d / 'gt.txt', 'w') as f:
        for r in sorted(rows):
            f.write(f'{r[0]},{r[1]},{r[2]:.3f},{r[3]:.3f},{r[4]:.3f},{r[5]:.3f},{r[6]},{r[7]},{r[8]:g}\n')
    (out / clip_id / 'seqinfo.ini').write_text(
        f'[Sequence]\nname={clip_id}\nimDir=img1\nframeRate=10\nseqLength={n}\nimWidth=1920\nimHeight=1080\nimExt=.jpg\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--tasks', nargs='+', type=int, default=[68, 69, 70, 71])
    ap.add_argument('--export', required=True, help='CVAT export folder holding tasks/<id>_*.json')
    ap.add_argument('--out-d01', required=True)
    ap.add_argument('--out-d02', required=True)
    a = ap.parse_args(argv)
    trs = load_trs()
    export = Path(a.export).resolve()
    summary = {}
    for t in a.tasks:
        (path,) = sorted((export / 'tasks').glob(f'{t}_*.json'))
        task = json.loads(path.read_text())
        clip_id = task['data_meta']['frames'][0]['name'].rsplit('.', 1)[0]
        out = Path(a.out_d01 if clip_id.startswith('C01_') else a.out_d02).resolve()
        out.mkdir(parents=True, exist_ok=True)
        rows, counts = task_rows(task, trs)
        write_seq(out, clip_id, rows, counts['frames'])
        rec = {'task_id': t, 'task_name': task['task']['name'], 'clip_id': clip_id, 'use': USE.get(t, 'unknown'),
               'source': str(path.relative_to(ROOT)), 'source_sha256': sha256(path), 'counts': counts,
               'job_state': task['job'].get('state'), 'decisions': 'DEC-056/085/109/110',
               'note': 'needs_visibility_review is an unused default (owner, 4 Nov 2026); task 68 exported as is',
               'interpolation': f'track_boxes from {TRS.relative_to(ROOT)} (sha256 {sha256(TRS)})',
               'tool_sha256': sha256(__file__), 'gt_sha256': sha256(out / clip_id / 'gt' / 'gt.txt')}
        (out / clip_id / 'EXPORT.json').write_text(json.dumps(rec, indent=1) + '\n')
        summary[clip_id] = counts
        print(t, clip_id, counts)
    return 0


if __name__ == '__main__':
    sys.exit(main())
