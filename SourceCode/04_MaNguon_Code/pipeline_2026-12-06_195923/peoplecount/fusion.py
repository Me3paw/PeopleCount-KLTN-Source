"""D5-D7: equal-weight Weighted Boxes Fusion of two detector caches (DEC-068/106).

Uses the WBF authors' package (ensemble-boxes 1.0.10; Solovyev et al.): weights [1, 1],
IoU 0.55 (WBF §3), skip threshold 0.05 (the cache floor), conf_type "avg", which rescales a
fused box's score by min(2, boxes in its cluster) / 2. Boxes are normalised by the frame size
and clipped to [0, 1] first, as the function expects, then scaled back.
"""
import json
from pathlib import Path
import warnings

import numpy as np

from . import io

WBF = {'weights': [1, 1], 'iou_thr': 0.55, 'skip_box_thr': 0.05, 'conf_type': 'avg'}


def fuse_frame(boxes_a, conf_a, boxes_b, conf_b, width, height):
    from ensemble_boxes import weighted_boxes_fusion

    if len(conf_a) == 0 and len(conf_b) == 0:
        return np.zeros((0, 4)), np.zeros(0)
    scale = np.array([width, height, width, height], dtype=np.float64)
    norm = [np.clip(np.asarray(b, dtype=np.float64).reshape(-1, 4) / scale, 0.0, 1.0) for b in (boxes_a, boxes_b)]
    with warnings.catch_warnings():
        # Zero-area boxes after clipping are skipped by the package with a warning.
        warnings.simplefilter('ignore')
        boxes, scores, _ = weighted_boxes_fusion(
            [n.tolist() for n in norm], [list(map(float, conf_a)), list(map(float, conf_b))],
            [[0] * len(conf_a), [0] * len(conf_b)], **WBF)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4) * scale
    return boxes, np.asarray(scores, dtype=np.float64)


def fuse_detections(det_a, det_b, width, height):
    if det_a.n_frames != det_b.n_frames or det_a.set != det_b.set:
        raise io.PipelineError(f'{det_a.name}: the two caches disagree on frames or set')
    fr, xy, cf = [], [], []
    for f, ((ba, ca), (bb, cb)) in enumerate(zip(det_a.per_frame(), det_b.per_frame())):
        boxes, scores = fuse_frame(ba, ca, bb, cb, width, height)
        fr.append(np.full(len(scores), f, np.int64))
        xy.append(boxes)
        cf.append(scores)
    return io.Detections(det_a.name, det_a.set, det_a.n_frames, np.concatenate(fr),
                         np.concatenate(xy) if xy else np.zeros((0, 4)), np.concatenate(cf))


def write_fused_cache(out_dir, detector, cache_a, cache_b, sizes, names=None):
    """Write a fused cache folder in the same layout as the D0-D4 caches.

    sizes: {input name: (width, height)}. Frame numbers keep each set's own base (MOT 1-based).
    """
    out = io.new_dir(out_dir)
    a, b = io.Cache(cache_a), io.Cache(cache_b)
    names = names or [n for n in a.names() if n in b.entries]
    lines = []
    for name in names:
        da, db = a.load(name), b.load(name)
        w, h = sizes[name]
        fused = fuse_detections(da, db, w, h)
        base = 1 if da.set in io.MOT_SETS else 0
        target = out / da.set / f'{name}.npz'
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, frame=(fused.frame + base).astype(np.int32),
                            xyxy=fused.xyxy.astype(np.float32), conf=fused.conf.astype(np.float32))
        rec = {'set': da.set, 'name': name, 'split': a.entries[name].get('split'),
               'frames': da.n_frames, 'boxes': int(len(fused.conf)),
               'empty_frames': int(da.n_frames - len(np.unique(fused.frame))),
               'npz': str(target.relative_to(out)), 'npz_sha256': io.sha256(target)}
        lines.append(json.dumps(rec))
    (out / 'manifest.jsonl').write_text('\n'.join(lines) + '\n')
    settings = {
        'decision': 'DEC-068/106/111', 'detector': detector, 'fusion': 'weighted_boxes_fusion',
        'wbf': WBF, 'labels': 'all 0 (person)', 'normalised_by': 'input width and height, clipped to [0, 1]',
        'sources': [{'cache': str(Path(c.folder)), 'settings_sha256': io.sha256(Path(c.folder) / 'settings.json'),
                     'manifest_sha256': io.sha256(Path(c.folder) / 'manifest.jsonl'),
                     'detector': c.settings.get('detector')} for c in (a, b)],
        'versions': io.package_versions(), 'code_sha256': io.code_sha256(), 'git_commit': io.git_revision(),
    }
    io.write_json(out / 'settings.json', settings)
    return out
