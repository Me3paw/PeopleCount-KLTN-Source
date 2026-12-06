"""A2 (DEC-082): cache person detections for D2, D3 and D4 on Camera 1 clips and MOT17 train.

Copy of detector_cache_2026-11-01_193131.py for DEC-108. Same settings and inputs, with the
canonical models frozen in 05_KetQuaThucNghiem/*_2026-11-02_174122 (D3 and D4 retrained with CrowdHuman images
kept). Each cache is written into its model's 05 folder (cache/). D5 to D7 add no detector
pass: they are fused from these caches once the WBF code exists (A3). Changed from the copy: the
checkpoint list and the output folder only.

Every tracker/counter reuses these boxes, so the detector settings are fixed here once:
image size 960 (DEC-057), confidence floor 0.05 (DEC-013), NMS IoU 0.7 (Ultralytics default,
DEC-082; the NMS study is future work, DEC-025), FP16 as in the runtime measurement (DEC-082),
person class only. Camera 1 frames are 0-based clip frames (as in the mapping and CVAT);
MOT17 frames are 1-based img1 numbers (MOTChallenge). The FPS printed in the log is not a
runtime measurement (A11 measures runtime).

Package 007 copy (T029): adds --set mot20, which caches the four MOT20 training sequences
(1-based img1 frames) for D0-D4 with the same settings and the same frozen model.pt files,
named by path and SHA-256 and not copied. Each MOT20 cache is a new stamped folder
05_KetQuaThucNghiem/d<k>_mot20_<stamp>/cache/ holding its own cache.log and STATUS.json
(DEC-115: MOT20 is a diagnostic). --set camera1_mot17 (the default) behaves as before.

Package 008 copy (A12): adds --set camera2|ucsd|grandcentral, the frozen tests, each refused
without --final-run-record (peoplecount.io.check_not_frozen). Camera 2 reads the 47 clip
videos cut by tools/cut_camera2_clips.py (0-based clip frames), UCSD the ordered PNG list of
package 005 (frames.csv, 0-based) and Grand Central the mirror's first 7,590 frames (0-based;
package 005 research R6). Same models and settings. Each cache goes to --out/<detector>/.

Outputs go to 05_KetQuaThucNghiem/<detector>/cache/ (tracked in Git, DEC-107): one .npz per clip/
sequence (frame, xyxy, conf), manifest.jsonl with per-input counts, cache.log and STATUS.json. A finished input is skipped on
rerun. A decoded frame count that differs from the expected one fails the run, so a silent
truncation shows up in STATUS.json and the log.
"""
import argparse
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]   # PKG/tools/ is one level deeper than pipeline_test/
D01 = ROOT/'03_DuLieu/private/d01'
LOCKED_CLIPS = D01/'events_final_2026-11-01_001308/CLIPS.csv'  # DEC-084
MOT17 = ROOT/'03_DuLieu/public/processed/mot17/MOT17/train'
MOT20 = ROOT/'03_DuLieu/public/processed/mot20/MOT20/train'
FROZEN = ROOT/'05_KetQuaThucNghiem'
STAMP = '2026-11-02_174122'
# name: folder in 05 holding model.pt and source.json (whose model_sha256 is checked)
DETECTORS = {k: FROZEN/f'{k.lower()}_{STAMP}' for k in ('D2', 'D3', 'D4')}
DETECTORS.update({k: FROZEN/f'{k.lower()}_2026-11-02_005524' for k in ('D0', 'D1')})   # canonical D0/D1 (DEC-107)
SETTINGS = {'imgsz': 960, 'conf': 0.05, 'iou': 0.7, 'quantize': 16, 'max_det': 300,
            'classes': [0], 'augment': False, 'agnostic_nms': False}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def expected_sha(folder):
    return json.loads((Path(folder)/'source.json').read_text())['model_sha256']


def inputs():
    """Camera 1 development and validation clips, then the 7 MOT17 train sequences."""
    out = []
    with open(LOCKED_CLIPS, newline='') as f:
        for row in csv.DictReader(f):
            out.append({'set': 'camera1', 'name': row['clip_id'], 'split': row['split'],
                        'path': str(D01/'clips'/f"{row['clip_id']}.mp4"), 'frames': int(row['frames'])})
    for seq in sorted(MOT17.glob('MOT17-*-FRCNN')):
        info = dict(l.split('=', 1) for l in (seq/'seqinfo.ini').read_text().splitlines() if '=' in l)
        out.append({'set': 'mot17', 'name': seq.name.replace('-FRCNN', ''), 'split': 'train',
                    'path': str(seq/'img1'), 'frames': int(info['seqLength'])})
    return out


def mot20_inputs():
    """The four MOT20 training sequences (no detector suffix)."""
    out = []
    for seq in sorted(p for p in MOT20.glob('MOT20-*') if p.is_dir()):
        info = dict(l.split('=', 1) for l in (seq/'seqinfo.ini').read_text().splitlines() if '=' in l)
        out.append({'set': 'mot20', 'name': seq.name, 'split': 'train', 'path': str(seq/'img1'),
                    'frames': int(info['seqLength'])})
    return out


def test_inputs(set_name, args):
    """Frozen test inputs (package 008), named like the pipeline's inputs tables."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from peoplecount import io as pio
    if set_name == 'camera2':
        return [{'set': 'camera2', 'name': i.input_id, 'split': 'test', 'path': i.media_ref, 'frames': i.n_frames}
                for i in pio.camera2_inputs(args.clips_dir)]
    (inp,) = pio.read_inputs(Path(args.inputs))
    if inp.set != set_name:
        raise RuntimeError(f'{args.inputs} holds set {inp.set}, not {set_name}')
    media = pio.ROOT / inp.media_ref
    item = {'set': set_name, 'name': inp.input_id, 'split': 'test', 'frames': inp.n_frames, 'path': str(media)}
    if set_name == 'ucsd':
        with open(media, newline='') as f:
            item['png'] = [str(pio.ROOT / r['path']) for r in csv.DictReader(f)]
        if len(item['png']) != inp.n_frames:
            raise RuntimeError(f'{media}: {len(item["png"])} frames listed, expected {inp.n_frames}')
    return [item]


def frames(item):
    """Yield (frame number, BGR image) in order."""
    if item['set'] == 'ucsd':
        for f, path in enumerate(item['png']):
            img = cv2.imread(path)            # greyscale PNG read as 3 equal channels
            if img is None:
                raise RuntimeError(f'unreadable {path}')
            yield f, img
    elif item['set'] in ('camera1', 'camera2', 'grandcentral'):
        cap = cv2.VideoCapture(item['path'])
        f = 0
        limit = item['frames'] if item['set'] == 'grandcentral' else None   # the 330 s span
        while limit is None or f < limit:
            ok, img = cap.read()
            if not ok:
                break
            yield f, img
            f += 1
        cap.release()
    else:
        for f in range(1, item['frames'] + 1):
            img = cv2.imread(os.path.join(item['path'], f'{f:06d}.jpg'))
            if img is None:
                raise RuntimeError(f"unreadable {item['path']}/{f:06d}.jpg")
            yield f, img


def run_item(model, item, batch):
    fr, xyxy, conf, n = [], [], [], 0
    empty = 0

    def flush(buf):
        nonlocal empty
        results = model.predict([img for _, img in buf], verbose=False, device=0, **SETTINGS)
        for (f, _), r in zip(buf, results, strict=True):
            b = r.boxes
            k = len(b)
            empty += k == 0
            fr.append(np.full(k, f, np.int32))
            xyxy.append(b.xyxy.cpu().numpy().astype(np.float32))
            conf.append(b.conf.cpu().numpy().astype(np.float32))

    buf = []
    for f, img in frames(item):
        buf.append((f, img))
        n += 1
        if len(buf) == batch:
            flush(buf)
            buf = []
    if buf:
        flush(buf)
    if n != item['frames']:
        raise RuntimeError(f"{item['name']}: decoded {n} frames, expected {item['frames']}")
    return (np.concatenate(fr) if fr else np.zeros(0, np.int32),
            np.concatenate(xyxy) if xyxy else np.zeros((0, 4), np.float32),
            np.concatenate(conf) if conf else np.zeros(0, np.float32), n, empty)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--detectors', nargs='+', default=['D2', 'D3', 'D4'], choices=sorted(DETECTORS))
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--only', nargs='*', help='clip/sequence names (smoke test)')
    ap.add_argument('--set', default='camera1_mot17', choices=('camera1_mot17', 'mot20', 'camera2', 'ucsd', 'grandcentral'))
    ap.add_argument('--final-run-record', help='frozen tests only (A12)')
    ap.add_argument('--clips-dir', help='camera2: folder of the cut clip videos')
    ap.add_argument('--inputs', help='ucsd/grandcentral: the package 005 inputs.csv')
    ap.add_argument('--out', help='frozen tests: folder that receives <detector>/ caches')
    ap.add_argument('--stamp', help='mot20: stamp of the new d<k>_mot20_<stamp> folders (default: now)')
    ap.add_argument('--out-root', default=str(FROZEN), help='mot20: parent of the new folders (smoke: temp/)')
    args = ap.parse_args()
    test = args.set in ('camera2', 'ucsd', 'grandcentral')
    if test:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from peoplecount import io as pio
        try:
            pio.check_not_frozen([args.set], [], args.final_run_record)
        except pio.PipelineError as e:
            print(f'refused: {e}', file=sys.stderr)
            sys.exit(1)
        if not args.out:
            ap.error('--out is required for the frozen tests')
    mot20 = args.set == 'mot20' or test
    stamp = args.stamp or time.strftime('%Y-%m-%d_%H%M%S')

    def cache_dir(detector, folder):
        if test:
            return Path(args.out)/detector
        if mot20:
            return Path(args.out_root)/f'{detector.lower()}_mot20_{stamp}'/'cache'
        return folder/'cache'

    if mot20:
        # no run-level folder: each MOT20 cache folder gets its own cache.log and STATUS.json
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
        status_path = cache_dir(args.detectors[0], None)/'STATUS.json'
        status_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out = FROZEN/f'cache_run_{STAMP}'   # run-level log and status; caches go into each 05 folder
        out.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=out/'cache.log', level=logging.INFO,
                            format='%(asctime)s %(levelname)s %(message)s')
        status_path = out/'STATUS.json'
    log = logging.getLogger('cache')
    handler = None

    def status(**kw):
        tmp = status_path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'updated': time.strftime('%Y-%m-%dT%H:%M:%S%z'), **kw}, indent=2))
        tmp.replace(status_path)

    detector = None
    try:
        sys.path.insert(0, str(ROOT/'04_MaNguon_Code/training'))
        from paper_cbam import register
        register()  # D2 and D4 checkpoints unpickle the CBAM module
        from ultralytics import YOLO
        import torch
        import ultralytics
        items = test_inputs(args.set, args) if test else (mot20_inputs() if mot20 else inputs())
        items = [i for i in items if not args.only or i['name'] in args.only]
        commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                capture_output=True, text=True).stdout.strip()
        for detector in args.detectors:
            folder = DETECTORS[detector]
            ckpt = folder/'model.pt'
            digest = sha256(ckpt)
            if digest != expected_sha(folder):
                raise RuntimeError(f'{detector} checkpoint hash mismatch: {ckpt}')
            ddir = cache_dir(detector, folder)
            ddir.mkdir(parents=True, exist_ok=True)
            if mot20:
                # each MOT20 cache keeps its own log and status (contracts/files.md)
                if handler is not None:
                    log.removeHandler(handler)
                handler = logging.FileHandler(ddir/'cache.log')
                handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
                log.addHandler(handler)
                status_path = ddir/'STATUS.json'
            (ddir/'settings.json').write_text(json.dumps({
                'decision': 'DEC-082', 'detector': detector, 'checkpoint': str(ckpt.relative_to(ROOT)),
                'checkpoint_sha256': digest, 'settings': SETTINGS, 'batch': args.batch,
                'code_sha256': sha256(__file__), 'git_commit': commit,
                'ultralytics': ultralytics.__version__, 'torch': torch.__version__,
                'gpu': torch.cuda.get_device_name(0)}, indent=2))
            manifest = ddir/'manifest.jsonl'
            done = set()
            if manifest.exists():
                done = {json.loads(l)['name'] for l in manifest.read_text().splitlines() if l.strip()}
            model = YOLO(str(ckpt))
            log.info('%s start: %d inputs, %d already done', detector, len(items), len(done & {i['name'] for i in items}))
            for k, item in enumerate(items, 1):
                if item['name'] in done:
                    continue
                status(state='running', detector=detector, input=item['name'], index=k, total=len(items))
                t = time.time()
                fr, xyxy, conf, n, empty = run_item(model, item, args.batch)
                sec = time.time() - t
                target = ddir/item['set']/f"{item['name']}.npz"
                target.parent.mkdir(exist_ok=True)
                tmp = target.with_suffix('.tmp.npz')
                np.savez_compressed(tmp, frame=fr, xyxy=xyxy, conf=conf)
                tmp.replace(target)
                rec = {k2: item[k2] for k2 in ('set', 'name', 'split', 'frames')}
                rec.update(boxes=int(len(conf)), empty_frames=int(empty), seconds=round(sec, 1),
                           npz=str(target.relative_to(ddir)), npz_sha256=sha256(target))
                with open(manifest, 'a') as f:
                    f.write(json.dumps(rec) + '\n')
                log.info('%s %s: %d frames, %d boxes, %d empty frames, %.1f s (%.1f FPS)',
                         detector, item['name'], n, len(conf), empty, sec, n/sec)
            log.info('%s complete', detector)
            if mot20:
                status(state='complete', detector=detector, set=args.set, stamp=stamp)
        if not mot20:
            status(state='complete', detectors=args.detectors)
        log.info('all complete')
    except BaseException as e:
        log.error('FAILED (%s): %s\n%s', detector, e, traceback.format_exc())
        status(state='failed', detector=detector, error=repr(e))
        sys.exit(1)


if __name__ == '__main__':
    main()
