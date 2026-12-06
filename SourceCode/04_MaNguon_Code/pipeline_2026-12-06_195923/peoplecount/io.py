"""Readers, guards and writers for package 004 (specs/004-counting-pipeline-evaluator).

Frames are 0-based inside the package: frame 0 is time 0. MOTChallenge caches and files
number frames from 1, so they carry frame_base 1 and are shifted on read and write.
"""
from dataclasses import dataclass, field
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
MOT17_ROOT = ROOT / '03_DuLieu/public/processed/mot17/MOT17/train'
MOT20_ROOT = ROOT / '03_DuLieu/public/processed/mot20/MOT20/train'
CAMERA1_CLIPS = ROOT / '03_DuLieu/private/d01/events_final_2026-11-01_001308/CLIPS.csv'     # DEC-084
CAMERA1_EVENTS = ROOT / '03_DuLieu/private/d01/events_final_2026-11-01_001308/EVENTS.csv'
CAMERA1_LINE = ROOT / '.private_data/line_lock_2026-10-29_000501/C01_2026-10-25_221522_7c6380db.json'  # DEC-083
CAMERA1_CLIP_DIR = ROOT / '03_DuLieu/private/d01/clips'
# Camera 2, the frozen test camera (DEC-109; package 008): locked clips, events and line.
CAMERA2_LOCK = ROOT / '03_DuLieu/private/d02/events_final_2026-11-02_175728'
CAMERA2_CLIPS = CAMERA2_LOCK / 'CLIPS.csv'
CAMERA2_EVENTS = CAMERA2_LOCK / 'EVENTS.csv'
CAMERA2_LINE = ROOT / '.private_data/line_lock_2026-11-01_191447/C02_2026-11-01_191424_2ca21196.json'
CAMERA2_LINE_SHA256 = '7c671b2d98e371a0cfeb1fa856f1337abe0d280b1f5341589f4f8c707f3871dd'   # LOCK.json

# Frozen final-test sets (protocol; DEC-062/063). Package 004 never reads them; A12 passes a
# final-run record. Path parts catch inputs named under another set.
FROZEN_SETS = ('camera2', 'ucsd', 'grandcentral')   # MOT20 is a diagnostic since DEC-115
FROZEN_PATH_PARTS = ('03_DuLieu/private/d02', 'ucsd_linecount', 'grandcentral')
MOT_SETS = ('mot17', 'mot20')


class PipelineError(RuntimeError):
    """A refused or invalid input; the message says what to fix."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def code_sha256():
    """One hash over every .py file of the package, in sorted path order."""
    h = hashlib.sha256()
    for p in sorted(PKG_DIR.rglob('*.py')):
        if '__pycache__' in p.parts:
            continue
        h.update(str(p.relative_to(PKG_DIR)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def git_revision():
    try:
        out = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True,
                             text=True, timeout=10)
        dirty = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain', '--', str(PKG_DIR)],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return out.stdout.strip() + ('+uncommitted-package-changes' if dirty else '')
    except Exception as e:  # noqa: BLE001 - a missing git must not stop a run
        return f'unknown ({e})'


def package_versions():
    import importlib.metadata as md
    out = {'python': platform.python_version()}
    for name in ('numpy', 'scipy', 'ultralytics', 'ensemble-boxes', 'opencv-python', 'torch'):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


# ---------------------------------------------------------------------------- caches

@dataclass
class Detections:
    """Cached boxes of one input: 0-based frame index, xyxy in input pixels, score."""
    name: str
    set: str
    n_frames: int
    frame: np.ndarray
    xyxy: np.ndarray
    conf: np.ndarray
    source: dict = field(default_factory=dict)

    def per_frame(self):
        """List of (xyxy, conf) per frame, in frame order; empty arrays where no box."""
        order = np.argsort(self.frame, kind='stable')
        fr, xy, cf = self.frame[order], self.xyxy[order], self.conf[order]
        cuts = np.searchsorted(fr, np.arange(self.n_frames + 1))
        return [(xy[cuts[i]:cuts[i + 1]].astype(np.float64), cf[cuts[i]:cuts[i + 1]].astype(np.float64))
                for i in range(self.n_frames)]


class Cache:
    """A frozen detector cache folder: manifest.jsonl, settings.json and npz files."""

    def __init__(self, folder):
        self.folder = Path(folder)
        manifest = self.folder / 'manifest.jsonl'
        if not manifest.is_file():
            raise PipelineError(f'cache has no manifest.jsonl: {self.folder}')
        self.entries = {}
        for n, line in enumerate(manifest.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise PipelineError(f'{manifest}:{n} is not JSON ({e})') from e
            self.entries[rec['name']] = rec
        settings = self.folder / 'settings.json'
        self.settings = json.loads(settings.read_text()) if settings.is_file() else {}

    def names(self, set_name=None):
        return [k for k, v in self.entries.items() if set_name is None or v['set'] == set_name]

    def load(self, name):
        if name not in self.entries:
            raise PipelineError(f'{name} is not in the cache manifest of {self.folder}')
        rec = self.entries[name]
        path = self.folder / rec['npz']
        if not path.is_file():
            raise PipelineError(f'missing cache file {path}')
        digest = sha256(path)
        if digest != rec['npz_sha256']:
            raise PipelineError(f'cache hash mismatch for {path}: {digest} != manifest {rec["npz_sha256"]}')
        try:
            with np.load(path) as z:
                frame, xyxy, conf = z['frame'], z['xyxy'], z['conf']
        except Exception as e:  # noqa: BLE001 - any read failure is a corrupt cache
            raise PipelineError(f'corrupt cache file {path}: {e}') from e
        if xyxy.ndim != 2 or (len(xyxy) and xyxy.shape[1] != 4) or not (len(frame) == len(xyxy) == len(conf)):
            raise PipelineError(f'cache arrays have inconsistent shapes in {path}')
        base = 1 if rec['set'] in MOT_SETS else 0
        frame = frame.astype(np.int64) - base
        n = int(rec['frames'])
        if len(frame) and (frame.min() < 0 or frame.max() >= n):
            raise PipelineError(f'{path}: frame numbers fall outside the {n} frames in the manifest')
        return Detections(name, rec['set'], n, frame, xyxy.astype(np.float64), conf.astype(np.float64),
                          {'cache': str(self.folder), 'npz': str(path), 'npz_sha256': digest})


# ---------------------------------------------------------------------------- lines

@dataclass
class Line:
    line_id: str
    a: tuple
    b: tuple
    in_side_sign: int
    width: int
    height: int
    path: str = ''
    sha256: str = ''
    scored_windows: list = None   # [(start_s, end_s)], end exclusive; None = whole input
    direction_names: dict = None

    def signed(self, x, y):
        """q = (Bx-Ax)(py-Ay) - (By-Ay)(px-Ax) (protocol, Events)."""
        (ax, ay), (bx, by) = self.a, self.b
        return (bx - ax) * (y - ay) - (by - ay) * (x - ax)

    @property
    def length(self):
        return float(np.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1]))


def _line_from_record(rec, input_w, input_h, set_name, path, digest):
    try:
        w, h = int(rec['width']), int(rec['height'])
        sign = int(rec['in_side_sign'])
    except (KeyError, TypeError, ValueError) as e:
        raise PipelineError(f'line file {path} lacks width/height/in_side_sign ({e})') from e
    if sign not in (1, -1):
        raise PipelineError(f'line file {path}: in_side_sign must be +1 or -1, got {sign}')
    if rec.get('finite_segment') is False:
        raise PipelineError(f'line file {path}: only finite segments are supported')
    input_w, input_h = input_w or w, input_h or h
    if (w, h) == (input_w, input_h):
        (ax, ay), (bx, by) = rec['line_pixels']
    else:
        if abs(w / h - input_w / input_h) / (w / h) > 0.01:
            raise PipelineError(f'line file {path} is {w}x{h} but the input is {input_w}x{input_h}: '
                                'different aspect ratio')
        (ax, ay), (bx, by) = [(px * input_w, py * input_h) for px, py in rec['line_normalized']]
    if np.hypot(bx - ax, by - ay) < 1e-6:
        raise PipelineError(f'line file {path}: the two endpoints are the same point')
    windows = rec.get('scored_windows')
    if windows is not None:
        windows = [(float(s), float(e)) for s, e in windows]
        if any(e <= s for s, e in windows):
            raise PipelineError(f'line file {path}: a scored window ends before it starts')
    line = Line(str(rec.get('line_id', 'main')), (float(ax), float(ay)), (float(bx), float(by)), sign,
                int(input_w), int(input_h), str(path), digest, windows, rec.get('direction_names'))
    if set_name == 'ucsd':
        # Owner, 3 Nov 2026 (DEC-112): on UCSD, IN = walking right, towards larger x.
        if abs(line.a[0] - line.b[0]) > 1e-6:
            raise PipelineError(f'UCSD line {line.line_id} must be vertical')
        mid_y = (line.a[1] + line.b[1]) / 2
        right = np.sign(line.signed(line.a[0] + 10.0, mid_y))
        if right != line.in_side_sign:
            raise PipelineError(f'UCSD line {line.line_id}: the IN side must be the larger-x side')
    return line


def load_lines(path, input_w=None, input_h=None, set_name=None):
    """Read a locked line file (DEC-083) or an A8 file holding {"lines": [...]}."""
    path = Path(path)
    if not path.is_file():
        raise PipelineError(f'missing line file {path}')
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        raise PipelineError(f'line file {path} is not JSON ({e})') from e
    digest = sha256(path)
    records = data['lines'] if isinstance(data, dict) and 'lines' in data else [data]
    lines = [_line_from_record(r, input_w, input_h, set_name, path, digest) for r in records]
    ids = [l.line_id for l in lines]
    if len(set(ids)) != len(ids):
        raise PipelineError(f'line file {path} repeats a line_id')
    return lines


# ---------------------------------------------------------------------------- inputs

@dataclass
class Input:
    input_id: str
    set: str
    split: str
    unit_id: str
    fps: float
    n_frames: int
    width: int
    height: int
    line_ids: list
    media_ref: str = ''


INPUT_FIELDS = ('input_id', 'set', 'split', 'unit_id', 'fps', 'n_frames', 'width', 'height',
                'line_ids', 'media_ref')


def read_inputs(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        missing = [k for k in INPUT_FIELDS if k not in r]
        if missing:
            raise PipelineError(f'inputs table {path} lacks columns {missing}')
        out.append(Input(r['input_id'], r['set'], r['split'], r['unit_id'], float(r['fps']),
                         int(r['n_frames']), int(r['width']), int(r['height']),
                         [x for x in r['line_ids'].split(';') if x], r['media_ref']))
    return out


def write_inputs(path, inputs):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(INPUT_FIELDS)
        for i in inputs:
            w.writerow([i.input_id, i.set, i.split, i.unit_id, f'{i.fps:g}', i.n_frames, i.width,
                        i.height, ';'.join(i.line_ids), i.media_ref])


def cctv_inputs(clips_csv, set_name, width, height, clips_dir=None):
    """Adapter for the locked CCTV clip files (DEC-084/109).

    The frame rate is frames / duration_s and must be 10 (DEC-066; owner, 3 Nov 2026).
    """
    with open(clips_csv, newline='') as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        fps = int(r['frames']) / float(r['duration_s'])
        if abs(fps - 10.0) > 1e-6:
            raise PipelineError(f"{r['clip_id']}: frames / duration_s = {fps:.4f}, not 10 FPS (DEC-066)")
        media = str(Path(clips_dir) / f"{r['clip_id']}.mp4") if clips_dir else ''
        out.append(Input(r['clip_id'], set_name, r['split'], r['source_id'], 10.0, int(r['frames']),
                         int(width), int(height), ['main'], media))
    return out


def camera2_inputs(clips_dir):
    """The 47 locked Camera 2 test clips (DEC-109), read like Camera 1; clips_dir holds the
    clip videos cut by package 008 (tools/cut_camera2_clips.py)."""
    if sha256(CAMERA2_LINE) != CAMERA2_LINE_SHA256:
        raise PipelineError(f'{CAMERA2_LINE} does not match the line hash in the Camera 2 lock')
    line = json.loads(CAMERA2_LINE.read_text())
    return cctv_inputs(CAMERA2_CLIPS, 'camera2', line['width'], line['height'], clips_dir)


def camera2_label_events():
    """Locked Camera 2 events through the CCTV adapter (no ambiguous column: none, DEC-050)."""
    return cctv_label_events(CAMERA2_EVENTS)


def mot_inputs(set_name='mot17', root=None):
    """MOT17 sequences (FRCNN folder) or MOT20 sequences, with their own frame rate and size.

    MOT17 halves are cut with mot17_half_range (DEC-112); half 2 tunes trackers, half 1 is a
    diagnostic (DEC-115). MOT20 (four training sequences, no detector suffix) is a diagnostic.
    """
    if set_name == 'mot17':
        root, pattern, suffix = Path(root or MOT17_ROOT), 'MOT17-*-FRCNN', '-FRCNN'
    elif set_name == 'mot20':
        root, pattern, suffix = Path(root or MOT20_ROOT), 'MOT20-*', ''
    else:
        raise PipelineError(f'unknown MOT set {set_name!r}')
    out = []
    for seq in sorted(p for p in root.glob(pattern) if p.is_dir()):
        info = dict(l.split('=', 1) for l in (seq / 'seqinfo.ini').read_text().splitlines() if '=' in l)
        n = int(info['seqLength'])
        name = seq.name.replace(suffix, '') if suffix else seq.name
        out.append(Input(name, set_name, 'train', name, float(info['frameRate']), n, int(info['imWidth']),
                         int(info['imHeight']), [], str(seq)))
    return out


def camera1_inputs(split=None):
    """Locked Camera 1 clips (DEC-084) of one split, or all; sized by the locked line."""
    line = json.loads(CAMERA1_LINE.read_text())
    inputs = cctv_inputs(CAMERA1_CLIPS, 'camera1', line['width'], line['height'], CAMERA1_CLIP_DIR)
    return [i for i in inputs if split in (None, 'all') or i.split == split]


def mot17_half_range(n_frames, half):
    """0-based frame range [start, stop) of a ByteTrack half (convert_mot17_to_coco.py)."""
    cut = n_frames // 2 + 1          # first half holds 1-based frames 1 .. N//2 + 1
    if half == 1:
        return 0, cut
    if half == 2:
        return cut, n_frames
    raise ValueError('half must be 1 or 2')


# ---------------------------------------------------------------------------- labels

LABEL_FIELDS = ('input_id', 'line_id', 'event_id', 'direction', 'time_s', 'frame', 'ambiguous', 'note')


def read_label_events(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if r['direction'] not in ('IN', 'OUT'):
            raise PipelineError(f"label {r.get('event_id')}: direction must be IN or OUT")
        out.append({'input_id': r['input_id'], 'line_id': r.get('line_id') or 'main',
                    'event_id': r['event_id'], 'direction': r['direction'], 'time_s': float(r['time_s']),
                    'frame': int(r['frame']) if r.get('frame') not in (None, '') else None,
                    'ambiguous': int(r.get('ambiguous') or 0), 'note': r.get('note', '')})
    return out


def cctv_label_events(events_csv):
    """Adapter for the locked CCTV event files: no ambiguous column means none (DEC-050)."""
    with open(events_csv, newline='') as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        if r['direction'] not in ('IN', 'OUT'):
            raise PipelineError(f"event {r['event_id']}: direction must be IN or OUT")
        out.append({'input_id': r['clip_id'], 'line_id': 'main', 'event_id': r['event_id'],
                    'direction': r['direction'], 'time_s': float(r['clip_timestamp_s']),
                    'frame': int(r['frame_id']), 'ambiguous': int(r.get('ambiguous') or 0),
                    'note': r.get('note', '')})
    return out


def write_label_events(path, events):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        w.writeheader()
        for e in events:
            w.writerow({k: e.get(k, '') for k in LABEL_FIELDS})


# ---------------------------------------------------------------------------- guard

def check_not_frozen(set_names=(), paths=(), final_run_record=None):
    """Refuse frozen final-test inputs unless a final-run record is given (FR-005)."""
    hits = sorted({s for s in set_names if s in FROZEN_SETS})
    hits += sorted({str(p) for p in paths if any(part in str(p) for part in FROZEN_PATH_PARTS)})
    if not hits:
        return None
    if not final_run_record:
        raise PipelineError(f'frozen final-test input refused: {hits}. Camera 2, UCSD and '
                            'Grand Central need --final-run-record (A12).')
    rec_path = Path(final_run_record)
    if not rec_path.is_file():
        raise PipelineError(f'final-run record not found: {rec_path}')
    try:
        rec = json.loads(rec_path.read_text())
    except json.JSONDecodeError as e:
        raise PipelineError(f'final-run record is not JSON: {e}') from e
    if rec.get('final_run') is not True:
        raise PipelineError('final-run record lacks "final_run": true')
    return {'final_run_record': str(rec_path), 'sha256': sha256(rec_path), 'refused_without_it': hits}


# ---------------------------------------------------------------------------- writers

def new_dir(path):
    """Create an output folder; refuse an existing non-empty one (FR-027)."""
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise PipelineError(f'output folder exists and is not empty: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=_jsonable) + '\n')


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f'not JSON serialisable: {type(o)}')


TRACK_COLUMNS = ('frame', 'track_id', 'x1', 'y1', 'x2', 'y2', 'score')


def round_tracks(rows):
    """Round to what the MOT file stores, so saved and in-memory tracks are identical."""
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 7)
    rows[:, 2:6] = np.round(rows[:, 2:6], 2)
    rows[:, 6] = np.round(rows[:, 6], 5)
    return rows


def write_mot(path, rows, frame_base=1):
    """MOTChallenge rows: frame,id,x,y,w,h,score,-1,-1,-1 (1-based frames)."""
    rows = round_tracks(rows)
    order = np.lexsort((rows[:, 1], rows[:, 0]))
    with open(path, 'w') as f:
        for r in rows[order]:
            x1, y1, x2, y2 = r[2:6]
            f.write(f'{int(r[0]) + frame_base},{int(r[1])},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},'
                    f'{r[6]:.5f},-1,-1,-1\n')


def read_mot(path, frame_base=1):
    """Read MOTChallenge tracks back to rows (frame0, id, x1, y1, x2, y2, score)."""
    if os.path.getsize(path) == 0:
        return np.zeros((0, 7))
    a = np.loadtxt(path, delimiter=',', ndmin=2)
    out = np.zeros((len(a), 7))
    out[:, 0] = a[:, 0] - frame_base
    out[:, 1] = a[:, 1]
    out[:, 2:4] = a[:, 2:4]
    out[:, 4:6] = a[:, 2:4] + a[:, 4:6]
    out[:, 6] = a[:, 6]
    return round_tracks(out)


EVENT_FIELDS = ('input_id', 'line_id', 'event_id', 'track_id', 'direction', 'crossing_frame',
                'crossing_time_s', 'confirm_frame', 'confirm_time_s', 'rule')


def write_events(path, events):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=EVENT_FIELDS)
        w.writeheader()
        for e in events:
            row = dict(e)
            for k in ('crossing_frame', 'crossing_time_s', 'confirm_frame', 'confirm_time_s'):
                row[k] = f'{float(e[k]):.6f}'
            w.writerow({k: row[k] for k in EVENT_FIELDS})


def read_events(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ('crossing_frame', 'crossing_time_s', 'confirm_frame', 'confirm_time_s'):
            r[k] = float(r[k])
        r['track_id'] = int(r['track_id'])
    return rows


def run_record(command, **fields):
    """Fields every run record carries (FR-025), plus the caller's."""
    rec = {'command': command, 'code_sha256': code_sha256(), 'git_commit': git_revision(),
           'package_dir': str(PKG_DIR.relative_to(ROOT)), 'versions': package_versions(),
           'host': platform.node(), 'seed': 42, 'time': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    rec.update(fields)
    return rec
