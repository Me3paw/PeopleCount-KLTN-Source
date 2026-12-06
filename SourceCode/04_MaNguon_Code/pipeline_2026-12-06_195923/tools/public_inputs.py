"""A8 (specs/005-public-test-inputs): UCSD and Grand Central as frozen test inputs.

Converts Ma and Chan's CityU Line Counting ground truth (TCSVT 2016; readme v1.0) into the
inputs table, line file and label events of package 004 (contracts/files.md), verifies the
counts against the paper and EVD-010/012, writes hashes for the A4 frozen manifest and checks
that the frozen-set guard refuses both sets.

Boundary (FR-010): only annotation files, line files and media metadata are read. No frame is
decoded for a model and no detector, tracker, counter or scorer runs on UCSD or Grand Central.

Rules (research.md):
- cgt_s_all*.mat holds two per-frame count arrays, one per direction; a count of n at a frame
  gives n label events. Block k covers original frames 2000k+1 .. 2000k+2000 (1-based, R1).
- Frame coordinates: roi + local - 1.5 in continuous 0-based pixels (MATLAB pixel p has its
  centre at p - 0.5; roix is 1-based), from lx/ly, not the rotated rlx/rly (R3).
- IN = direction index 0 = the crossing that ends on the q < 0 side for A = (lx1, ly1),
  B = (lx2, ly2), so in_side_sign = -1; checked against the walker tracks; on UCSD this is
  walking right (R4).
- UCSD: 10 FPS, time (f-1)/10. Grand Central: time (f-1)/25 in original time, mirror frame
  round((f-1) x 23/25) (DEC-062); no other offset or shift (DEC-070/116) (R5).
- Grand Central input spans mirror frames 0-7589 (330 s): the annotated 320 s plus 10 s (R6).
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import scipy
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from peoplecount import io  # noqa: E402

SRC = io.ROOT / '03_DuLieu/public/ucsd_linecount_2026-10-25'
GCV = io.ROOT / '03_DuLieu/public/grandcentral_2026-10-25'
ANN = 'Line Counting Data'
IN_SIDE_SIGN = -1                       # IN = direction index 0 (research R4)

UCSD = {'input_id': 'UCSD_vidf1_33', 'fps': 10.0, 'frames': 2000, 'width': 238, 'height': 158,
        'windows': [[0.0, 59.9], [139.9, 200.0]],            # frames 1-599 and 1400-2000
        'expect_all': (89, 61), 'expect_test': (47, 40)}     # EVD-010, Ma and Chan
GC = {'input_id': 'GC_mirror', 'fps': 23.0, 'orig_fps': 25.0, 'width': 720, 'height': 480,
      'mirror_frames': 46009, 'span_frames': 7590, 'blocks': 4, 'sha256_prefix': '01e8f5c5',
      'windows': {'L1': [[0, 80], [120, 320]], 'L2': [[0, 80], [120, 320]], 'L3': [[0, 80], [120, 320]],
                  'L4': [[0, 80], [120, 320]], 'L5': [[0, 80], [100, 120], [140, 320]],
                  'L6': [[0, 80], [100, 140], [160, 320]], 'L7': [[0, 160], [200, 320]],
                  'L8': [[0, 160], [200, 320]]},
      'expect': {'L1': (238, 221), 'L2': (111, 276), 'L3': (50, 146), 'L4': (543, 35),
                 'L5': (13, 186), 'L6': (125, 223), 'L7': (63, 8), 'L8': (99, 13)}}
DIRS = ('IN', 'OUT')


class Mismatch(io.PipelineError):
    pass


# ---------------------------------------------------------------------------- readers

def read_cgt(path):
    """Two per-frame count arrays (direction index 0 and 1) from a cgt_s_all*.mat."""
    c = sio.loadmat(path, squeeze_me=True)['cgt_s_all']
    arrays = [np.asarray(c[k]).astype(int).ravel() for k in range(2)]
    if len(arrays[0]) != len(arrays[1]):
        raise Mismatch(f'{path}: direction arrays differ in length')
    return arrays


def read_line_info(path):
    li = sio.loadmat(path, squeeze_me=True, struct_as_record=False)['lineInfo']
    out = {k: getattr(li, k) for k in ('roix', 'roiy', 'theta', 'lx', 'ly', 'rlx', 'rly', 'roiw', 'roih')
           if hasattr(li, k)}
    return {k: (np.asarray(v).astype(float).tolist() if np.ndim(v) else float(v)) for k, v in out.items()}


def png_header(path):
    """(width, height, bit depth, colour type) from the IHDR chunk, without decoding pixels."""
    with open(path, 'rb') as f:
        head = f.read(33)
    if head[:8] != b'\x89PNG\r\n\x1a\n' or head[12:16] != b'IHDR':
        raise Mismatch(f'{path} is not a PNG')
    w, h, depth, colour = struct.unpack('>IIBB', head[16:26])
    return w, h, depth, colour


def ffprobe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_packets',
                          '-show_entries', 'stream=width,height,r_frame_rate,nb_read_packets',
                          '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    s = json.loads(out.stdout)['streams'][0]
    num, den = (int(x) for x in s['r_frame_rate'].split('/'))
    return {'width': int(s['width']), 'height': int(s['height']), 'fps': num / den,
            'frames': int(s['nb_read_packets'])}


def tool_versions():
    v = subprocess.run(['ffprobe', '-version'], capture_output=True, text=True).stdout.splitlines()
    return {'scipy': scipy.__version__, 'ffprobe': v[0] if v else 'unknown'}


# ---------------------------------------------------------------------------- builders

def frame_coords(roi, local):
    """MATLAB 1-based ROI-local position -> continuous 0-based frame pixel (research R3)."""
    return float(roi) + float(local) - 1.5


def line_record(line_id, info, width, height, windows, direction_names, source):
    a = (frame_coords(info['roix'], info['lx'][0]), frame_coords(info['roiy'], info['ly'][0]))
    b = (frame_coords(info['roix'], info['lx'][1]), frame_coords(info['roiy'], info['ly'][1]))
    return {'line_id': line_id, 'width': width, 'height': height,
            'line_pixels': [list(a), list(b)],
            'line_normalized': [[a[0] / width, a[1] / height], [b[0] / width, b[1] / height]],
            'finite_segment': True, 'in_side_sign': IN_SIDE_SIGN,
            'scored_windows': windows, 'direction_names': direction_names, 'source': source}


def events_from_counts(input_id, line_id, arrays, frame_offset, time_of, frame_of, note_of):
    """One label row per counted crossing; arrays[k][i] people crossed at original frame f."""
    out = []
    for k, d in enumerate(DIRS):
        for i in np.nonzero(arrays[k])[0]:
            f = frame_offset + int(i) + 1
            for _ in range(int(arrays[k][i])):
                out.append({'input_id': input_id, 'line_id': line_id, 'direction': d,
                            'time_s': round(time_of(f), 6), 'frame': frame_of(f), 'ambiguous': 0,
                            'note': note_of(f), '_orig_frame': f})
    return out


def in_windows(t, windows):
    return any(s <= t < e for s, e in windows)


def number(events):
    events.sort(key=lambda e: (e['line_id'], e['time_s'], e['direction'], e['_orig_frame']))
    per = {}
    for e in events:
        per[e['line_id']] = per.get(e['line_id'], 0) + 1
        e['event_id'] = f"{e['input_id']}_{e['line_id']}_{per[e['line_id']]:04d}"
    return events


def counts(events, windows_of):
    table = {}
    for e in events:
        row = table.setdefault(e['line_id'], {'all': {'IN': 0, 'OUT': 0}, 'scored': {'IN': 0, 'OUT': 0}})
        row['all'][e['direction']] += 1
        if in_windows(e['time_s'], windows_of[e['line_id']]):
            row['scored'][e['direction']] += 1
    return table


def edge_report(events, windows_of, fps):
    """Events within one processed frame of a window edge (spec edge cases)."""
    near = []
    for e in events:
        for s, t in windows_of[e['line_id']]:
            if min(abs(e['time_s'] - s), abs(e['time_s'] - t)) <= 1.0 / fps:
                near.append({'event_id': e['event_id'], 'time_s': e['time_s'], 'window': [s, t]})
    return near


def write_outputs(out, inp, lines, events):
    io.write_inputs(out / 'inputs.csv', [inp])
    io.write_json(out / 'lines.json', {'lines': lines})
    io.write_label_events(out / 'labels.csv', events)


def round_trip(out, set_name, inp, lines, events):
    """The package's own readers load the files unchanged (FR-011)."""
    (back,) = io.read_inputs(out / 'inputs.csv')
    if back != inp:
        raise Mismatch(f'inputs.csv reads back as {back}, wrote {inp}')
    loaded = io.load_lines(out / 'lines.json', inp.width, inp.height, set_name)
    if [l.line_id for l in loaded] != [l['line_id'] for l in lines]:
        raise Mismatch('lines.json line ids do not read back')
    for l, rec in zip(loaded, lines):
        if [list(l.a), list(l.b)] != rec['line_pixels'] or l.in_side_sign != rec['in_side_sign'] \
                or [list(w) for w in l.scored_windows] != [list(map(float, w)) for w in rec['scored_windows']]:
            raise Mismatch(f'line {l.line_id} does not read back unchanged')
    labels = io.read_label_events(out / 'labels.csv')
    if len(labels) != len(events) or any(
            (a['event_id'], a['direction'], a['line_id'], a['frame']) != (b['event_id'], b['direction'], b['line_id'], b['frame'])
            or abs(a['time_s'] - b['time_s']) > 1e-9 for a, b in zip(labels, events)):
        raise Mismatch('labels.csv does not read back unchanged')
    return {'inputs': 1, 'lines': len(loaded), 'labels': len(labels)}


def guard(set_name, media_ref):
    """The frozen-set guard must refuse this set without a final-run record (FR-011)."""
    try:
        io.check_not_frozen([set_name], [media_ref])
    except io.PipelineError as e:
        return str(e)
    raise Mismatch(f'{set_name} was not refused without a final-run record')


def finish(out, set_name, sources, inp, lines, events, extra):
    rt = round_trip(out, set_name, inp, lines, events)
    refused = guard(set_name, inp.media_ref)
    outputs = sorted(p for p in out.iterdir() if p.name not in ('conversion.json', 'SHA256SUMS'))
    rec = io.run_record('public-inputs', set=set_name, sources={str(Path(p).relative_to(io.ROOT)): io.sha256(p)
                                                                for p in sources},
                        outputs={p.name: io.sha256(p) for p in outputs}, tools=tool_versions(),
                        round_trip=rt, guard_refusal=refused, models_run='none',
                        boundary='annotation files, line files and media metadata only (FR-010)', **extra)
    io.write_json(out / 'conversion.json', rec)
    files = sorted(p for p in out.iterdir() if p.name != 'SHA256SUMS')
    (out / 'SHA256SUMS').write_text(''.join(f'{io.sha256(p)}  ./{p.name}\n' for p in files))
    return rec


def _strip(events):
    return [{k: v for k, v in e.items() if not k.startswith('_')} for e in events]


# ---------------------------------------------------------------------------- UCSD

def ucsd_frames(src):
    vid = Path(src) / 'video' / 'vidf'
    paths = [vid / f'vidf1_33_{b:03d}.y' / f'vidf1_33_{b:03d}_f{k:03d}.png' for b in range(10) for k in range(1, 201)]
    for b in range(10):
        folder = vid / f'vidf1_33_{b:03d}.y'
        listed = sorted(p.name for p in folder.glob('*.png'))
        want = [f'vidf1_33_{b:03d}_f{k:03d}.png' for k in range(1, 201)]
        if listed != want:
            raise Mismatch(f'{folder}: expected the 200 frames f001-f200, found {len(listed)}')
    return paths


def convert_ucsd(out, src=SRC):
    out = io.new_dir(Path(out).resolve())
    src = Path(src).resolve()
    ann = src / ANN / 'UCSD'
    info = read_line_info(ann / 'lineInfo.mat')
    arrays = read_cgt(ann / 'cgt_s_all.mat')
    if len(arrays[0]) != UCSD['frames']:
        raise Mismatch(f"UCSD ground truth covers {len(arrays[0])} frames, expected {UCSD['frames']}")
    frames = ucsd_frames(src)
    headers = {png_header(p) for p in frames}
    if {(w, h) for w, h, _, _ in headers} != {(UCSD['width'], UCSD['height'])}:
        raise Mismatch(f'UCSD frame sizes {headers}')
    with open(out / 'frames.csv', 'w') as f:
        f.write('frame,path,sha256\n')
        for k, p in enumerate(frames):
            f.write(f'{k},{p.relative_to(io.ROOT)},{io.sha256(p)}\n')
    names = {'IN': 'index 0, walking right', 'OUT': 'index 1, walking left'}
    line = line_record('UCSD', info, UCSD['width'], UCSD['height'], UCSD['windows'], names,
                       {'file': str((ann / 'lineInfo.mat').relative_to(io.ROOT)), 'lineInfo': info})
    fps = UCSD['fps']
    events = number(events_from_counts(UCSD['input_id'], 'UCSD', arrays, 0, lambda f: (f - 1) / fps,
                                       lambda f: f - 1, lambda f: f'orig_frame={f}'))
    c = counts(events, {'UCSD': UCSD['windows']})['UCSD']
    got_all = (c['all']['IN'], c['all']['OUT'])
    got_test = (c['scored']['IN'], c['scored']['OUT'])
    if got_all != UCSD['expect_all'] or got_test != UCSD['expect_test']:
        raise Mismatch(f"UCSD counts all {got_all} test {got_test}; expected {UCSD['expect_all']} "
                       f"and {UCSD['expect_test']} (EVD-010, Ma and Chan)")
    inp = io.Input(UCSD['input_id'], 'ucsd', 'test', UCSD['input_id'], fps, UCSD['frames'], UCSD['width'],
                   UCSD['height'], ['UCSD'], str((out / 'frames.csv').relative_to(io.ROOT)))
    write_outputs(out, inp, [line], _strip(events))
    return finish(out, 'ucsd', [ann / 'lineInfo.mat', ann / 'cgt_s_all.mat'], inp, [line], _strip(events), {
        'counts': {'UCSD': c}, 'expected': {'all': UCSD['expect_all'], 'test': UCSD['expect_test']},
        'png_headers': [list(h) for h in sorted(headers)], 'frames_listed': len(frames),
        'edge_events': edge_report(events, {'UCSD': UCSD['windows']}, fps),
        'mapping': 'label time (f-1)/10 s, frame f-1; windows = frames 1-599 and 1400-2000',
        'coordinates': 'roi + local - 1.5 (research R3)', 'in_side': 'IN = index 0 = walking right'})


# ---------------------------------------------------------------------------- Grand Central

def mirror_frame(f):
    return int(round((f - 1) * GC['fps'] / GC['orig_fps']))


def convert_grandcentral(out, src=SRC, video=None):
    out = io.new_dir(Path(out).resolve())
    video = Path(video or GCV / 'grandcentral.avi').resolve()
    sums = (video.parent / 'SHA256SUMS').read_text() if (video.parent / 'SHA256SUMS').is_file() else ''
    digest = io.sha256(video)
    if not digest.startswith(GC['sha256_prefix']) or (sums and digest not in sums):
        raise Mismatch(f'{video}: SHA-256 {digest} does not match EVD-012 / SHA256SUMS')
    meta = ffprobe(video)
    if (meta['width'], meta['height'], meta['frames']) != (GC['width'], GC['height'], GC['mirror_frames']) \
            or abs(meta['fps'] - GC['fps']) > 1e-6:
        raise Mismatch(f'{video}: {meta}, expected 720x480, 23 FPS, 46,009 frames (EVD-012)')
    root = Path(src).resolve() / ANN / 'Grand Central'
    lines, events, sources = [], [], []
    names = {'IN': 'index 0', 'OUT': 'index 1'}
    for k in range(1, 9):
        lid = f'L{k}'
        folder = root / f'grandcentral_{lid}'
        info = read_line_info(folder / f'lineInfo_{lid}.mat')
        sources.append(folder / f'lineInfo_{lid}.mat')
        lines.append(line_record(lid, info, GC['width'], GC['height'], GC['windows'][lid], names,
                                 {'file': str((folder / f'lineInfo_{lid}.mat').relative_to(io.ROOT)), 'lineInfo': info}))
        for b in range(GC['blocks']):
            p = folder / f'cgt_s_all_{b:03d}.mat'
            sources.append(p)
            arrays = read_cgt(p)
            if len(arrays[0]) != 2000:
                raise Mismatch(f'{p}: {len(arrays[0])} frames, expected 2000')
            events += events_from_counts(GC['input_id'], lid, arrays, 2000 * b,
                                         lambda f: (f - 1) / GC['orig_fps'], mirror_frame,
                                         lambda f: f'orig_frame={f};mirror_frame={mirror_frame(f)}')
    events = number(events)
    c = counts(events, GC['windows'])
    bad = {lid: (c[lid]['all']['IN'], c[lid]['all']['OUT']) for lid in GC['expect']
           if (c[lid]['all']['IN'], c[lid]['all']['OUT']) != GC['expect'][lid]}
    total = sum(v['all']['IN'] + v['all']['OUT'] for v in c.values())
    if bad or total != 2350:
        raise Mismatch(f'Grand Central counts differ from the annotation sums: {bad}, total {total}')
    late = [e for e in events if e['frame'] >= GC['span_frames']]
    if late:
        raise Mismatch(f'{len(late)} labels fall at or after mirror frame {GC["span_frames"]}')
    inp = io.Input(GC['input_id'], 'grandcentral', 'test', GC['input_id'], GC['fps'], GC['span_frames'],
                   GC['width'], GC['height'], list(GC['windows']), str(video.relative_to(io.ROOT)))
    write_outputs(out, inp, lines, _strip(events))
    return finish(out, 'grandcentral', sources + [video], inp, lines, _strip(events), {
        'counts': c, 'expected_all': GC['expect'], 'total': total, 'mirror': meta,
        'span': {'frames': GC['span_frames'], 'seconds': GC['span_frames'] / GC['fps'],
                 'reason': 'annotated 320 s plus 10 s for confirmation (research R6)'},
        'edge_events': edge_report(events, GC['windows'], GC['fps']),
        'mapping': 'label time (f-1)/25 s (original time); mirror frame round((f-1)*23/25) (DEC-062); '
                   'no other offset (DEC-070)',
        'coordinates': 'roi + local - 1.5 from lx/ly (research R3)', 'in_side': 'IN = index 0 (research R4)'})


# ---------------------------------------------------------------------------- CLI

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--set', required=True, choices=('ucsd', 'grandcentral'))
    p.add_argument('--out', required=True, help='new folder, e.g. 03_DuLieu/public/processed/<set>_<stamp>')
    p.add_argument('--source', default=str(SRC), help='Ma and Chan line-counting extraction (EVD-010)')
    p.add_argument('--video', help='Grand Central mirror (default: EVD-012 copy)')
    a = p.parse_args(argv)
    try:
        if a.set == 'ucsd':
            rec = convert_ucsd(a.out, a.source)
        else:
            rec = convert_grandcentral(a.out, a.source, a.video)
    except io.PipelineError as e:
        print(f'refused: {e}', file=sys.stderr)
        return 1
    print(a.out)
    print(json.dumps(rec['counts'], sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
