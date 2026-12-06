"""A14 demo and censored copies (specs/008-freeze-final-run, US6; FR-017-FR-019; DEC-046).

demo: runs a frozen preset (RT or Acc, from the frozen presets and 240 choices) on a local
video with a drawn finite line through the package's video mode, then renders an annotated
H.264 MP4: boxes with track IDs, the line with its inside side, and the counters IN, OUT,
Visible now, net flow since start (IN - OUT), estimated inside and processing FPS.
- An event is shown from its confirmation frame (when the counter could know it).
- Visible now is the number of tracked boxes on the frame.
- Estimated inside (DEC-046, demo only, unvalidated, no occupancy claim): the tracked boxes on
  the inside side of the line on the first processed frame, plus net flow. With T0/T1 these are
  the detections at the tracker's confidence (every such box starts a track at once); with
  T2-T4 the boxes above the high threshold. The plain side of the box centre, no dead band.
censor: from the saved predictions of a demo run (its tracks), every box enlarged by 10% on
each side is filled solid on every frame (full-body censorship); frames where predictions drop
out between frames that have them are listed for the owner's review (H8). Censored copies stay
local until that review.
"""
import json
from pathlib import Path
import subprocess

import numpy as np

from . import config, io, video

FROZEN = io.ROOT / '05_KetQuaThucNghiem'
PRESETS = FROZEN / 'presets_2026-11-03_234339' / 'presets.json'
CHOICES = FROZEN / 'tuning_stage2_2026-11-03_233453' / 'config_choices.json'
NOTE = 'estimated inside: demo only, unvalidated, no occupancy claim (DEC-046)'


def preset_config(preset):
    if preset not in ('RT', 'Acc'):
        raise io.PipelineError(f'the demo runs the frozen presets RT or Acc only, not {preset!r}')
    name = json.loads(PRESETS.read_text())[preset]['name']
    return name, config.validate(json.loads(CHOICES.read_text())[name]['configuration'])


def _writer(path, fps, width, height):
    return subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}',
                             '-r', f'{fps:g}', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
                             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)


def _frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    f = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        yield f, img
        f += 1
    cap.release()


def _by_frame(rows):
    out = {}
    for r in np.asarray(rows, float).reshape(-1, 7):
        out.setdefault(int(r[0]), []).append(r)
    return out


def inside_count(boxes, line):
    """People on the inside side by the plain side of the box centre (no dead band)."""
    n = 0
    for r in boxes:
        cx, cy = (r[2] + r[4]) / 2, (r[3] + r[5]) / 2
        q = line.signed(cx, cy)
        n += q != 0 and np.sign(q) == line.in_side_sign
    return int(n)


def counters_over_time(events, n_frames):
    """Cumulative IN and OUT per frame, each event counted from its confirmation frame."""
    ins, outs = np.zeros(n_frames, int), np.zeros(n_frames, int)
    for e in events:
        f = min(n_frames - 1, int(np.ceil(float(e['confirm_frame']))))
        (ins if e['direction'] == 'IN' else outs)[f:] += 1
    return ins, outs


def run(video_path, line_path, preset, out_dir, device=0, set_name='camera1', *, display_resolution=False):
    import cv2
    name, cfg = preset_config(preset)
    out = io.new_dir(out_dir)
    _, rec, events, rows = video.run_video(cfg, video_path, line_path, out / 'run', set_name=set_name, device=device)
    lines = io.load_lines(line_path, rec['width'], rec['height'], set_name)
    line = lines[0]
    by = _by_frame(rows)
    n = rec['frames']
    ins, outs = counters_over_time(events, n)
    first = min(by) if by else 0
    inside0 = inside_count(by.get(first, []), line)
    fps_text = f"{rec['wall_fps']:.1f}" if rec.get('wall_fps') else 'n/a'
    display = None
    if display_resolution:
        from .demo_display import Display
        display = Display(rec['width'], rec['height'])
    width, height = (display.width, display.height) if display else (rec['width'], rec['height'])
    w = _writer(out / f'{Path(video_path).stem}_{preset}.mp4', rec['fps'], width, height)
    a = tuple(int(v) for v in line.a)
    b = tuple(int(v) for v in line.b)
    scale = rec['height'] / 1080.0                       # text sized for the frame, not fixed pixels
    font = cv2.FONT_HERSHEY_SIMPLEX
    # "inside" label: a point 60 px from the line's midpoint on its inside side
    mx, my = (line.a[0] + line.b[0]) / 2, (line.a[1] + line.b[1]) / 2
    nx, ny = -(line.b[1] - line.a[1]), line.b[0] - line.a[0]
    norm = float(np.hypot(nx, ny)) or 1.0
    nx, ny = nx / norm, ny / norm
    if np.sign(line.signed(mx + nx, my + ny)) != line.in_side_sign:
        nx, ny = -nx, -ny
    label_at = (int(mx + 60 * scale * nx), int(my + 60 * scale * ny))
    for f, img in _frames(video_path):
        if f >= n:
            break
        if display:
            current = display.result(img, by.get(f, []), line, int(ins[f]), int(outs[f]),
                                     int(inside0 + ins[f] - outs[f]), f'{preset}: {name}', fps_text)
            w.stdin.write(current.tobytes())
            continue
        for r in by.get(f, []):
            x1, y1, x2, y2 = (int(v) for v in r[2:6])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 255), max(2, int(3 * scale)))
            tid = f'#{int(r[1])}'
            (tw, th), _ = cv2.getTextSize(tid, font, 1.0 * scale, 2)
            cv2.rectangle(img, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), (0, 200, 255), -1)
            cv2.putText(img, tid, (x1 + 4, max(th, y1 - 6)), font, 1.0 * scale, (0, 0, 0), 2)
        cv2.line(img, a, b, (0, 0, 255), max(3, int(4 * scale)))
        cv2.putText(img, 'inside', label_at, font, 0.9 * scale, (0, 0, 255), 2)
        net = int(ins[f] - outs[f])
        text = [f'{preset}: {name}', f'IN {ins[f]}   OUT {outs[f]}   net flow {net:+d}',
                f'Visible now {len(by.get(f, []))}   estimated inside* {inside0 + net}', f'processing {fps_text} FPS',
                '* ' + NOTE]
        sizes = [1.1, 1.1, 1.1, 0.9, 0.7]
        h_line = int(44 * scale)
        panel_h = h_line * len(text) + int(20 * scale)
        panel_w = int(900 * scale)
        y0 = rec['height'] - panel_h - int(20 * scale)
        roi = img[y0:y0 + panel_h, int(20 * scale):int(20 * scale) + panel_w]
        roi[:] = (roi * 0.35).astype(np.uint8)            # dark panel, away from the camera's own clock
        for k, (t, sz) in enumerate(zip(text, sizes)):
            cv2.putText(img, t, (int(36 * scale), y0 + int(40 * scale) + h_line * k), font, sz * scale, (255, 255, 255), 2)
        w.stdin.write(img.tobytes())
    w.stdin.close()
    if w.wait() != 0:
        raise io.PipelineError('ffmpeg could not write the annotated video')
    counts = {'preset': preset, 'configuration': name, 'video': str(video_path), 'frames': n, 'fps': rec['fps'],
              'IN': int(ins[-1]) if n else 0, 'OUT': int(outs[-1]) if n else 0,
              'net_flow': int(ins[-1] - outs[-1]) if n else 0, 'inside_on_first_frame': inside0,
              'estimated_inside_end': inside0 + (int(ins[-1] - outs[-1]) if n else 0), 'note': NOTE,
              'wall_fps': rec.get('wall_fps'), 'processing_fps': rec.get('processing_fps'),
              'latency_ms': rec.get('latency_ms'), 'gpu': rec.get('gpu'), 'events': len(events)}
    io.write_json(out / 'counts.json', counts)
    return out, counts


def censor(run_dir, video_path, out_dir, margin=0.10):
    """Full-body censorship from the saved predictions of a demo run (no new inference)."""
    import cv2
    run_dir, out = Path(run_dir), io.new_dir(out_dir)
    rows = io.read_mot(run_dir / f'{Path(video_path).stem}.txt')
    by = _by_frame(rows)
    rec = json.loads((run_dir / 'run.json').read_text())
    n, wd, ht = rec['frames'], rec['width'], rec['height']
    w = _writer(out / f'{Path(video_path).stem}_censored.mp4', rec['fps'], wd, ht)
    covered = 0
    for f, img in _frames(video_path):
        if f >= n:
            break
        for r in by.get(f, []):
            x1, y1, x2, y2 = r[2:6]
            mx, my = margin * (x2 - x1), margin * (y2 - y1)
            img[max(0, int(y1 - my)):min(ht, int(np.ceil(y2 + my))), max(0, int(x1 - mx)):min(wd, int(np.ceil(x2 + mx)))] = 0
            covered += 1
        w.stdin.write(img.tobytes())
    w.stdin.close()
    if w.wait() != 0:
        raise io.PipelineError('ffmpeg could not write the censored video')
    present = sorted(by)
    gaps = [f for f in range(n) if f not in by and any(p < f for p in present) and any(p > f for p in present)]
    review = {'video': str(video_path), 'frames': n, 'boxes_covered': covered, 'margin': margin,
              'frames_without_predictions_between_frames_with_them': gaps,
              'status': 'awaiting the owner\'s frame-by-frame check (H8); do not share before it',
              'source': 'saved predictions of the demo run (no new inference)'}
    io.write_json(out / 'REVIEW.json', review)
    return out, review
