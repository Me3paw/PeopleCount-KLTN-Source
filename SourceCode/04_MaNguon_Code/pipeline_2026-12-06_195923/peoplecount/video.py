"""Video mode: detect, (fuse), track and count from a video file (FR-026; DEC-082/112).

Detector settings are read unchanged from each detector's frozen cache settings.json, never
typed again here, so video mode matches the caches by construction. D5-D7 run both detectors
and fuse. Per-frame times are recorded after a warm-up; the run record also stores peak GPU
memory (allocated and reserved, reset after warm-up) and each detector's parameters and GFLOPs
at the cache image size. Counting runs on finished tracks (C3-C5's track-end rule needs the end),
so count_ms is the counting pass divided by the number of frames.

A11 (package 007) does the runtime measurement; this package only checks the mode works.
Package 007 adds read_ms (frame decoding) and wall_fps: frames divided by the wall time of
the whole pipeline after warm-up (decode, detect, fuse, track and the counting pass), which
is the speed A11 reports (research R6). processing_fps (without decoding) is kept.
"""
import json
from pathlib import Path
import time

import numpy as np

from . import config, counters, fusion, io, pipeline, timebase, trackers


def detector_sources(detector):
    """(checkpoint, cache settings.json, expected checkpoint sha) per base detector."""
    bases = config.FUSED.get(detector, (detector,))
    out = []
    for b in bases:
        cache = pipeline.CANONICAL_CACHES[b]
        settings = json.loads((cache / 'settings.json').read_text())
        ckpt = io.ROOT / settings['checkpoint']
        out.append({'detector': b, 'checkpoint': ckpt, 'settings_path': cache / 'settings.json',
                    'settings': settings['settings'], 'checkpoint_sha256': settings['checkpoint_sha256']})
    return out


def register_cbam():
    """D2 and D4 checkpoints unpickle the paper-CBAM module (as the cache script does)."""
    import sys
    path = str(io.ROOT / '04_MaNguon_Code/training')
    if path not in sys.path:
        sys.path.insert(0, path)
    from paper_cbam import register
    register()


def _sync(torch, device):
    if device != 'cpu' and torch.cuda.is_available():
        torch.cuda.synchronize()


def run_video(cfg, video_path, line_path, out_dir, set_name='camera1', device=0, warmup=10, sources=None,
              final_run_record=None, max_frames=None):
    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    guard = io.check_not_frozen([set_name], [video_path, line_path], final_run_record)
    out = io.new_dir(out_dir)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise io.PipelineError(f'cannot open video {video_path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not fps or fps <= 0 or width <= 0 or height <= 0:
        raise io.PipelineError(f'{video_path}: unreadable frame rate or size')
    lines = io.load_lines(line_path, width, height, set_name)
    sources = sources or detector_sources(cfg['detector'])
    register_cbam()
    models, model_info = [], []
    for s in sources:
        digest = io.sha256(s['checkpoint'])
        if digest != s['checkpoint_sha256']:
            raise io.PipelineError(f"{s['detector']} checkpoint hash mismatch: {s['checkpoint']}")
        m = YOLO(str(s['checkpoint']))
        run_settings = dict(s['settings'])
        override = None
        if device == 'cpu' and run_settings.get('quantize') == 16:
            # FP16 is the GPU runtime precision (DEC-082); Ultralytics 8.4.124 still runs it on CPU,
            # about 300x slower. CPU runs are software checks only, so they use FP32 and say so.
            run_settings['quantize'] = None
            override = 'quantize 16 -> None (FP32) on CPU'
        models.append((m, run_settings))
        model_info.append({'detector': s['detector'], 'checkpoint': str(s['checkpoint']), 'checkpoint_sha256': digest,
                           'settings': s['settings'], 'settings_sha256': io.sha256(s['settings_path']),
                           'cpu_precision_override': override,
                           'parameters': int(sum(p.numel() for p in m.model.parameters())),
                           'gflops': float(get_flops(m.model, imgsz=s['settings']['imgsz']))})
    tconv = timebase.convert(config.tracker_part(cfg), fps)
    tracker = trackers.make(cfg['tracker'], tconv, width, height)
    timings, rows = [], []
    t_read = time.perf_counter()
    ok, first = cap.read()
    first_read_ms = (time.perf_counter() - t_read) * 1000
    if not ok:
        raise io.PipelineError(f'{video_path}: no frames could be decoded')

    def detect(img):
        res = []
        t0 = time.perf_counter()
        for m, s in models:
            r = m.predict(img, verbose=False, device=device, **s)[0]
            res.append((r.boxes.xyxy.cpu().numpy().astype(np.float64), r.boxes.conf.cpu().numpy().astype(np.float64)))
        _sync(torch, device)
        t1 = time.perf_counter()
        if len(res) == 2:
            xyxy, conf = fusion.fuse_frame(res[0][0], res[0][1], res[1][0], res[1][1], width, height)
        else:
            xyxy, conf = res[0]
        t2 = time.perf_counter()
        return xyxy, conf, (t1 - t0) * 1000, (t2 - t1) * 1000

    for _ in range(max(0, int(warmup))):
        detect(first)
    if device != 'cpu' and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    f, img, read_ms = 0, first, first_read_ms
    t_wall = time.perf_counter()
    while ok:
        xyxy, conf, det_ms, fuse_ms = detect(img)
        t0 = time.perf_counter()
        rows.extend(tracker.step(f, xyxy, conf))
        track_ms = (time.perf_counter() - t0) * 1000
        timings.append((f, det_ms, fuse_ms, track_ms, read_ms))
        f += 1
        if max_frames and f >= max_frames:
            break
        t_read = time.perf_counter()
        ok, img = cap.read()
        read_ms = (time.perf_counter() - t_read) * 1000
    cap.release()
    n_frames = f
    ends = tracker.finish(n_frames - 1)
    rows = io.round_tracks(np.asarray(rows, float).reshape(-1, 7))
    cconv = timebase.convert(config.counter_part(cfg), fps)
    t0 = time.perf_counter()
    events = counters.count(rows, lines, fps, cfg['counter'], cconv, image_height=height, end_frames=ends,
                            input_id=Path(video_path).stem)
    count_ms = (time.perf_counter() - t0) * 1000 / max(1, n_frames)
    wall_s = time.perf_counter() - t_wall + first_read_ms / 1000
    io.write_mot(out / f'{Path(video_path).stem}.txt', rows)
    io.write_events(out / 'events.csv', events)
    with open(out / 'timings.csv', 'w') as fh:
        fh.write('frame,detect_ms,fuse_ms,track_ms,count_ms,read_ms\n')
        for fr, a, b, c, r in timings:
            fh.write(f'{fr},{a:.3f},{b:.3f},{c:.3f},{count_ms:.4f},{r:.3f}\n')
    total = np.array([a + b + c + count_ms for _, a, b, c, _ in timings])
    total_read = np.array([a + b + c + count_ms + r for _, a, b, c, r in timings])
    gpu = {}
    if device != 'cpu' and torch.cuda.is_available():
        gpu = {'name': torch.cuda.get_device_name(0), 'peak_allocated_mb': torch.cuda.max_memory_allocated() / 2 ** 20,
               'peak_reserved_mb': torch.cuda.max_memory_reserved() / 2 ** 20}
    precision = [getattr(m.predictor.args, 'quantize', None) if m.predictor else None for m, _ in models]
    rec = io.run_record('run-video', configuration=cfg, video=str(video_path), video_sha256=io.sha256(video_path),
                        fps=fps, width=width, height=height, frames=n_frames, warmup_frames=warmup, device=str(device),
                        actual_precision=precision, detectors=model_info,
                        parameters_total=sum(m['parameters'] for m in model_info),
                        gflops_total=sum(m['gflops'] for m in model_info), gpu=gpu,
                        settings_converted={'tracker': tconv, 'counter': cconv}, tracker_info=tracker.info(),
                        events=len(events), frozen_guard=guard,
                        lines=[{'line_id': l.line_id, 'path': l.path, 'sha256': l.sha256} for l in lines],
                        latency_ms={'p50': float(np.percentile(total, 50)) if len(total) else None,
                                    'p95': float(np.percentile(total, 95)) if len(total) else None},
                        latency_with_read_ms={'p50': float(np.percentile(total_read, 50)) if len(total) else None,
                                              'p95': float(np.percentile(total_read, 95)) if len(total) else None},
                        wall_s=wall_s, wall_fps=float(n_frames / wall_s) if wall_s > 0 else None,
                        processing_fps=float(1000.0 / total.mean()) if len(total) else None)
    io.write_json(out / 'run.json', rec)
    # Free this run's models before the next one: otherwise their GPU memory stays allocated
    # and every later run's peak memory includes it (seen in the first A11 run, 3 Nov 2026).
    import gc
    models.clear()
    del detect
    gc.collect()
    if device != 'cpu' and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out, rec, events, rows
