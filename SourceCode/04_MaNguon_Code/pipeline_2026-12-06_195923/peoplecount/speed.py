"""A11 speed records (FR-009; DEC-082/117; research R6).

Each detector-tracker pair runs video mode (FP16, the cache settings, warm-up 10 frames,
CUDA sync) with its chosen settings and C4 (C1 before DEC-117) on the same five Camera 1 validation clips: the
first clip by clip id of each of the first five validation recordings by source id. The clip
list is written before anything is measured. FPS is frames divided by the wall time of the
whole pipeline after warm-up (decode, detect, fuse, track, count), summed over the five
clips; latency percentiles are over all frames. Counting runs on finished tracks and its cost is
negligible, so all six counters of a pair share its speed (DEC-117).

A resource log samples once per second while a pair runs: GPU utilization, memory, power and
temperature from nvidia-smi (the whole device), and this process's CPU utilization and
resident memory. It describes load only and chooses nothing.
"""
import csv
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np

from . import config, io

WARMUP = 10
N_CLIPS = 5
NVSMI_FIELDS = ('utilization.gpu', 'memory.used', 'power.draw', 'temperature.gpu')
RESOURCE_COLUMNS = ('t_s', 'gpu_util', 'gpu_mem_mb', 'gpu_power_w', 'gpu_temp_c', 'cpu_pct', 'rss_mb')
SPEED_COLUMNS = ('detector', 'tracker', 'clips', 'frames', 'warmup', 'fps', 'fps_no_decode', 'latency_p50_ms',
                 'latency_p95_ms', 'peak_gpu_mb', 'params', 'gflops', 'precision', 'device', 'gpu_util_mean',
                 'gpu_util_peak', 'gpu_mem_mean_mb', 'gpu_mem_peak_mb', 'cpu_mean', 'cpu_peak', 'rss_peak_mb',
                 'samples')


def runtime_clips(inputs=None):
    """First clip id of each of the first five validation recordings (by source id)."""
    inputs = inputs if inputs is not None else io.camera1_inputs('validation')
    by_source = {}
    for i in inputs:
        if i.split != 'validation':
            continue
        by_source.setdefault(i.unit_id, []).append(i.input_id)
    sources = sorted(by_source)[:N_CLIPS]
    if len(sources) < N_CLIPS:
        raise io.PipelineError(f'only {len(sources)} validation recordings; need {N_CLIPS}')
    return [min(by_source[s]) for s in sources]


# ---------------------------------------------------------------------------- resource log

def parse_nvsmi(line):
    """One nvidia-smi CSV line (noheader, nounits) -> four floats or None for [N/A]."""
    out = []
    for v in line.strip().split(','):
        v = v.strip()
        try:
            out.append(float(v))
        except ValueError:
            out.append(None)
    if len(out) != len(NVSMI_FIELDS):
        raise ValueError(f'unexpected nvidia-smi line: {line!r}')
    return out


def _stat(values, fn):
    vals = [v for v in values if v is not None]
    return round(float(fn(vals)), 2) if vals else None


def summarise_samples(samples):
    col = lambda k: [s[k] for s in samples]  # noqa: E731
    return {'gpu_util_mean': _stat(col('gpu_util'), np.mean), 'gpu_util_peak': _stat(col('gpu_util'), max),
            'gpu_mem_mean_mb': _stat(col('gpu_mem_mb'), np.mean), 'gpu_mem_peak_mb': _stat(col('gpu_mem_mb'), max),
            'cpu_mean': _stat(col('cpu_pct'), np.mean), 'cpu_peak': _stat(col('cpu_pct'), max),
            'rss_peak_mb': _stat(col('rss_mb'), max), 'samples': len(samples)}


class ResourceSampler:
    """Samples GPU and process load once per second in a background thread."""

    def __init__(self, interval=1.0, gpu_index=0):
        self.interval, self.gpu_index = interval, gpu_index
        self.samples, self._stop = [], threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _gpu(self):
        try:
            out = subprocess.run(['nvidia-smi', f'--id={self.gpu_index}',
                                  f"--query-gpu={','.join(NVSMI_FIELDS)}", '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=5).stdout
            return parse_nvsmi(out.splitlines()[0])
        except Exception:  # noqa: BLE001 - a missing reading must not stop a speed run
            return [None] * len(NVSMI_FIELDS)

    def _run(self):
        import psutil
        proc = psutil.Process(os.getpid())
        proc.cpu_percent(None)
        t0 = time.perf_counter()
        while not self._stop.is_set():
            util, mem, power, temp = self._gpu()
            self.samples.append({'t_s': round(time.perf_counter() - t0, 2), 'gpu_util': util, 'gpu_mem_mb': mem,
                                 'gpu_power_w': power, 'gpu_temp_c': temp,
                                 'cpu_pct': proc.cpu_percent(None), 'rss_mb': round(proc.memory_info().rss / 2 ** 20, 1)})
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=10)

    def write(self, path):
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=RESOURCE_COLUMNS)
            w.writeheader()
            for s in self.samples:
                w.writerow({k: '' if s[k] is None else s[k] for k in RESOURCE_COLUMNS})


# ---------------------------------------------------------------------------- measurement

def _timings(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    return np.array([float(r['detect_ms']) + float(r['fuse_ms']) + float(r['track_ms']) + float(r['count_ms'])
                     + float(r['read_ms']) for r in rows])


def measure(cfg, clips, out_dir, device=0, warmup=WARMUP):
    """Speed of one pair: video mode on each clip, then the summed record and resource log."""
    from . import video
    out = io.new_dir(out_dir)
    runs, lat = [], []
    with ResourceSampler() as sampler:
        for clip in clips:
            _, rec, _, _ = video.run_video(cfg, io.CAMERA1_CLIP_DIR / f'{clip}.mp4', io.CAMERA1_LINE,
                                           out / 'runs' / clip, 'camera1', device, warmup)
            runs.append(rec)
            lat.append(_timings(out / 'runs' / clip / 'timings.csv'))
    sampler.write(out / 'resources.csv')
    lat = np.concatenate(lat)
    frames = sum(r['frames'] for r in runs)
    wall = sum(r['wall_s'] for r in runs)
    proc_ms = sum(r['frames'] / r['processing_fps'] * 1000 for r in runs if r['processing_fps'])
    first = runs[0]
    row = {'detector': cfg['detector'], 'tracker': cfg['tracker'], 'clips': ';'.join(clips), 'frames': frames,
           'warmup': warmup, 'fps': round(frames / wall, 3), 'fps_no_decode': round(frames / (proc_ms / 1000), 3),
           'latency_p50_ms': round(float(np.percentile(lat, 50)), 3),
           'latency_p95_ms': round(float(np.percentile(lat, 95)), 3),
           'peak_gpu_mb': round(max((r['gpu'] or {}).get('peak_allocated_mb', 0) for r in runs), 1),
           'params': first['parameters_total'], 'gflops': round(first['gflops_total'], 3),
           'precision': ';'.join(str(p) for p in first['actual_precision']),
           'device': (first['gpu'] or {}).get('name', str(device)), **summarise_samples(sampler.samples)}
    return row, runs


def write_speed(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=SPEED_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in SPEED_COLUMNS})


def read_speed(folder):
    """Every speed.csv under a folder -> {(detector, tracker): row}."""
    out = {}
    for p in sorted(Path(folder).rglob('speed.csv')):
        with open(p, newline='') as f:
            for r in csv.DictReader(f):
                key = (r['detector'], r['tracker'])
                if key in out:
                    raise io.PipelineError(f'two speed rows for {key} under {folder}')
                r['fps'] = float(r['fps'])
                out[key] = r
    return out


def measure_detector(choices, detector, out_dir, device=0, trackers=None, max_clips=None):
    """measure-speed for one detector's five pairs (each with its chosen settings and C4)."""
    t_start = time.time()
    out = io.new_dir(out_dir)
    clips = runtime_clips()
    if max_clips:
        clips = clips[:max_clips]
    io.write_json(out / 'clips.json', {'clips': clips, 'rule': 'first clip id of each of the first five '
                                       'validation recordings by source id (research R6)', 'written_before_measuring': True})
    rows, recs = [], {}
    for t in trackers or config.TRACKERS:
        name = f'{detector}_{t}_C4'
        if name not in choices:
            raise io.PipelineError(f'no configuration choice {name}; run tune-counters first')
        cfg = config.validate(choices[name]['configuration'])
        row, runs = measure(cfg, clips, out / f'{detector}_{t}', device)
        rows.append(row)
        recs[f'{detector}_{t}'] = {'configuration': cfg, 'clips': {r['video']: {'frames': r['frames'], 'wall_s': r['wall_s']}
                                                                    for r in runs}}
    write_speed(out / 'speed.csv', rows)
    io.write_json(out / 'run.json', io.run_record(
        'measure-speed', detector=detector, set='camera1', split='validation', clips=clips, warmup=WARMUP,
        device=str(device), choices_sha256=choices.get('sha256'), pairs=recs,
        smoke=bool(trackers or max_clips), elapsed_s=round(time.time() - t_start, 1)))
    return out
