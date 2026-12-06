"""Trackers T0-T4 (protocol "Fixed experiment scope"; DEC-049/072/078/080/112).

Every tracker takes per-frame cached boxes and converted settings and returns
(rows, end_frames, info): rows are (frame, track_id, x1, y1, x2, y2, score) for frames where
the tracker reports the track (FR-015); end_frames give the frame at which each track was
deleted, or the last frame of the input if it was still alive.

Track-keeping time: a track last seen at frame L may still match at frame L + max_age + 1
and is deleted after that frame if unmatched, which is the same rule Ultralytics'
BYTETracker uses (frame_id - end_frame > max_frames_lost).
"""
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .counters import centroids


def _diag(width, height):
    return float(np.hypot(width, height))


def _filter(xyxy, conf, threshold):
    keep = conf >= threshold
    return xyxy[keep], conf[keep]


# ---------------------------------------------------------------------------- T0

class T0Tracker:
    """Greedy centroid association in the IOU Tracker's Algorithm 1 order (lines 4-8).

    Active tracks, including those missed for up to max_age frames, are taken in creation
    order; each takes its nearest box not yet taken if that distance is within the gate, else
    none this frame. Ours (DEC-078/112): the centroid gate instead of IoU, the missing-frame
    limit, and no end-of-track sigma_h/t_min filter, so T0 and T1 stay comparable.
    """

    def __init__(self, settings, width, height):
        self.s = settings
        self.gate_px = settings['gate'] * _diag(width, height)
        self.tracks, self.next_id, self.end_frames = {}, 1, {}

    def step(self, f, xyxy, conf):
        xyxy, conf = _filter(xyxy, conf, self.s['conf'])
        cents = centroids(xyxy)
        free = np.ones(len(xyxy), bool)
        out = []
        for tid, t in self.tracks.items():          # dicts keep creation order
            if not free.any():
                break
            dist = np.hypot(cents[:, 0] - t['c'][0], cents[:, 1] - t['c'][1])
            dist[~free] = np.inf
            j = int(np.argmin(dist))
            if dist[j] <= self.gate_px:
                free[j] = False
                t.update(c=cents[j], last=f)
                out.append((f, tid, *xyxy[j], conf[j]))
        for j in np.flatnonzero(free):
            self.tracks[self.next_id] = dict(c=cents[j], last=f)
            out.append((f, self.next_id, *xyxy[j], conf[j]))
            self.next_id += 1
        _expire(self.tracks, self.end_frames, f, self.s['max_age'])
        return out

    def finish(self, last_frame):
        for tid in self.tracks:
            self.end_frames[tid] = last_frame
        return self.end_frames

    def info(self):
        return {'gate_px': self.gate_px, 'max_age_frames': self.s['max_age']}


# ---------------------------------------------------------------------------- T1

class T1Tracker:
    """Constant-velocity centroid prediction with Hungarian assignment (SORT §3.2-3.3).

    Velocity = last displacement / frames elapsed (0 for a new track, as SORT starts tracks
    at zero velocity). As in SORT, the assignment is solved on the full cost matrix and pairs
    beyond the gate are then rejected. Ours (DEC-078/112): centroid gate scaled by the
    diagonal, this velocity estimate instead of a Kalman filter, and no trial period.
    """

    def __init__(self, settings, width, height):
        self.s = settings
        self.gate_px = settings['gate'] * _diag(width, height)
        self.tracks, self.next_id, self.end_frames = {}, 1, {}

    def step(self, f, xyxy, conf):
        xyxy, conf = _filter(xyxy, conf, self.s['conf'])
        cents = centroids(xyxy)
        ids = list(self.tracks)
        free = np.ones(len(xyxy), bool)
        out = []
        if ids and len(xyxy):
            pred = np.array([self.tracks[i]['c'] + self.tracks[i]['v'] * (f - self.tracks[i]['last']) for i in ids])
            cost = np.hypot(pred[:, None, 0] - cents[None, :, 0], pred[:, None, 1] - cents[None, :, 1])
            r, c = linear_sum_assignment(cost)
            for a, b in zip(r, c):
                if cost[a, b] > self.gate_px:
                    continue
                t = self.tracks[ids[a]]
                t['v'] = (cents[b] - t['c']) / (f - t['last'])
                t.update(c=cents[b], last=f)
                free[b] = False
                out.append((f, ids[a], *xyxy[b], conf[b]))
        for j in np.flatnonzero(free):
            self.tracks[self.next_id] = dict(c=cents[j], v=np.zeros(2), last=f)
            out.append((f, self.next_id, *xyxy[j], conf[j]))
            self.next_id += 1
        _expire(self.tracks, self.end_frames, f, self.s['max_age'])
        return out

    def finish(self, last_frame):
        for tid in self.tracks:
            self.end_frames[tid] = last_frame
        return self.end_frames

    def info(self):
        return {'gate_px': self.gate_px, 'max_age_frames': self.s['max_age']}


def _expire(tracks, end_frames, f, max_age):
    for tid in [k for k, t in tracks.items() if f - t['last'] > max_age]:
        end_frames[tid] = f
        del tracks[tid]


def _run_steps(tracker, per_frame):
    rows = []
    for f, (xyxy, conf) in enumerate(per_frame):
        rows.extend(tracker.step(f, xyxy, conf))
    ends = tracker.finish(len(per_frame) - 1)
    return _rows(rows), ends, tracker.info()


def track_t0(per_frame, settings, width, height):
    return _run_steps(T0Tracker(settings, width, height), per_frame)


def track_t1(per_frame, settings, width, height):
    return _run_steps(T1Tracker(settings, width, height), per_frame)


# ---------------------------------------------------------------------------- T3/T4 thresholds

LOW_THRESH = 0.1   # track_low_thresh, the Ultralytics 8.4.124 default (protocol)


def t3_cut(conf):
    """Adaptive high threshold (arXiv 2312.01650 §III; DEC-049).

    Scores of at least 0.1, sorted in descending order; the cut is the score just before the
    first largest drop, and scores at or above it are high (inclusive: ours). One box is
    high; equal scores leave no drop, so all are high. No boxes: None (tracks only age).
    """
    s = np.sort(np.asarray(conf, dtype=np.float64)[np.asarray(conf) >= LOW_THRESH])[::-1]
    if len(s) == 0:
        return None
    if len(s) == 1:
        return float(s[0])
    diffs = np.diff(s)                 # all <= 0; the most negative is the largest drop
    if np.all(diffs == 0):
        return float(s[-1])
    return float(s[int(np.argmin(diffs))])   # argmin returns the first of equal drops


class T4Threshold:
    """T3's cut with a fallback, clamp and EMA (our extension, DEC-049/112).

    Fewer than three boxes of at least 0.1: the same detector's T2-selected threshold.
    Clamped to 0.3-0.6, then alpha * previous + (1 - alpha) * current, starting from the
    first frame; alpha is already converted to the input's rate.
    """

    def __init__(self, t2_thresh, alpha):
        self.t2, self.alpha, self.prev = float(t2_thresh), float(alpha), None

    def __call__(self, conf):
        n = int(np.sum(np.asarray(conf) >= LOW_THRESH))
        raw = self.t2 if n < 3 else t3_cut(conf)
        raw = min(0.6, max(0.3, raw))
        value = raw if self.prev is None else self.alpha * self.prev + (1 - self.alpha) * raw
        self.prev = value
        return value


# ---------------------------------------------------------------------------- ByteTrack

class _Boxes:
    """The small results interface Ultralytics' BYTETracker reads."""

    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)
        wh = self.xyxy[:, 2:] - self.xyxy[:, :2]
        self.xywh = np.concatenate([self.xyxy[:, :2] + wh / 2, wh], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, mask):
        return _Boxes(self.xyxy[mask], self.conf[mask])


class ByteTracker:
    """T2 (fixed high threshold), T3 (per-frame cut) or T4 (cut with fallback and EMA).

    Ultralytics BYTETracker 8.4.124 with its defaults for the rest (DEC-072): match_thresh
    0.8 (IoU 0.2), fuse_score on, low threshold 0.1. New tracks start at the same detector's
    T2-selected high threshold. track_buffer is the converted max_age, used as is (research R2).
    """

    def __init__(self, settings, width, height, mode):
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.mode = mode
        if mode == 'T2':
            self.high = float(settings['high_thresh'])
            new_track = self.high
        else:
            new_track = float(settings['new_track_thresh'])
            self.high = None
        self.new_track = new_track
        self.args = SimpleNamespace(track_high_thresh=self.high if self.high is not None else new_track,
                                    track_low_thresh=LOW_THRESH, new_track_thresh=new_track,
                                    track_buffer=int(settings['max_age']), match_thresh=0.8, fuse_score=True)
        self.tracker = BYTETracker(self.args)
        self.tracker.reset_id()
        self.t4 = T4Threshold(new_track, settings['ema_alpha']) if mode == 'T4' else None
        self.thresholds, self.seen, self.end_frames = [], {}, {}

    def step(self, f, xyxy, conf):
        if self.mode == 'T3':
            cut = t3_cut(conf)
            # No box of at least 0.1: nothing can be high or low, tracks only age.
            self.args.track_high_thresh = cut if cut is not None else 1.0
            self.thresholds.append(cut)
        elif self.mode == 'T4':
            self.args.track_high_thresh = self.t4(conf)
            self.thresholds.append(self.args.track_high_thresh)
        out = []
        for r in self.tracker.update(_Boxes(xyxy, conf)):
            x1, y1, x2, y2, tid, score = (float(v) for v in r[:6])
            out.append((f, int(tid), x1, y1, x2, y2, score))
            self.seen[int(tid)] = f
        for t in self.tracker.removed_stracks:
            if t.track_id in self.seen and t.track_id not in self.end_frames:
                self.end_frames[t.track_id] = f
        return out

    def finish(self, last_frame):
        for tid in self.seen:
            self.end_frames.setdefault(tid, last_frame)
        return self.end_frames

    def info(self):
        info = {'max_frames_lost': int(self.tracker.max_frames_lost), 'new_track_thresh': self.new_track,
                'track_low_thresh': LOW_THRESH, 'match_thresh': 0.8, 'fuse_score': True}
        if self.mode == 'T2':
            info['high_thresh'] = self.high
        else:
            valid = [t for t in self.thresholds if t is not None]
            info['high_thresh_mean'] = float(np.mean(valid)) if valid else None
            info['frames_without_cut'] = int(sum(t is None for t in self.thresholds))
        return info


def track_bytetrack(per_frame, settings, width, height, mode):
    return _run_steps(ByteTracker(settings, width, height, mode), per_frame)


def _rows(rows):
    return np.asarray(rows, dtype=np.float64).reshape(-1, 7)


def make(tracker, settings, width, height):
    if tracker == 'T0':
        return T0Tracker(settings, width, height)
    if tracker == 'T1':
        return T1Tracker(settings, width, height)
    if tracker in ('T2', 'T3', 'T4'):
        return ByteTracker(settings, width, height, tracker)
    raise ValueError(f'unknown tracker {tracker}')


def run(tracker, per_frame, settings, width, height):
    return _run_steps(make(tracker, settings, width, height), per_frame)
