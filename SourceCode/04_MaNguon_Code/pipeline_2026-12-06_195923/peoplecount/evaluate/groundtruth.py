"""Full-MOT labels in MOTChallenge gt format: frame,id,x,y,w,h,mark,class,visibility.

Class 1 is a pedestrian; CCTV ignored boxes are written as class 8 (distractor) by A4's export
(research R3). Labels kept for scoring are class 1 with mark != 0, as TrackEval keeps them.
"""
from dataclasses import dataclass
import os

import numpy as np

DISTRACTORS = (2, 7, 8, 12)   # person on vehicle, static person, distractor, reflection (DEC-095)


@dataclass
class GroundTruth:
    n_frames: int
    frame: np.ndarray      # 0-based
    track_id: np.ndarray
    xyxy: np.ndarray
    mark: np.ndarray
    cls: np.ndarray
    vis: np.ndarray

    def scored(self):
        """Mask of labels that are scored: pedestrians not marked zero."""
        return (self.cls == 1) & (self.mark != 0)

    def frame_slice(self, start, stop):
        keep = (self.frame >= start) & (self.frame < stop)
        return GroundTruth(stop - start, self.frame[keep] - start, self.track_id[keep], self.xyxy[keep],
                           self.mark[keep], self.cls[keep], self.vis[keep])

    def at(self, f):
        return np.flatnonzero(self.frame == f)


def read_gt(path, n_frames):
    if os.path.getsize(path) == 0:
        z = np.zeros(0)
        return GroundTruth(n_frames, z.astype(int), z.astype(int), np.zeros((0, 4)), z.astype(int), z.astype(int), z)
    a = np.loadtxt(path, delimiter=',', ndmin=2)
    xyxy = np.concatenate([a[:, 2:4], a[:, 2:4] + a[:, 4:6]], axis=1)
    vis = a[:, 8] if a.shape[1] > 8 else np.ones(len(a))
    return GroundTruth(n_frames, a[:, 0].astype(int) - 1, a[:, 1].astype(int), xyxy, a[:, 6].astype(int),
                       a[:, 7].astype(int), vis)


def iou_matrix(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)
