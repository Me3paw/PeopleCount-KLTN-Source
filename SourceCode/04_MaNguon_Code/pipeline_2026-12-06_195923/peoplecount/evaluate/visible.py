"""Visible-count error on annotated full-MOT frames (FR-035/036/037; DEC-111).

Predicted "Visible now" on a frame = the number of tracks the configuration outputs on it.
True = labelled pedestrians not marked zero on that frame (Outside frames have no row).
Only the Camera 1 validation clip and the three Camera 2 clips are scored; the two
development full-MOT clips train D3/D4 and serve only the checks (FR-037).
"""
import numpy as np

from .detection import density_stratum

NA = 'n/a'


def score(track_rows, gt):
    """track_rows: (frame, id, x1, y1, x2, y2, score) rows, frames 0-based in gt's range."""
    rows = np.asarray(track_rows, float).reshape(-1, 7)
    pred = np.bincount(rows[:, 0].astype(int), minlength=gt.n_frames)[:gt.n_frames] if len(rows) else np.zeros(gt.n_frames, int)
    keep = gt.scored()
    true = np.bincount(gt.frame[keep], minlength=gt.n_frames)[:gt.n_frames] if keep.any() else np.zeros(gt.n_frames, int)
    err = pred.astype(float) - true.astype(float)
    out = {'frames': int(gt.n_frames), 'mae': float(np.mean(np.abs(err))) if gt.n_frames else NA,
           'mean_signed': float(np.mean(err)) if gt.n_frames else NA, 'true_total': int(true.sum()),
           'pred_total': int(pred.sum()), 'strata': []}
    for key in ('none', 'sparse', 'medium', 'dense'):
        m = np.array([density_stratum(t) == key for t in true])
        if m.any():
            out['strata'].append({'stratum': 'density', 'value': key, 'units': int(m.sum()),
                                  'mae': float(np.mean(np.abs(err[m]))), 'mean_signed': float(np.mean(err[m]))})
    return out
