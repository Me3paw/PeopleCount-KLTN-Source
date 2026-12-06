"""Frame-rate conversion of settings tuned at 10 FPS (DEC-066, protocol "Data and annotation").

Every frame-count setting is a duration at 10 FPS, converted per input as
n = floor(n10 * FPS / 10 + 0.5), at least 1. The T0/T1 distance gate is scaled by 10 / FPS
and T4's per-frame EMA alpha becomes alpha ** (10 / FPS).
"""
from fractions import Fraction
import math

FRAME_KEYS = ('max_age', 'confirm')   # durations counted in 10 FPS frames
GATE_KEYS = ('gate',)                 # fraction of the diagonal per 10 FPS frame
ALPHA_KEYS = ('ema_alpha',)           # per-frame EMA weight at 10 FPS


def _exact(fps):
    # Fraction(str()) avoids binary rounding, so 5 frames at 23 FPS is exactly 11.5 -> 12.
    return Fraction(str(fps))


def frames(n10, fps):
    """Convert a frame count set at 10 FPS to the input's rate."""
    value = Fraction(int(n10)) * _exact(fps) / 10 + Fraction(1, 2)
    return max(1, math.floor(value))


def gate(g10, fps):
    """Scale a per-10-FPS-frame distance gate to the input's rate."""
    return float(Fraction(str(g10)) * 10 / _exact(fps))


def alpha(a10, fps):
    """Convert a per-10-FPS-frame EMA weight to the input's rate."""
    a10 = float(a10)
    if a10 == 0.0:
        return 0.0
    return a10 ** (10.0 / float(fps))


def convert(settings_10fps, fps):
    """Return the converted copy of a configuration's settings for one input."""
    if not fps or float(fps) <= 0:
        raise ValueError(f'frame rate must be positive, got {fps!r}')
    out = {}
    for key, value in settings_10fps.items():
        if key in FRAME_KEYS:
            out[key] = frames(value, fps)
        elif key in GATE_KEYS:
            out[key] = gate(value, fps)
        elif key in ALPHA_KEYS:
            out[key] = alpha(value, fps)
        else:
            out[key] = value
    return out
