"""Configuration records: one detector, tracker and counter with settings at 10 FPS.

Grids are the protocol's (Fixed experiment scope; DEC-013/014/016/049/066/080). Values off a
grid are refused unless check_mode is set, which only the software checks use.
"""
import json

DETECTORS = ('D0', 'D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7')
TRACKERS = ('T0', 'T1', 'T2', 'T3', 'T4')
MAIN_COUNTERS = ('C0', 'C1', 'C2', 'C3', 'C4', 'C5')   # DEC-117: simple C0-C2, stable C3-C5
ABLATION_COUNTERS = tuple(f'{c}-nofailsafe' for c in MAIN_COUNTERS[1:])   # failsafe off (DEC-117)
COUNTERS = MAIN_COUNTERS + ABLATION_COUNTERS
FUSED = {'D5': ('D1', 'D3'), 'D6': ('D2', 'D4'), 'D7': ('D3', 'D4')}  # DEC-106

GRIDS = {
    'conf': (0.3, 0.4, 0.5, 0.6),
    'gate': (0.03, 0.05, 0.08, 0.12),
    'max_age': (5, 15, 30),
    'high_thresh': (0.3, 0.4, 0.5, 0.6),
    # The same detector's T2-selected high threshold (protocol: T2-T4 share it).
    'new_track_thresh': (0.3, 0.4, 0.5, 0.6),
    'ema_alpha': (0.0, 0.5, 0.8),
    'dead_band': (0.005, 0.01, 0.02),
    'confirm': (3, 5),
    'min_area': (0.55, 0.60, 0.65),   # C2's and C5's box-area share on the new side (DEC-114/117)
}

TRACKER_KEYS = {
    'T0': ('conf', 'gate', 'max_age'),
    'T1': ('conf', 'gate', 'max_age'),
    'T2': ('high_thresh', 'max_age'),
    'T3': ('max_age', 'new_track_thresh'),
    'T4': ('max_age', 'new_track_thresh', 'ema_alpha'),
}
COUNTER_KEYS = {'C0': (), 'C1': (), 'C2': ('min_area',),
                'C3': ('dead_band', 'confirm'), 'C4': ('dead_band', 'confirm'),
                'C5': ('dead_band', 'confirm', 'min_area')}
COUNTER_KEYS.update({a: COUNTER_KEYS[a.split('-')[0]] for a in ABLATION_COUNTERS})


class ConfigError(ValueError):
    pass


def _on_grid(key, value):
    return any(abs(float(value) - g) < 1e-9 for g in GRIDS[key])


def validate(cfg, check_mode=False):
    """Check a configuration dict and return a normalised copy."""
    for key in ('detector', 'tracker', 'counter', 'settings_10fps'):
        if key not in cfg:
            raise ConfigError(f'configuration lacks {key!r}')
    det, trk, cnt = cfg['detector'], cfg['tracker'], cfg['counter']
    if det not in DETECTORS:
        raise ConfigError(f'unknown detector {det!r}')
    if trk not in TRACKERS:
        raise ConfigError(f'unknown tracker {trk!r}')
    if cnt not in COUNTERS:
        raise ConfigError(f'unknown counter {cnt!r}')
    settings = dict(cfg['settings_10fps'])
    if trk == 'T2':
        # T2 starts tracks at its own high threshold (DEC-072, protocol).
        if 'new_track_thresh' in settings and settings['new_track_thresh'] != settings.get('high_thresh'):
            raise ConfigError('T2 new_track_thresh must equal its high_thresh')
        settings.pop('new_track_thresh', None)
    allowed = set(TRACKER_KEYS[trk]) | set(COUNTER_KEYS[cnt])
    extra = set(settings) - allowed
    if extra:
        raise ConfigError(f'{trk}/{cnt} do not use {sorted(extra)}')
    missing = allowed - set(settings)
    if missing:
        raise ConfigError(f'{trk}/{cnt} need {sorted(missing)}')
    if not check_mode:
        for key, value in settings.items():
            if not _on_grid(key, value):
                raise ConfigError(f'{key}={value} is off the protocol grid {GRIDS[key]}')
    out = {'detector': det, 'tracker': trk, 'counter': cnt, 'settings_10fps': settings}
    if check_mode:
        out['check_mode'] = True
    return out


def tracker_part(cfg):
    """Settings the tracker uses (counters reuse the same tracks)."""
    keys = TRACKER_KEYS[cfg['tracker']]
    return {k: cfg['settings_10fps'][k] for k in keys if k in cfg['settings_10fps']}


def counter_part(cfg):
    keys = COUNTER_KEYS[cfg['counter']]
    return {k: cfg['settings_10fps'][k] for k in keys}


def tracker_key(cfg):
    """A stable name for one detector-tracker setting, used to share tracks."""
    part = tracker_part(cfg)
    bits = '_'.join(f'{k}{part[k]:g}' for k in sorted(part))
    return f"{cfg['detector']}_{cfg['tracker']}_{bits}"


def config_name(cfg):
    part = counter_part(cfg)
    bits = '_'.join(f'{k}{part[k]:g}' for k in sorted(part))
    name = f"{tracker_key(cfg)}__{cfg['counter']}"
    return f'{name}_{bits}' if bits else name


def load(path, check_mode=False):
    with open(path) as f:
        return validate(json.load(f), check_mode=check_mode)
