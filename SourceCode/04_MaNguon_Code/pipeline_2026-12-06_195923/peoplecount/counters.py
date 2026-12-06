"""Line-crossing counters C0-C5 (protocol "Events, freeze and evaluation"; DEC-117).

All use the geometric box centroid and the signed side
q = (Bx-Ax)(py-Ay) - (By-Ay)(px-Ax); the line's inside-side sign decides IN and OUT.

Two families of three (DEC-117). Within each, the first counts the centroid alone, the second
adds three box corners on the new side and the third a share of the box area there:
- simple: C0 plain crossing, C1 corners, C2 area (no dead band, no confirmation);
- stable: C3 dead band and stable sides, C4 corners (was C1), C5 area (was C2).

C0 (DEC-067/019): every crossing of the finite segment between two consecutive observations
of a track counts. No failsafe; it stays the plain baseline.

C1-C5 share one state machine (count_sides; DEC-054/061/019/066/112/113/114/117):
- a side is stable after `confirm` consecutive observations beyond the dead band; missed
  frames neither break nor add to the run; "confirmed" means this side confirmation, with no
  separate minimum track length. C1 and C2 run it with no dead band and one observation, so a
  crossing counts as soon as its box check passes; with the check and the failsafe off this
  is C0 (tests/test_counters.py checks it);
- the first observation of a track that lies beyond the band sets its initial side;
- a crossing needs the centroid path to meet the finite segment, then the opposite side to
  become stable, or the track to end there after at least one observation beyond the band;
- box check (C1/C4 corners, C2/C5 area), retried at each later observation on the new side
  and at track end: at least three box corners on the new side of the infinite line, or at
  least `min_area` of the box area there (corners need not have crossed anything). Two
  corners or half the area would check nothing: a centroid beyond the line always has both;
- fallback (DEC-113), with a box check only: a centroid that crossed the line's extension
  outside the finite segment counts once all four corners are on the new side, if the box
  touched the segment at least once between the last stable old-side observation and that
  moment;
- failsafe (DEC-114), in C1-C5: reaching the other side around the segment's end, without the
  fallback, does not change the stable side, so walking back through the segment to the
  original side is not a crossing;
- ablation (DEC-117): "<counter>-nofailsafe" turns off only the failsafe, used for the chosen
  RT and Acc configurations;
- it rearms after every event, with no per-track or per-direction lock.
"""
import numpy as np

BASE = ('C0', 'C1', 'C2', 'C3', 'C4', 'C5')
ABLATIONS = tuple(f'{c}-nofailsafe' for c in BASE[1:])     # DEC-117: failsafe off, RT/Acc only
RULES = BASE + ABLATIONS

MIN_CORNERS = 3   # DEC-114: the corner check needs three corners on the new side
# family (simple: no dead band, one-observation sides) and box check of C1-C5 (DEC-117)
SPEC = {'C1': ('simple', 'corners'), 'C2': ('simple', 'area'),
        'C3': ('stable', None), 'C4': ('stable', 'corners'), 'C5': ('stable', 'area')}


def centroids(boxes):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)


def corners(box):
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)


def segment_crossing(line, p0, q0, p1, q1):
    """Where the path p0 -> p1 crosses the line, if the sides strictly differ.

    Returns (fraction along the path, on_finite_segment) or None when there is no change of
    side. q values of exactly 0 never count as a side (callers keep the previous side).
    """
    if q0 == 0 or q1 == 0 or np.sign(q0) == np.sign(q1):
        return None
    t = q0 / (q0 - q1)
    px = p0[0] + t * (p1[0] - p0[0])
    py = p0[1] + t * (p1[1] - p0[1])
    (ax, ay), (bx, by) = line.a, line.b
    dx, dy = bx - ax, by - ay
    u = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    return t, (0.0 <= u <= 1.0)


def _direction(line, new_side):
    return 'IN' if new_side == line.in_side_sign else 'OUT'


def _split_tracks(rows):
    """rows (frame, id, x1, y1, x2, y2, score) -> {id: (frames, boxes)} in frame order."""
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 7)
    out = {}
    if not len(rows):
        return out
    order = np.lexsort((rows[:, 0], rows[:, 1]))
    rows = rows[order]
    ids, starts = np.unique(rows[:, 1], return_index=True)
    bounds = list(starts) + [len(rows)]
    for k, tid in enumerate(ids):
        part = rows[bounds[k]:bounds[k + 1]]
        out[int(tid)] = (part[:, 0], part[:, 2:6])
    return out


def count_c0(rows, line, fps):
    events = []
    for tid, (frames, boxes) in _split_tracks(rows).items():
        c = centroids(boxes)
        q = np.array([line.signed(x, y) for x, y in c])
        last = None                       # index of the last observation with q != 0
        for i in range(len(c)):
            if q[i] == 0:
                continue
            if last is not None:
                hit = segment_crossing(line, c[last], q[last], c[i], q[i])
                if hit is not None and hit[1]:
                    f = frames[last] + hit[0] * (frames[i] - frames[last])
                    events.append(_event(tid, line, int(np.sign(q[i])), f, f, fps, 'C0'))
            last = i
    return _numbered(events)


def count_sides(rows, line, fps, dead_band, confirm, image_height, box_check=True, end_frames=None,
                min_corners=MIN_CORNERS, min_area=None, rule=None, failsafe=True):
    """C1-C5 for one line.

    dead_band is a fraction of image height (0 for C1/C2); confirm is in the input's frames
    (converted; 1 for C1/C2); end_frames maps track id -> frame at which the tracker deleted
    it (for the confirmation time of DEC-054's track-end rule); without it the last
    observation is used. Corners: min_corners=3; area: min_corners=0 with min_area set;
    box_check=False is C3 (no fallback either). failsafe=False restores the earlier rearm
    around the segment's end (the -nofailsafe ablation).
    """
    band = float(dead_band) * float(image_height)
    rule = rule or 'C4'
    length = line.length
    events = []

    def box_ok(box, new_side):
        return not box_check or box_clear(line, box, new_side, min_corners, min_area)

    def fallback_ok(box, new_side, touched):
        return box_check and touched and all_corners_across(line, box, new_side)

    for tid, (frames, boxes) in _split_tracks(rows).items():
        c = centroids(boxes)
        q = np.array([line.signed(x, y) for x, y in c])
        d = q / length                     # signed perpendicular distance in pixels
        stable = None                      # +1/-1 once a side is stable
        run_side, run = 0, 0               # current run of observations beyond the band
        crossed = None                     # interpolated frame of the last segment crossing
        fb = None                          # fallback: crossing of the extension outside the segment
        touched = False                    # box touched the segment since the old side
        far_seen = False
        last_nz = None                     # last observation with q != 0
        for i in range(len(c)):
            beyond = abs(d[i]) > band
            side = int(np.sign(d[i])) if beyond else 0
            if i == 0 and beyond:
                stable = side              # DEC-054: first observations set the side
            if q[i] != 0:
                if last_nz is not None and stable is not None:
                    hit = segment_crossing(line, c[last_nz], q[last_nz], c[i], q[i])
                    if hit is not None:
                        f = frames[last_nz] + hit[0] * (frames[i] - frames[last_nz])
                        if np.sign(q[i]) == -stable:
                            if hit[1]:
                                crossed, fb, far_seen = f, None, False   # keep the last crossing
                            elif crossed is None:
                                fb, far_seen = f, False
                        else:
                            fb = None                                    # back over the line
                            if hit[1]:
                                crossed, far_seen = None, False          # back through the segment
                last_nz = i
            if beyond and stable is not None and side == stable and crossed is None and fb is None:
                touched = box_check and box_touches_segment(line, boxes[i])   # last old-side observation
            elif box_check and not touched:
                touched = box_touches_segment(line, boxes[i])
            if beyond:
                run = run + 1 if side == run_side else 1
                run_side = side
            else:
                run_side, run = 0, 0
            if stable is None:
                if beyond and run >= confirm:
                    stable = side
                continue
            if crossed is None and beyond and side == -stable:
                # Other side reached around the segment's end (fb set) or without any change of
                # side being seen. Only the fallback can count it.
                far_seen = far_seen or fb is not None
                if run >= confirm:
                    if fb is not None and fallback_ok(boxes[i], -stable, touched):
                        ev = _event(tid, line, -stable, fb, frames[i], fps, rule)
                        ev['fallback'] = True
                        events.append(ev)
                        stable, fb, far_seen, touched = -stable, None, False, False
                    elif not failsafe:
                        stable, fb, far_seen = side, None, False      # earlier rule: rearm there
                    # DEC-114 failsafe: otherwise the stable side stays where it was.
                continue
            if crossed is not None and beyond and side == -stable:
                far_seen = True
                if run >= confirm and box_ok(boxes[i], -stable):
                    events.append(_event(tid, line, -stable, crossed, frames[i], fps, rule))
                    stable, crossed, fb, far_seen, touched = -stable, None, None, False, False
        # DEC-054 track end: crossed, seen beyond the band on the far side at least once, and the
        # last position is there. Ending inside the band does not count.
        if not len(c):
            continue
        last = len(c) - 1
        end = end_frames.get(tid, frames[last]) if end_frames else frames[last]
        on_far = stable is not None and far_seen and run_side == -stable and run >= 1
        if on_far and crossed is not None:
            if box_ok(boxes[last], -stable):
                ev = _event(tid, line, -stable, crossed, end, fps, rule)
                ev['track_end'] = True
                events.append(ev)
        elif on_far and fb is not None and fallback_ok(boxes[last], -stable, touched):
            ev = _event(tid, line, -stable, fb, end, fps, rule)
            ev['track_end'], ev['fallback'] = True, True
            events.append(ev)
    return _numbered(events)


def _corner_sides(line, box):
    return np.array([np.sign(line.signed(x, y)) for x, y in corners(box)])


def all_corners_across(line, box, new_side):
    return bool(np.all(_corner_sides(line, box) == new_side))


def area_share(line, box, new_side):
    """Share of the box's area strictly on new_side of the infinite line (polygon clipping)."""
    pts = corners(box)
    qs = [new_side * line.signed(x, y) for x, y in pts]
    poly = []
    for k in range(4):
        p, qp = pts[k], qs[k]
        n, qn = pts[(k + 1) % 4], qs[(k + 1) % 4]
        if qp > 0:
            poly.append(p)
        if (qp > 0) != (qn > 0) and qp != qn:
            poly.append(p + (qp / (qp - qn)) * (n - p))
    if len(poly) < 3:
        return 0.0
    poly = np.array(poly)
    x, y = poly[:, 0], poly[:, 1]
    inside = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    x1, y1, x2, y2 = box
    full = (x2 - x1) * (y2 - y1)
    return float(inside / full) if full > 0 else 0.0


def box_clear(line, box, new_side, min_corners, min_area=None):
    """DEC-113 box check: enough corners (and optionally area) on the new side."""
    if int(np.sum(_corner_sides(line, box) == new_side)) < min_corners:
        return False
    return min_area is None or area_share(line, box, new_side) >= min_area


def box_touches_segment(line, box):
    """True when the finite segment meets the closed box (Liang-Barsky clipping)."""
    x1, y1, x2, y2 = box
    (ax, ay), (bx, by) = line.a, line.b
    dx, dy = bx - ax, by - ay
    t0, t1 = 0.0, 1.0
    for p, qv in ((-dx, ax - x1), (dx, x2 - ax), (-dy, ay - y1), (dy, y2 - ay)):
        if p == 0:
            if qv < 0:
                return False
            continue
        r = qv / p
        if p < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return False
    return True


def _event(tid, line, new_side, crossing_frame, confirm_frame, fps, rule):
    return {'line_id': line.line_id, 'track_id': int(tid), 'direction': _direction(line, new_side),
            'crossing_frame': float(crossing_frame), 'crossing_time_s': float(crossing_frame) / fps,
            'confirm_frame': float(confirm_frame), 'confirm_time_s': float(confirm_frame) / fps,
            'rule': rule}


def _numbered(events):
    events.sort(key=lambda e: (e['crossing_frame'], e['track_id']))
    return events


def sides_args(counter, settings):
    """count_sides arguments of C1-C5 and their -nofailsafe ablations (DEC-117)."""
    base, _, variant = counter.partition('-')
    if base not in SPEC or variant not in ('', 'nofailsafe'):
        raise ValueError(f'unknown counter {counter}')
    family, box = SPEC[base]
    settings = settings or {}
    if family == 'simple':
        band, confirm = 0.0, 1        # a side from one observation beyond the line itself
    else:
        band, confirm = settings['dead_band'], settings['confirm']
    return {'dead_band': band, 'confirm': confirm, 'box_check': box is not None,
            'min_corners': MIN_CORNERS if box == 'corners' else 0,
            'min_area': settings['min_area'] if box == 'area' else None,
            'failsafe': variant != 'nofailsafe'}


def count(rows, lines, fps, counter, settings=None, image_height=None, end_frames=None, input_id=''):
    """Run one counter over every line of an input; returns numbered events."""
    out = []
    for line in lines:
        if counter == 'C0':
            evs = count_c0(rows, line, fps)
        else:
            evs = count_sides(rows, line, fps, end_frames=end_frames, image_height=image_height or line.height,
                              rule=counter, **sides_args(counter, settings))
        out.extend(evs)
    out.sort(key=lambda e: (e['line_id'], e['crossing_frame'], e['track_id']))
    for k, e in enumerate(out, 1):
        e['input_id'] = input_id
        e['event_id'] = f'{input_id}_{k:04d}' if input_id else str(k)
    return out
