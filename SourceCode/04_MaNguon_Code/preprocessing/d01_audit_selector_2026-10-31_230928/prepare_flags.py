#!/usr/bin/env python3
"""Make a new audit folder that flags Camera 1 events the proposal tracks do not support.

Copies an audit folder, swaps in the locked counting line (DEC-083) and writes flags.json: every
event with no same-direction centroid crossing of that line within 2 s. Same check as
line_lock_2026-10-29_000501/line_check.py. It only points the owner at events to look at; the
proposal tracker is imperfect, so a flag is not a verdict. The source audit folder stays untouched
because the D01 export compares its events.csv hash.
"""
import argparse
import collections
import csv
import glob
import json
import os
from pathlib import Path
import shutil
import sqlite3

NEAR_S, FAR_S = 2, 10  # the 29 Oct check reported 103 of 129 within 2 s; 26 remain to look at


def crossings(sqlite_path, geometry, t0, t1):
    w, h = geometry['width'], geometry['height']
    (ax, ay), (bx, by) = [(x*w, y*h) for x, y in geometry['line_normalized']]
    side = lambda p: (bx-ax)*(p[1]-ay)-(by-ay)*(p[0]-ax)
    turn = lambda p, q, x, y: (q[0]-p[0])*(y-p[1])-(q[1]-p[1])*(x-p[0])
    con = sqlite3.connect(f'file:{sqlite_path}?mode=ro', uri=True)
    rows = con.execute('select track_id,frame,x1,y1,x2,y2 from tracks where frame between ? and ? '
                       'order by track_id,frame', (int(t0*10), int(t1*10))).fetchall()
    con.close()
    tracks = collections.defaultdict(list)
    for track, frame, x1, y1, x2, y2 in rows:
        tracks[track].append((frame, ((x1+x2)/2, (y1+y2)/2)))
    found = []
    for points in tracks.values():
        for (f1, p1), (f2, p2) in zip(points, points[1:]):
            d1, d2 = side(p1), side(p2)
            if f2-f1 > 5 or d1 == 0 or d2 == 0 or (d1 > 0) == (d2 > 0):
                continue
            if (turn(p1, p2, ax, ay) > 0) != (turn(p1, p2, bx, by) > 0):
                found.append((f2/10, 'IN' if (1 if d2 > 0 else -1) == geometry['in_side_sign'] else 'OUT'))
    return found


def flag(event, found):
    t = float(event['timestamp_s'])
    same = [c for c, d in found if d == event['direction']]
    nearest = min(same, key=lambda c: abs(c-t), default=None)
    gap = abs(nearest-t) if nearest is not None else None
    if gap is not None and gap <= NEAR_S:
        return None
    entry = dict(timestamp_s=t, direction=event['direction'])
    if gap is not None and gap <= FAR_S:
        return entry | dict(reason=f'tracked crossing {gap:.1f} s {"later" if nearest > t else "earlier"}',
                            nearest_crossing_s=round(nearest, 1))
    return entry | dict(reason='no tracked crossing nearby', nearest_crossing_s=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-audit', type=Path, required=True)
    parser.add_argument('--line', type=Path, required=True, help='locked Camera 1 line JSON')
    parser.add_argument('--proposals', type=Path, required=True, help='cloud_return folder')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    line = json.loads(args.line.read_text())
    manifest = json.loads((args.source_audit/'manifest.json').read_text())
    with (args.source_audit/'events.csv').open(encoding='utf-8-sig', newline='') as stream:
        events = list(csv.DictReader(stream))
    by_source = collections.defaultdict(list)
    for event in events:
        by_source[event['source_id']].append(event)
    flags = {}
    for source, rows in by_source.items():
        worker_paths = glob.glob(f'{args.proposals}/worker_*/proposals/{source}.sqlite')
        local_paths = glob.glob(f'{args.proposals}/proposals/{source}.sqlite')
        path, = worker_paths + local_paths
        times = [float(e['timestamp_s']) for e in rows]
        found = crossings(path, line, min(times)-10, max(times)+10)
        for event in rows:
            entry = flag(event, found)
            if entry:
                flags[event['event_id']] = entry
    args.output.mkdir(mode=0o700)
    for name in ('events.csv', 'proposed_cuts.json'):
        shutil.copy2(args.source_audit/name, args.output/name)
    manifest.update(session_id=args.output.name, derived_from=str(args.source_audit), counting_line=line['revision'])
    for recording in manifest['recordings']:
        recording['geometry'] = line
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (args.output/'flags.json').write_text(json.dumps(dict(
        schema_version=1, line_revision=line['revision'], near_s=NEAR_S, flags=flags), indent=2)+'\n')
    print(f'{len(flags)} of {len(events)} events flagged in {args.output}')


if __name__ == '__main__':
    main()
