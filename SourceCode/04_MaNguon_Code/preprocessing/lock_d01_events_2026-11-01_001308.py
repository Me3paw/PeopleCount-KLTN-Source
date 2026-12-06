#!/usr/bin/env python3
"""Lock the Camera 1 event labels: rebuild EVENTS.csv, labels/ and CLIPS.csv from an audit folder.

Writes one new dated package; the 18 Oct D01 files stay as they are. The clip mapping is the one
in export_d01_clips_2026-10-18_232829.py. Before using it, the script regenerates the 18 Oct
EVENTS.csv from the 18 Oct audit and stops unless every row matches, so the rows it writes are
the export's own rows and only the owner's corrections differ.
"""
import argparse
import collections
import csv
from decimal import Decimal
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil

FPS = 10
HERE = Path(__file__).resolve().parent
FIELDS = ['clip_id', 'event_id', 'source_id', 'source_file', 'source_timestamp_s', 'clip_timestamp_s',
          'frame_id', 'direction', 'origin_case_id']

spec = importlib.util.spec_from_file_location('prepare_flags', HERE/'d01_audit_selector_2026-10-31_230928/prepare_flags.py')
prepare_flags = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_flags)


def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write(path, fields, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def map_events(clips, events):
    """Same order and values as the export: clip by clip, then time, then event_id."""
    mapped, seen = [], collections.Counter()
    for clip in clips:
        start, end = Decimal(clip['source_start_s']), Decimal(clip['source_end_s'])
        inside = [e for e in events if e['source_id'] == clip['source_id'] and start <= Decimal(e['timestamp_s']) < end]
        for e in sorted(inside, key=lambda e: (float(e['timestamp_s']), e['event_id'])):
            local = Decimal(e['timestamp_s'])-start
            mapped.append(dict(clip_id=clip['clip_id'], event_id=e['event_id'], source_id=e['source_id'],
                               source_file=e['source_file'], source_timestamp_s=e['timestamp_s'],
                               clip_timestamp_s=f'{local:.3f}',
                               frame_id=str(min(int(clip['frames'])-1, int(local*FPS+Decimal('.5')))),
                               direction=e['direction'], origin_case_id=e['origin_case_id']))
            seen[e['event_id']] += 1
    if seen != collections.Counter(e['event_id'] for e in events):
        raise AssertionError('An event fell outside the clips or into two clips')
    return mapped


def support(line, proposals, events):
    """The DEC-083 sanity check on the corrected times."""
    by_source = collections.defaultdict(list)
    for e in events:
        by_source[e['source_id']].append(e)
    within = collections.Counter()
    for source, rows in by_source.items():
        path = next(Path(proposals).glob(f'worker_*/proposals/{source}.sqlite'))
        times = [float(e['timestamp_s']) for e in rows]
        found = prepare_flags.crossings(path, line, min(times)-10, max(times)+10)
        for e in rows:
            gaps = [abs(c-float(e['timestamp_s'])) for c, d in found if d == e['direction']]
            for limit in (1, 2):
                within[limit] += bool(gaps) and min(gaps) <= limit
    return dict(same_direction_within_1s=within[1], same_direction_within_2s=within[2], events=len(events))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--d01', type=Path, required=True)
    parser.add_argument('--old-audit', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--line', type=Path, required=True, help='locked Camera 1 line JSON')
    parser.add_argument('--proposals', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    clips = read(args.d01/'CLIPS.csv')
    previous = read(args.d01/'EVENTS.csv')
    if map_events(clips, read(args.old_audit/'events.csv')) != previous:
        raise AssertionError('Cannot reproduce the 18 Oct EVENTS.csv')
    events = read(args.audit/'events.csv')
    mapped = map_events(clips, events)
    if len({r['event_id'] for r in mapped}) != len(mapped):
        raise AssertionError('Duplicate event id')
    before = {r['event_id']: r for r in previous}
    after = {r['event_id']: r for r in mapped}
    moved_clip = [k for k in set(before) & set(after) if before[k]['clip_id'] != after[k]['clip_id']]
    if moved_clip:
        raise AssertionError(f'Events changed clip: {moved_clip}')
    if set(after)-set(before):
        raise AssertionError('The lock expects no added events')
    deleted = sorted(set(before)-set(after))
    moved = sorted(k for k in after if before[k]['source_timestamp_s'] != after[k]['source_timestamp_s'])
    if any(before[k]['direction'] != after[k]['direction'] for k in after):
        raise AssertionError('The lock expects no direction changes')

    per_clip = collections.defaultdict(list)
    for row in mapped:
        per_clip[row['clip_id']].append(row)
    new_clips = [dict(c, has_crossing=str(bool(per_clip[c['clip_id']]))) for c in clips]
    lost = [c['clip_id'] for old, c in zip(clips, new_clips) if old['has_crossing'] != c['has_crossing']]
    margins = []
    for row in mapped:
        clip = next(c for c in clips if c['clip_id'] == row['clip_id'])
        local = float(row['clip_timestamp_s'])
        margin = min(local, float(clip['duration_s'])-local)
        if margin < 20 and row['event_id'] in moved:
            margins.append(dict(clip_id=row['clip_id'], event_id=row['event_id'], margin_s=round(margin, 3),
                                before_margin_s=round(min(float(before[row['event_id']]['clip_timestamp_s']),
                                                          float(clip['duration_s'])-float(before[row['event_id']]['clip_timestamp_s'])), 3)))

    out = args.output
    (out/'labels').mkdir(mode=0o700, parents=True)
    write(out/'EVENTS.csv', FIELDS, mapped)
    write(out/'CLIPS.csv', list(clips[0]), new_clips)
    for clip in clips:
        write(out/'labels'/f"{clip['clip_id']}.csv", FIELDS, per_clip[clip['clip_id']])
    for name in ('events.csv', 'flags.json', 'flags_checked.json', 'manifest.json'):
        shutil.copy2(args.audit/name, out/f'audit_{name}')
    line = json.loads(args.line.read_text())
    splits = collections.Counter()
    split_of = {c['clip_id']: c['split'] for c in clips}
    for row in mapped:
        splits[f"{split_of[row['clip_id']]}_{row['direction']}"] += 1
    record = dict(
        status='camera1_events_locked', decided_by='owner', events=len(mapped),
        directions=dict(collections.Counter(r['direction'] for r in mapped)), split_directions=dict(sorted(splits.items())),
        deleted=deleted, moved_count=len(moved),
        largest_moves_s=sorted(((round(abs(float(before[k]['source_timestamp_s'])-float(after[k]['source_timestamp_s'])), 3), k)
                                for k in moved), reverse=True)[:8],
        clips_without_crossing_after_lock=lost, moved_events_under_20s_context=margins,
        counting_line_revision=line['revision'], support_check=support(line, args.proposals, events),
        previous_events_sha256=sha(args.d01/'EVENTS.csv'), previous_clips_sha256=sha(args.d01/'CLIPS.csv'),
        source_audit=str(args.audit), source_audit_events_sha256=sha(args.audit/'events.csv'),
        code_sha256=sha(__file__))
    (out/'LOCK.json').write_text(json.dumps(record, indent=2)+'\n')
    (out/'READ_FIRST.txt').write_text(
        'Locked Camera 1 event labels. Use EVENTS.csv, CLIPS.csv and labels/ from this folder, not the 18 Oct files above it.\n'
        'The 18 Oct files stay unchanged as the earlier version. LOCK.json lists what changed.\n'
        'Times were corrected by the owner watching the full recordings. Proposal-track flags only chose where to look.\n')
    files = sorted(p for p in out.rglob('*') if p.is_file())
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in files))
    print(json.dumps({k: v for k, v in record.items() if not k.endswith('sha256')}, indent=2))


if __name__ == '__main__':
    main()
