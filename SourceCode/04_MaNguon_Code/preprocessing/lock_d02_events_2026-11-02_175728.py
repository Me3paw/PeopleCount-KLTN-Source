#!/usr/bin/env python3
"""Lock the Camera 2 event labels and test clips (H5) into one new dated private package.

Reads the shared Camera 2 review CSV with the review tool's own EventStore (same parsing and file
lock) and the owner-checked 47-clip cut list of 2 Nov. Clip edges come from that cut list
unchanged; which events fall in which clip is recomputed from the saved times, because the owner
corrected events inside clips after the cut list was written. A clip contains an event when
start <= time < end, the same rule the review tool used. The lock stops if any reviewed event
falls outside every clip, or any unreviewed proposal lies inside a clip: the owner's second pass
checked whole clips, so an unreviewed row inside one would mean an unchecked crossing.
Unreviewed and deleted rows outside the clips stay in the copied source CSV and are not labels.
"""
import argparse
import collections
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

FPS = 10
CLIP_FRAMES = 1500  # 150 s at 10 FPS, the owner's clip length (2 Nov)
ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT/'04_MaNguon_Code/preprocessing/cam02_clip_review_2026-11-02_165446'
LINE = ROOT/'.private_data/line_lock_2026-11-01_191447/C02_2026-11-01_191424_2ca21196.json'
LINE_SHA256 = '7c671b2d98e371a0cfeb1fa856f1337abe0d280b1f5341589f4f8c707f3871dd'
QUIET = 'C02_PROPOSAL_046'  # owner, 2 Nov: the one quiet test clip (DEC-071)
EVENT_FIELDS = ['clip_id', 'event_id', 'source_id', 'source_file', 'source_timestamp_s', 'clip_timestamp_s',
                'frame_id', 'direction', 'origin', 'origin_case_id']
CLIP_FIELDS = ['clip_id', 'source_id', 'source_file', 'source_start_s', 'source_end_s', 'duration_s', 'frames',
               'start_frame', 'category', 'has_crossing', 'IN', 'OUT', 'split', 'session_key', 'boundary_limited', 'note']

sys.path.insert(0, str(TOOL))
spec = importlib.util.spec_from_file_location('event_store', TOOL/'event_store.py')
event_store = importlib.util.module_from_spec(spec)
spec.loader.exec_module(event_store)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, fields, rows):
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True, help='Camera 2 review folder holding IN_OUT_EVENTS.csv')
    parser.add_argument('--proposals', type=Path, required=True, help='owner-checked proposals.json')
    parser.add_argument('--expect-csv-sha256', required=True, help='hash of the event file the owner approved')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite a lock package')
    if sha(LINE) != LINE_SHA256:
        raise ValueError('Frozen Camera 2 line hash mismatch')

    store = event_store.EventStore(args.review, args.review)
    lock = store._locked()
    try:
        raw = store.csv_path.read_bytes()
        rows = store.rows()
        if store.csv_path.read_bytes() != raw:
            raise FileExistsError('Event file changed during the snapshot')
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    if hashlib.sha256(raw).hexdigest() != args.expect_csv_sha256:
        raise ValueError('Event file differs from the approved version')
    proposals_raw = args.proposals.read_bytes()
    cuts = json.loads(proposals_raw)['cuts']

    kept, unreviewed = [], []
    for row in rows:
        truth = row['human_truth']
        if truth is None:
            unreviewed.append(dict(source_id=row['source_id'], t=row['original_elapsed_s'], case_id=row['case_id']))
        elif not truth['deleted']:
            kept.append(dict(event_id=row['case_id'], source_id=row['source_id'], source_file=row['source_file'],
                             t=truth['timestamp_s'], direction=truth['direction'],
                             origin='owner_added' if row['is_manual'] else 'proposal_confirmed'))

    def inside(cut, source_id, t):
        return cut['source_id'] == source_id and cut['start_s'] <= t < cut['end_s']

    clips, events = [], []
    seen = collections.Counter()
    for cut in sorted(cuts, key=lambda c: c['clip_id']):
        start_frame = round(cut['start_s']*FPS)
        if abs(start_frame/FPS-cut['start_s']) > 1e-6 or round(cut['end_s']*FPS)-start_frame != CLIP_FRAMES:
            raise ValueError(f"{cut['clip_id']}: not a frame-aligned 150 s clip")
        if any(inside(cut, u['source_id'], u['t']) for u in unreviewed):
            raise AssertionError(f"{cut['clip_id']}: an unreviewed proposal lies inside the clip")
        mine = sorted((e for e in kept if inside(cut, e['source_id'], e['t'])), key=lambda e: (e['t'], e['event_id']))
        for e in mine:
            seen[e['event_id']] += 1
            local = e['t']-cut['start_s']
            events.append(dict(clip_id=cut['clip_id'], event_id=e['event_id'], source_id=e['source_id'],
                               source_file=e['source_file'], source_timestamp_s=f"{e['t']:.3f}",
                               clip_timestamp_s=f'{local:.3f}', frame_id=str(min(CLIP_FRAMES-1, int(local*FPS+.5))),
                               direction=e['direction'], origin=e['origin'], origin_case_id=e['event_id']))
        n = collections.Counter(e['direction'] for e in mine)
        quiet = not mine
        if quiet != (cut['clip_id'] == QUIET):
            raise AssertionError(f"{cut['clip_id']}: quiet status differs from the owner's check")
        clips.append(dict(clip_id=cut['clip_id'], source_id=cut['source_id'], source_file=cut['source_file'],
                          source_start_s=f"{cut['start_s']:.1f}", source_end_s=f"{cut['end_s']:.1f}",
                          duration_s='150.0', frames=CLIP_FRAMES, start_frame=start_frame,
                          category='quiet' if quiet else 'crossing_events', has_crossing=str(not quiet),
                          IN=n['IN'], OUT=n['OUT'], split='test', session_key=cut['source_id'],
                          boundary_limited=str(cut['boundary_limited']),
                          note='quiet after the owner deleted its one proposed crossing' if quiet else ''))
    if seen != collections.Counter(e['event_id'] for e in kept) or max(seen.values()) != 1:
        raise AssertionError('A reviewed event is outside every clip or in two clips')
    for a, b in zip(clips, clips[1:]):
        if a['source_id'] == b['source_id'] and float(a['source_end_s']) > float(b['source_start_s']):
            raise AssertionError(f"{a['clip_id']} and {b['clip_id']} overlap")

    out = args.output
    (out/'labels').mkdir(mode=0o700, parents=True)
    write(out/'EVENTS.csv', EVENT_FIELDS, events)
    write(out/'CLIPS.csv', CLIP_FIELDS, clips)
    for clip in clips:
        write(out/'labels'/f"{clip['clip_id']}.csv", EVENT_FIELDS, [e for e in events if e['clip_id'] == clip['clip_id']])
    (out/'source_IN_OUT_EVENTS.csv').write_bytes(raw)
    shutil.copy2(args.proposals, out/'source_proposals.json')
    line = json.loads(LINE.read_text())
    record = dict(
        status='camera2_events_locked', decided_by='owner', split='test', clips=len(clips),
        quiet_clips=[c['clip_id'] for c in clips if c['category'] == 'quiet'],
        recordings=sorted({c['source_id'] for c in clips}), events=len(events),
        directions=dict(collections.Counter(e['direction'] for e in events)),
        origins=dict(collections.Counter(e['origin'] for e in events)),
        unreviewed_outside_clips=len(unreviewed), clip_rule='start <= event time < end; 150 s; no overlap',
        counting_line=str(LINE.relative_to(ROOT)), counting_line_revision=line['revision'], counting_line_sha256=LINE_SHA256,
        source_csv=str(store.csv_path.relative_to(ROOT)), source_csv_sha256=hashlib.sha256(raw).hexdigest(),
        source_proposals_sha256=hashlib.sha256(proposals_raw).hexdigest(), code_sha256=sha(__file__))
    (out/'LOCK.json').write_text(json.dumps(record, indent=2)+'\n')
    (out/'READ_FIRST.txt').write_text(
        'Locked Camera 2 test labels (H5). Use EVENTS.csv, CLIPS.csv and labels/ from this folder.\n'
        'Clip IDs keep the C02_PROPOSAL_ names the owner checked. Times are in source-recording seconds\n'
        'and clip seconds; clip frame f is source frame start_frame + f at 10 FPS.\n'
        'The owner found events in a sparse pass over the recordings, then watched every clip in full.\n'
        'Unreviewed proposal rows in source_IN_OUT_EVENTS.csv lie outside the clips and are not labels.\n')
    files = sorted(p for p in out.rglob('*') if p.is_file())
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in files))
    print(json.dumps({k: v for k, v in record.items() if not k.endswith('sha256')}, indent=2))


if __name__ == '__main__':
    main()
