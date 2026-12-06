#!/usr/bin/env python3
"""Snapshot saved Camera 2 events into padded clip proposals, preserving sources."""
import argparse
from collections import Counter, defaultdict
from bisect import bisect_left
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path

from event_store import EventStore

FPS = 10
MINIMUM = 150
MAXIMUM = 150
RULES = dict(clip_seconds=150, padding='flexible around event clusters',
             group_gap_s=None, overlap_allowed=False,
             objective='fewest clips covering every saved event once; balance remaining context',fps=FPS)


def source_cuts(events,recording):
    events=sorted(events,key=lambda e:(e['timestamp_s'],e['event_id']))
    offset=recording['offset']
    size=round(recording['duration']*FPS)
    length=150*FPS
    if size<length:
        raise ValueError('Recording part is shorter than 150 seconds; owner decision required')
    frames=[math.floor((e['timestamp_s']-offset)*FPS+1e-8) for e in events]
    if not all(0<=frame<size for frame in frames):
        raise ValueError('Saved event outside its usable recording part')
    occupied=set(frames)
    # At frame f, every event before f has been covered. Empty frames may be
    # skipped; a clip advances exactly 150 s. This finds the fewest disjoint
    # clips without imposing a gap or reserving a fixed amount of padding.
    # Among equally small sets, reward balanced context around each cluster.
    scores=[None]*(size+1)
    parents=[None]*(size+1)
    scores[0]=(0,0)
    for start in range(size):
        score=scores[start]
        if score is None:
            continue
        if start not in occupied and (scores[start+1] is None or score<scores[start+1]):
            scores[start+1]=score
            parents[start+1]=(start,False)
        end=start+length
        if end>size:
            continue
        first,last=bisect_left(frames,start),bisect_left(frames,end)
        if first==last:
            continue
        before,after=frames[first]-start,end-1-frames[last-1]
        candidate=(score[0]+1,score[1]-before*after)
        if scores[end] is None or candidate<scores[end]:
            scores[end]=candidate
            parents[end]=(start,True)
    if scores[size] is None:
        raise ValueError('Cannot place non-overlapping 150-second clips for these events')
    intervals=[]
    position=size
    while position:
        previous,is_clip=parents[position]
        if is_clip:
            intervals.append((previous,position))
        position=previous
    intervals.reverse()
    cuts=[]
    for start,end in intervals:
        first,last=bisect_left(frames,start),bisect_left(frames,end)
        group=events[first:last]
        source_start,source_end=round(offset+start/FPS,3),round(offset+end/FPS,3)
        cuts.append(dict(source_id=group[0]['source_id'],source_file=recording['source_file'],
            start_s=source_start,end_s=source_end,duration_s=150.0,
            event_ids=[e['event_id'] for e in group],counts=dict(Counter(e['direction'] for e in group)),
            padding_before_s=round(group[0]['timestamp_s']-source_start,3),
            padding_after_s=round(source_end-group[-1]['timestamp_s'],3),
            boundary_limited=start==0 or end==size,context_overlaps=[],
            status='proposed_pending_owner_final_check'))
    return cuts


def propose(events,recordings):
    grouped=defaultdict(list)
    for event in events:
        grouped[event['source_id']].append(event)
    cuts=[]
    for sid in sorted(grouped):
        cuts.extend(source_cuts(grouped[sid],recordings[sid]))
    cuts.sort(key=lambda c:(c['source_file'],c['start_s'],c['source_id']))
    for index,cut in enumerate(cuts,1):
        cut['clip_id']=f'C02_PROPOSAL_{index:03d}'
    for sid in grouped:
        local=sorted((c for c in cuts if c['source_id']==sid),key=lambda c:c['start_s'])
        if any(a['end_s']>b['start_s'] for a,b in zip(local,local[1:])):
            raise AssertionError('Clip proposals must not overlap')
    return cuts


def write_csv(path, fields, rows):
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def build(review,output):
    os.umask(0o077)
    if output.exists():
        raise FileExistsError('Refusing to overwrite a proposal package')
    store=EventStore(review,review)
    lock=store._locked()
    try:
        original=store.csv_path.read_bytes()
        rows=store.rows()
        manifest=store.manifest_path.read_bytes()
        if original != store.csv_path.read_bytes():
            raise FileExistsError('The saved event file changed during snapshot')
    finally:
        import fcntl
        fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
        lock.close()
    events=[]
    for row in rows:
        truth=row['human_truth']
        if not truth or truth['deleted']:
            continue
        events.append(dict(event_id=row['case_id'],source_id=row['source_id'],
            source_file=row['source_file'],timestamp_s=float(truth['timestamp_s']),direction=truth['direction']))
    if not events:
        raise ValueError('No saved, undeleted Camera 2 events')
    cuts=propose(events,store.recordings)
    memberships=Counter(eid for cut in cuts for eid in cut['event_ids'])
    if memberships != Counter(e['event_id'] for e in events):
        raise AssertionError('Each saved event must belong to exactly one proposed clip')
    for event in events:
        if sum(cut['source_id']==event['source_id'] and cut['start_s']<=event['timestamp_s']<cut['end_s'] for cut in cuts)!=1:
            raise AssertionError('A saved event would appear in more than one proposed clip')
    by_id={e['event_id']:e for e in events}
    for cut in cuts:
        assert MINIMUM <= cut['duration_s'] <= MAXIMUM
        assert all(cut['start_s'] <= by_id[eid]['timestamp_s'] < cut['end_s'] for eid in cut['event_ids'])
    package=dict(schema_version=1,status='proposed_pending_owner_final_check',
        created_at=datetime.now().astimezone().isoformat(),rules=RULES,
        source_csv_sha256=hashlib.sha256(original).hexdigest(),
        source_manifest_sha256=hashlib.sha256(manifest).hexdigest(),
        selected_events=len(events),counts=dict(Counter(e['direction'] for e in events)),
        preserved_unreviewed=sum(not r['human_truth'] for r in rows),
        preserved_deleted=sum(bool(r['human_truth'] and r['human_truth']['deleted']) for r in rows),
        media_trimmed=False,event_labels_changed=False,cuts=cuts)
    output.mkdir(mode=0o700,parents=True)
    (output/'source_IN_OUT_EVENTS.csv').write_bytes(original)
    (output/'source_review_manifest.json').write_bytes(manifest)
    (output/'proposals.json').write_text(json.dumps(package,indent=2)+'\n')
    write_csv(output/'CLIPS.csv',['clip_id','source_id','source_file','start_s','end_s','duration_s','IN','OUT','boundary_limited'],[
        {**{key:cut[key] for key in ['clip_id','source_id','source_file','start_s','end_s','duration_s','boundary_limited']},
         'IN':cut['counts'].get('IN',0),'OUT':cut['counts'].get('OUT',0)} for cut in cuts])
    write_csv(output/'EVENTS.csv',['clip_id','event_id','source_id','source_file','source_timestamp_s','clip_timestamp_s','direction'],[
        dict(clip_id=cut['clip_id'],event_id=eid,source_id=cut['source_id'],source_file=cut['source_file'],
             source_timestamp_s=by_id[eid]['timestamp_s'],clip_timestamp_s=round(by_id[eid]['timestamp_s']-cut['start_s'],6),
             direction=by_id[eid]['direction']) for cut in cuts for eid in cut['event_ids']])
    assert store.csv_path.read_bytes()==original
    print(json.dumps(dict(clips=len(cuts),events=len(events),counts=package['counts'],
        shortest=min(c['duration_s'] for c in cuts),longest=max(c['duration_s'] for c in cuts),
        boundary_limited=sum(c['boundary_limited'] for c in cuts),output=str(output))))
    return package


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--review-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    build(args.review_root,args.output)
