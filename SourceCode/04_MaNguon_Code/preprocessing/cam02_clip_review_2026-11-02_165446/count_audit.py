"""Scan cached track-box counts for human review; never create ground truth."""
import argparse
from array import array
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from statistics import median


def persistent_counts(rows,frames,minimum_frames):
    changes=array('i',[0])*(frames+1)
    previous_id=None;first=last=None;segments=qualified=0
    def finish():
        nonlocal segments,qualified
        if first is None:return
        segments+=1
        if last-first+1>=minimum_frames:
            changes[first]+=1;changes[last+1]-=1;qualified+=1
    for frame,track_id in rows:
        if not 0<=frame<frames:raise ValueError('Track frame outside usable part')
        if track_id!=previous_id or last is None or frame!=last+1:
            finish();first=frame
        previous_id=track_id;last=frame
    finish()
    counts=array('H',[0])*frames;active=0
    for frame in range(frames):active+=changes[frame];counts[frame]=active
    return counts,dict(track_segments=segments,persistent_segments=qualified)


def count_changes(counts, fps=10):
    per_second=[median(counts[s:s+fps]) for s in range(0,len(counts),fps)]
    changes=[]
    for second in range(2,len(per_second)-2):
        before=median(per_second[second-2:second]);after=median(per_second[second:second+2])
        delta=after-before
        if abs(delta)<1:continue
        direction='IN' if delta>0 else 'OUT'
        item=dict(part_time_s=float(second),before=before,after=after,delta=delta,
                  expected_direction=direction,expected_events=max(1,math.floor(abs(delta))))
        if changes and changes[-1]['expected_direction']==direction and second-changes[-1]['part_time_s']<=5:
            if abs(delta)>abs(changes[-1]['delta']):changes[-1]=item
        else:changes.append(item)
    return changes


def classify_cases(cases,events,radius=10):
    from bisect import bisect_left,bisect_right
    grouped={}
    for event in events:
        truth=event.get('human_truth')
        truth=truth or dict(timestamp_s=event['original_elapsed_s'],direction=event['proposed_direction'],deleted=False)
        grouped.setdefault(event['source_id'],[]).append((truth['timestamp_s'],event,truth))
    for group in grouped.values():group.sort(key=lambda item:(item[0],item[1]['case_id']))
    result=[]
    for case in cases:
        group=grouped.get(case['source_id'],[]);times=[item[0] for item in group]
        start=bisect_left(times,case['original_elapsed_s']-radius);end=bisect_right(times,case['original_elapsed_s']+radius)
        nearby=group[start:end]
        matching=[e for _,e,t in nearby if not t['deleted'] and t['direction']==case['expected_direction']]
        if len(matching)>=case['expected_events']:continue
        attached=[e['case_id'] for _,e,_ in nearby if not e.get('is_suspicious')]
        result.append(dict(case,matched_events=len(matching),nearby_case_ids=attached))
    return result


def scan(work):
    recording,minimum_seconds=work
    ready=recording['ready'];source=ready['source'];sid=source['id'];frames=int(ready['sampled_frames'])
    db=Path(recording.get('database') or Path(recording['root'])/'proposals'/(sid+'.sqlite')).resolve(strict=True)
    with sqlite3.connect(f'file:{db}?mode=ro',uri=True) as conn:
        counts,stats=persistent_counts(conn.execute('SELECT frame,track_id FROM tracks ORDER BY track_id,frame'),frames,math.ceil(minimum_seconds*10))
    offset=float(ready.get('source_offset_s',0));duration=float(ready.get('sampled_duration_s',frames/10))
    cases=[]
    for change in count_changes(counts):
        t=change['part_time_s'];key=hashlib.sha256(f"box-count-v1:{sid}:{t}:{change['expected_direction']}".encode()).hexdigest()[:32]
        cases.append(dict(change,case_id=f'{sid}_manual_{key}',source_id=sid,camera=source['camera'],
            original_elapsed_s=t+offset,review_start_s=max(0,t-30)+offset,review_end_s=min(duration,t+30)+offset))
    print(sid,source['camera'],len(cases),'persistent-count changes',stats,flush=True)
    return dict(source_id=sid,database=str(db),bytes=db.stat().st_size,mtime_ns=db.stat().st_mtime_ns,**stats,cases=cases)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3);parser.add_argument('--persistence-seconds',type=float,required=True)
    args=parser.parse_args();os.umask(0o077)
    if not math.isfinite(args.persistence_seconds) or args.persistence_seconds<=0:parser.error('Persistence seconds must be positive')
    manifest=json.loads((args.review_root/'review_manifest.json').read_text())
    args.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:parts=list(pool.map(scan,[(r,args.persistence_seconds) for r in manifest['recordings']]))
    cases=[case for part in parts for case in part.pop('cases')]
    payload=dict(schema_version=2,state='unverified_coordinate_audit',created_at=datetime.now().astimezone().isoformat(),
        config=dict(fps=10,persistence_seconds=args.persistence_seconds,persistence_rule='consecutive tracked boxes; qualified runs are backfilled to their first frame',median_window_seconds=2,minimum_count_change=1,merge_gap_seconds=5,matching_radius_seconds=10,review_window_seconds=60),
        notes=['Only uninterrupted track runs lasting at least the requested persistence duration contribute to the counts.',
               'Count changes may be occlusion, detector flicker, or a missed crossing; human verification is required.',
               'Parts are scanned independently; no continuity is inferred across recording boundaries or the removed C02 gap.',
               'Camera 2 is annotation review only; no model or threshold is tuned from its results.'],parts=parts,cases=cases)
    path=args.output/'audit.json';path.write_text(json.dumps(payload,indent=2)+'\n')
    print('COMPLETE',len(cases),'raw count changes;',path,flush=True)


if __name__=='__main__':main()
