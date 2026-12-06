"""Export reviewed D01 events and proposed ranges without editing or cutting videos."""
import argparse
from collections import Counter
from datetime import datetime
import csv
import hashlib
import io
import json
import os
from pathlib import Path

FIELDS=['event_id','source_id','source_file','timestamp_s','direction','origin_case_id']


def propose_cuts(events,recordings):
    cuts=[]
    for recording in recordings:
        local=sorted((e for e in events if e['source_id']==recording['source_id']),key=lambda e:(float(e['timestamp_s']),e['event_id']))
        groups=[]
        for event in local:
            if groups and float(event['timestamp_s'])-float(groups[-1][0]['timestamp_s'])<=80:
                groups[-1].append(event)
            else:groups.append([event])
        for index,group in enumerate(groups,1):
            first,last=float(group[0]['timestamp_s']),float(group[-1]['timestamp_s'])
            duration=min(recording['duration_s'],max(60,last-first+40))
            start=max(0,min(first-20,recording['duration_s']-duration));end=start+duration
            assert start<=first<=last<=end and end-start<=120.000001
            cuts.append(dict(cut_id=f"{recording['source_id']}_CUT{index:03d}",source_id=recording['source_id'],
                start_s=round(start,3),end_s=round(end,3),event_ids=[e['event_id'] for e in group],status='proposed_not_trimmed'))
    return dict(schema_version=1,config=dict(min_seconds=60,max_seconds=120,context_seconds=20),cuts=cuts)


def prepare(review_root,output):
    source_csv=review_root/'IN_OUT_EVENTS.csv';source_bytes=source_csv.read_bytes();source_hash=hashlib.sha256(source_bytes).hexdigest()
    manifest=json.loads((review_root/'review_manifest.json').read_text());recordings=[]
    for item in manifest['recordings']:
        ready=item['ready'];source=ready['source']
        if source['camera']!='C01':continue
        if not source['filename'].startswith('D01_'):raise ValueError('D01 filename/camera mismatch')
        offset=float(ready.get('source_offset_s',0))
        if offset!=0:raise ValueError('D01 full recordings must have zero source offset')
        video=Path(item['video']).resolve(strict=True)
        if not video.is_file():raise ValueError('Missing full recording')
        geometry_file=review_root/'camera_geometry/C01.json'
        if not geometry_file.exists():geometry_file=Path(item['root'])/'geometry/C01.json'
        saved_geometry=json.loads(geometry_file.read_text())
        geometry={k:saved_geometry[k] for k in ['camera','width','height','line_normalized','in_side_sign','revision'] if k in saved_geometry}
        recordings.append(dict(source_id=source['id'],source_file=source['filename'],video=str(video),width=source['width'],height=source['height'],
            fps=10,frames=int(ready['sampled_frames']),offset_s=0,duration_s=float(ready['sampled_duration_s']),geometry=geometry))
    recordings.sort(key=lambda r:r['source_file']);by_source={r['source_file']:r for r in recordings}
    reader=csv.DictReader(io.StringIO(source_bytes.decode('utf-8-sig')));headers=reader.fieldnames;decisions=[r for r in reader if r['camera']=='C01'];events=[]
    for row in decisions:
        if not row.get('human_truth'):raise ValueError('A D01 decision is still unreviewed: '+row['case_id'])
        truth=json.loads(row['human_truth'])
        if truth['deleted']:continue
        recording=by_source[row['source_file']];timestamp=float(truth['timestamp_s'])
        if not 0<=timestamp<recording['duration_s'] or truth['direction'] not in ['IN','OUT']:raise ValueError('Invalid reviewed D01 event')
        events.append(dict(event_id=row['case_id'],source_id=recording['source_id'],source_file=row['source_file'],timestamp_s=f'{timestamp:.3f}',direction=truth['direction'],origin_case_id=row['case_id']))
    if len({e['event_id'] for e in events})!=len(events):raise ValueError('Duplicate event identities')
    events.sort(key=lambda e:(e['source_file'],float(e['timestamp_s']),e['event_id']))
    os.umask(0o077);output.mkdir(parents=True,mode=0o700,exist_ok=False)
    with (output/'source_D01_DECISIONS.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=headers);writer.writeheader();writer.writerows(decisions)
    with (output/'events.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=FIELDS);writer.writeheader();writer.writerows(events)
    (output/'events.initial.csv').write_bytes((output/'events.csv').read_bytes())
    cuts=propose_cuts(events,recordings);(output/'proposed_cuts.json').write_text(json.dumps(cuts,indent=2)+'\n')
    state=dict(schema_version=1,session_id=hashlib.sha256(f'{output.resolve()}:{source_hash}'.encode()).hexdigest()[:16],camera='C01',
        status='human_audit_in_progress_not_frozen',created_at=datetime.now().astimezone().isoformat(),source_csv_sha256=source_hash,
        source_csv=str(source_csv.resolve()),initial_events_sha256=hashlib.sha256((output/'events.csv').read_bytes()).hexdigest(),
        source_d01_decisions_sha256=hashlib.sha256((output/'source_D01_DECISIONS.csv').read_bytes()).hexdigest(),recordings=recordings)
    (output/'manifest.json').write_text(json.dumps(state,indent=2)+'\n')
    summary=dict(recordings=len(recordings),reviewed_decisions=len(decisions),rejected_decisions=len(decisions)-len(events),accepted_events=len(events),directions=dict(Counter(e['direction'] for e in events)),proposed_cut_ranges=len(cuts['cuts']),video_files_created=0,source_csv_changed=source_csv.read_bytes()!=source_bytes)
    (output/'PREPARATION_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    (output/'READ_FIRST.txt').write_text('D01 working audit copy. Reviewed accepted events only; rejected source decisions remain in source_D01_DECISIONS.csv.\nFull existing 10 FPS recordings are referenced in place; no video has been trimmed or encoded.\nSave in the audit selector updates this audit copy, not the original IN_OUT_EVENTS.csv.\nProposed cut ranges are previews, not frozen selection or exported clips. New flags outside ranges need a later proposal update.\nCamera 2 is excluded. This is not an annotation freeze.\n')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--review-root',required=True,type=Path);parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    print(json.dumps(prepare(args.review_root,args.output),indent=2))

if __name__=='__main__':main()
