"""Export D01 reviewed events and bounded human-verified support clips locally."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from decimal import Decimal
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time

FPS = 10
EVENT_FIELDS = ['clip_id','event_id','source_id','source_file','source_timestamp_s','clip_timestamp_s','frame_id','direction','origin_case_id']

def sha(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def write_json(path,value):
    temporary=path.with_suffix('.partial.json');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def write_csv(path,rows,fields):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def event_windows(events,recording):
    ordered=sorted(events,key=lambda e:(float(e['timestamp_s']),e['event_id']))
    stamps=[float(e['timestamp_s']) for e in ordered];total=int(recording['frames']);n=len(stamps)
    best=[None]*(n+1);best[n]=((0,0),[])
    # Midpoints in quiet gaps keep adjacent exports disjoint. All known events need 20 seconds of context unless the source itself ends.
    for i in range(n-1,-1,-1):
        for j in range(i,n):
            first,last=stamps[i],stamps[j]
            a=max(0,math.floor((first-20)*FPS+1e-8));b=min(total,math.ceil((last+20)*FPS-1e-8))
            length=max(60*FPS,b-a)
            if length>120*FPS:break
            left=0 if i==0 else math.ceil((stamps[i-1]+first)*FPS/2-1e-8)
            right=total if j==n-1 else math.floor((last+stamps[j+1])*FPS/2+1e-8)
            low=max(left,b-length);high=min(a,right-length)
            if low>high or best[j+1] is None:continue
            start=max(low,min(high,round((first+last)*FPS/2-length/2)))
            cost=(best[j+1][0][0]+1,best[j+1][0][1]+length)
            candidate=dict(start_frame=start,end_frame=start+length,event_ids=[e['event_id'] for e in ordered[i:j+1]])
            if best[i] is None or cost<best[i][0]:best[i]=(cost,[candidate]+best[j+1][1])
    if best[0] is None:raise ValueError('Cannot preserve 20-second context in 60-120s disjoint clips; human decision needed: '+recording['source_file'])
    return best[0][1]


def build_plan(manifest,events,support):
    recordings={r['source_id']:r for r in manifest['recordings']};by_name={r['source_file']:r for r in recordings.values()};seen=set()
    for e in events:
        if e['event_id'] in seen:raise ValueError('Duplicate event ID')
        seen.add(e['event_id']);r=recordings[e['source_id']]
        if r['source_file']!=e['source_file'] or not r['source_file'].startswith('D01_') or not 0<=float(e['timestamp_s'])<r['duration_s'] or e['direction'] not in ['IN','OUT']:raise ValueError('Invalid D01 event')
    clips=[]
    for r in sorted(recordings.values(),key=lambda x:x['source_file']):
        if r['fps']!=FPS or r['offset_s']!=0 or not r['source_file'].startswith('D01_'):raise ValueError('Expected full D01 10 FPS source')
        local=[e for e in events if e['source_id']==r['source_id']]
        for w in event_windows(local,r):
            clips.append(dict(w,clip_id=f'C01_EVENT_{len(clips)+1:03d}',source_id=r['source_id'],category='crossing_events',note='Recomputed from final D01 audit, including manually added/moved events'))
    event_count=len(clips)
    for index,(category,filename,start,end,note) in enumerate(support,1):
        r=by_name[filename]
        if not 0<=start<end<=r['duration_s']:raise ValueError('Support interval outside source')
        if any(e['source_file']==filename and start<=float(e['timestamp_s'])<end for e in events):raise ValueError('Human no-crossing interval conflicts with event labels: '+filename)
        clips.append(dict(clip_id=f'C01_SUPPORT_{index:02d}_{category}',source_id=r['source_id'],category=category,note=note,start_frame=start*FPS,end_frame=end*FPS,event_ids=[]))
    mapped=[]
    for clip in clips:
        r=recordings[clip['source_id']];start=clip['start_frame']/FPS;end=clip['end_frame']/FPS
        relevant=sorted((e for e in events if e['source_id']==r['source_id'] and start<=float(e['timestamp_s'])<end),key=lambda e:(float(e['timestamp_s']),e['event_id']))
        if {e['event_id'] for e in relevant}!=set(clip['event_ids']):raise AssertionError('Boundary contains unexpected/missing event')
        clip.update(source_file=r['source_file'],video_source=r['video'],source_start_s=start,source_end_s=end,duration_s=end-start,frames=clip['end_frame']-clip['start_frame'],fps=FPS,width=r['width'],height=r['height'],geometry=r['geometry'],split='unassigned',session_key='C01_'+r['source_file'][4:12],has_crossing=bool(relevant))
        clip['edge_context_exceptions']=[]
        for e in relevant:
            t=float(e['timestamp_s']);before=t-start;after=end-t
            if min(before,after)<20-1e-6:
                if not (clip['start_frame']==0 and before<20 or clip['end_frame']==r['frames'] and after<20):raise AssertionError('Artificial boundary too close to known event')
                clip['edge_context_exceptions'].append(dict(event_id=e['event_id'],before_s=round(before,3),after_s=round(after,3),reason='Original recording boundary limits available context'))
            local=Decimal(e['timestamp_s'])-Decimal(str(start));frame=min(clip['frames']-1,int(local*FPS+Decimal('.5')))
            mapped.append(dict(clip_id=clip['clip_id'],event_id=e['event_id'],source_id=e['source_id'],source_file=e['source_file'],source_timestamp_s=e['timestamp_s'],clip_timestamp_s=f'{local:.3f}',frame_id=frame,direction=e['direction'],origin_case_id=e.get('origin_case_id','')))
    if Counter(e['event_id'] for e in mapped)!=Counter(e['event_id'] for e in events):raise AssertionError('Events duplicated or omitted')
    for sid in recordings:
        local=sorted((c for c in clips if c['source_id']==sid),key=lambda c:c['start_frame'])
        if any(a['end_frame']>b['start_frame'] for a,b in zip(local,local[1:])):raise AssertionError('Export ranges overlap')
    return dict(schema_version=1,camera='C01',status='human_audited_events_export_not_scientific_freeze',preferred_event_context_s=20,event_clip_limits_s=[60,120],support_bounds='User verified; never extend beyond specified bounds',clips=clips,event_clips=event_count,support_clips=len(support),events=mapped)


def prepare(audit_root,output,support):
    manifest_bytes=(audit_root/'manifest.json').read_bytes();event_bytes=(audit_root/'events.csv').read_bytes()
    manifest=json.loads(manifest_bytes);events=list(csv.DictReader(io.StringIO(event_bytes.decode('utf-8-sig'))));plan=build_plan(manifest,events,support)
    output.mkdir(parents=True,mode=0o700,exist_ok=False)
    for folder in ['clips','labels','mapping','logs']: (output/folder).mkdir(mode=0o700)
    (output/'audit_manifest.snapshot.json').write_bytes(manifest_bytes);(output/'audited_events.snapshot.csv').write_bytes(event_bytes)
    plan.update(source_audit_root=str(audit_root.resolve()),source_audit_events_sha256=hashlib.sha256(event_bytes).hexdigest(),source_audit_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),created_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    write_json(output/'selection.json',plan)
    write_csv(output/'EVENTS.csv',plan['events'],EVENT_FIELDS)
    fields=['clip_id','source_id','source_file','source_start_s','source_end_s','duration_s','frames','category','has_crossing','split','session_key','note']
    write_csv(output/'CLIPS.csv',[{k:c[k] for k in fields} for c in plan['clips']],fields)
    for c in plan['clips']:
        write_csv(output/'labels'/(c['clip_id']+'.csv'),[e for e in plan['events'] if e['clip_id']==c['clip_id']],EVENT_FIELDS)
        write_json(output/'mapping'/(c['clip_id']+'.json'),c)
    (output/'READ_FIRST.txt').write_text('Private D01 clips from the final saved audit snapshot. Original full recordings and source labels are preserved.\nclips/: clean, uncensored 1920x1080 10 FPS H.264 videos; labels/: reviewed IN/OUT events, including empty CSV files for negative clips.\nCLIPS.csv maps every clip to its full recording; EVENTS.csv keeps exact original and clip elapsed timestamps. frame_id is nearest 10 FPS frame, zero based.\nAll current reviewed events occur exactly once. Boundaries were recomputed with 20 seconds context except where the original recording itself ends. Additional support clips remain within user-verified bounds; projector support is exactly 50 seconds.\nSource bounds use start-inclusive/end-exclusive frames. GPU encoding is a second high-quality lossy encode; no resize, censoring, or inference is applied.\nNo CVAT changes or train/validation split assignment is performed. Boxes are not ground truth and have not been exported here. Human event audit is not an independent QA or scientific freeze.\nThe uncensored input is private; do not distribute these clips as a public demo.\n')
    return plan


def probe(path):
    result=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,r_frame_rate,width,height,start_time','-show_entries','format=duration','-of','json',str(path)],capture_output=True,text=True,check=True,timeout=30)
    return json.loads(result.stdout)


def export_one(clip,output):
    name=clip['clip_id'];target=output/'clips'/(name+'.mp4');proof=output/'mapping'/(name+'.verified.json')
    if target.exists():
        if not proof.exists():raise ValueError('Existing video needs inspection: '+str(target))
        saved=json.loads(proof.read_text())
        if saved['sha256']!=sha(target):raise ValueError('Changed exported video: '+name)
        return saved
    temporary=target.with_suffix('.partial.mp4');command=['ffmpeg','-hide_banner','-v','error','-nostdin','-n','-threads','2','-ss',str(clip['source_start_s']),'-i',clip['video_source'],'-map','0:v:0','-frames:v',str(clip['frames']),'-an','-vf','setpts=N/(10*TB)','-filter_threads','1','-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','18','-b:v','0','-pix_fmt','yuv420p','-fps_mode','passthrough','-movflags','+faststart',str(temporary)]
    started=time.monotonic()
    with (output/'logs'/(name+'.log')).open('ab') as log:
        subprocess.run(command,stdout=subprocess.DEVNULL,stderr=log,check=True,timeout=600)
        info=probe(temporary);stream=info['streams'][0]
        if int(stream['nb_frames'])!=clip['frames'] or stream['r_frame_rate']!='10/1' or stream['width']!=clip['width'] or stream['height']!=clip['height'] or abs(float(info['format']['duration'])-clip['duration_s'])>.011 or abs(float(stream['start_time']))>.0001:raise AssertionError('Clip format/frame mapping mismatch: '+name)
        subprocess.run(['ffmpeg','-v','error','-xerror','-nostdin','-threads','2','-i',str(temporary),'-map','0:v:0','-f','null','-'],stdout=subprocess.DEVNULL,stderr=log,check=True,timeout=600)
    temporary.rename(target)
    result=dict(clip_id=name,sha256=sha(target),bytes=target.stat().st_size,frames=clip['frames'],duration_s=clip['duration_s'],format=info,decode_all_frames_passed=True,elapsed_s=round(time.monotonic()-started,2),command=command)
    write_json(proof,result);return result


def run_exports(output,workers):
    plan=json.loads((output/'selection.json').read_text());started=time.monotonic();results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(export_one,c,output):c for c in plan['clips']}
        for future in as_completed(futures):
            result=future.result();results.append(result);elapsed=time.monotonic()-started
            print(f"EXPORTED {len(results)}/{len(futures)} {result['clip_id']} {elapsed:.1f}s elapsed",flush=True)
            write_json(output/'progress.json',dict(complete=len(results),total=len(futures),elapsed_s=round(elapsed,1)))
    current=Path(plan['source_audit_root'])/'events.csv'
    summary=dict(status='complete_export_independent_qa_and_split_pending',clips=len(results),event_clips=plan['event_clips'],support_clips=plan['support_clips'],events=len(plan['events']),directions=dict(Counter(e['direction'] for e in plan['events'])),video_seconds=sum(c['duration_s'] for c in plan['clips']),bytes=sum(r['bytes'] for r in results),elapsed_s=round(time.monotonic()-started,1),encoder='h264_nvenc cq18; CPU decode and verification; two bounded workers',source_events_unchanged_since_snapshot=sha(current)==plan['source_audit_events_sha256'],boundary_exceptions=[dict(clip_id=c['clip_id'],events=c['edge_context_exceptions']) for c in plan['clips'] if c['edge_context_exceptions']],results=sorted(results,key=lambda x:x['clip_id']))
    write_json(output/'EXPORT_VERIFIED.json',summary)
    (output/'SHA256SUMS').write_text(''.join(r['sha256']+'  clips/'+r['clip_id']+'.mp4\n' for r in summary['results']))
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--audit-root',type=Path);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--support',type=Path,help='JSON rows: [category,source file,start seconds,end seconds,note]');parser.add_argument('--export',action='store_true');parser.add_argument('--workers',type=int,default=2);args=parser.parse_args();os.umask(0o077)
    if not 1<=args.workers<=2:raise ValueError('Use one or two workers')
    if not (args.output/'selection.json').exists():
        if args.audit_root is None:parser.error('--audit-root required for a new export')
        support = json.loads(args.support.read_text()) if args.support else []
        plan=prepare(args.audit_root,args.output,support);print(json.dumps(dict(event_clips=plan['event_clips'],support_clips=plan['support_clips'],events=len(plan['events']),minutes=round(sum(c['duration_s'] for c in plan['clips'])/60,2))),flush=True)
    if args.export:run_exports(args.output,args.workers)

if __name__=='__main__':main()
