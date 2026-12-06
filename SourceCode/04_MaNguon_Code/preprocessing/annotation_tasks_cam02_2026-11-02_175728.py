#!/usr/bin/env python3
"""Camera 2 part of H6 (DEC-081): draw the three full-label test clips, cut them and load CVAT.

Draw: same rule as the Camera 1 draw (annotation_plan_2026-10-28_012256/draw.py), seed 42,
sampled among the locked Camera 2 clips that have crossings. Cut: same ffmpeg settings as the
Camera 1 clip export; clip frame f is source frame start_frame + f on the 10 FPS grid, checked by
comparing decoded frames with the source. Boxes and IDs are the existing 17 Oct RT-DETR-L/BoT-SORT
proposals cut to each clip; nothing is re-detected. Camera 2 is the final test set: these boxes are
for scoring only and never for training (DEC-056). Login uses the CSRF-aware session() of the
1 Nov export script, because the 18 Oct helper's login now fails with 403.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT/'03_DuLieu/private/d02/events_final_2026-11-02_175728'
MANIFEST = ROOT/'.private_data/cam02_event_review_2026-11-01_134327/review_manifest.json'
PROJECT_ID = 4  # 'PeopleCount annotation 2026-10-28 (DEC-081)', holding the Camera 1 tasks
SUBSET = 'H6_test_full'
FPS, FRAMES = 10, 1500
CHECK_FRAMES = (0, 750, 1499)

spec = importlib.util.spec_from_file_location('cvat_export', ROOT/'04_MaNguon_Code/preprocessing/export_cvat_labels_2026-11-01_002023.py')
cvat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cvat)


def sha(path):
    return cvat.sha(path)


def save(path, value):
    tmp = Path(str(path)+'.partial')
    tmp.write_text(json.dumps(value, indent=1)+'\n')
    tmp.replace(path)


def draw(clips):
    rng = random.Random(42)
    crossing = sorted(c['clip_id'] for c in clips if c['has_crossing'] == 'True')
    return sorted(rng.sample(crossing, 3))


def sources():
    out = {}
    for rec in json.loads(MANIFEST.read_text())['recordings']:
        ready = rec['ready']
        if float(ready.get('source_offset_s', 0)) == 0 and '_after_' not in rec['video'] and '_before_' not in rec['video']:
            out[ready['source']['id']] = dict(video=Path(rec['video']).resolve(strict=True),
                                              database=Path(rec['database']).resolve(strict=True))
    return out


def gray_frames(video, start_s, count):
    """Decode count frames from start_s, downscaled to 480x270 grey, with ffmpeg's accurate seek."""
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-ss', f'{start_s:.3f}', '-i', str(video),
                          '-frames:v', str(count), '-vf', 'scale=480:270', '-pix_fmt', 'gray', '-f', 'rawvideo', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, 270, 480).astype(np.int16)


def cut(clip, video, target):
    if target.exists():
        return
    tmp = target.with_suffix('.partial.mp4')
    tmp.unlink(missing_ok=True)
    subprocess.run(['ffmpeg', '-hide_banner', '-v', 'error', '-nostdin', '-n', '-threads', '2', '-ss', clip['source_start_s'],
                    '-i', str(video), '-map', '0:v:0', '-frames:v', str(FRAMES), '-an', '-vf', 'setpts=N/(10*TB)',
                    '-filter_threads', '1', '-c:v', 'h264_nvenc', '-preset', 'p4', '-rc', 'vbr', '-cq', '18', '-b:v', '0',
                    '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough', '-movflags', '+faststart', str(tmp)], check=True)
    tmp.replace(target)


def check_mapping(clip, video, target):
    """Each checked clip frame must match its source frame better than the source frames one step either side."""
    count = int(subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
                                'stream=nb_read_frames', '-of', 'csv=p=0', str(target)],
                               capture_output=True, check=True, text=True).stdout.strip())
    assert count == FRAMES, (clip['clip_id'], count)
    rows = []
    for f in CHECK_FRAMES:
        mine = gray_frames(target, f/FPS, 1)[0]
        src = gray_frames(video, (int(clip['start_frame'])+f-1)/FPS, 3)
        errors = [float(np.abs(mine-s).mean()) for s in src]
        rows.append(dict(clip_frame=f, source_frame=int(clip['start_frame'])+f,
                         mean_abs_error_prev_exact_next=[round(e, 3) for e in errors]))
        assert errors[1] <= min(errors[0], errors[2]) and errors[1] < 2, (clip['clip_id'], f, errors)
    return rows


def payload(database, start_frame, label):
    spec_id = {a['name']: a['id'] for a in label['attributes']}
    conn = sqlite3.connect(f'file:{database}?mode=ro', uri=True)
    rows = conn.execute('SELECT frame,track_id,x1,y1,x2,y2 FROM tracks WHERE frame>=? AND frame<? ORDER BY track_id,frame',
                        (start_frame, start_frame+FRAMES)).fetchall()
    conn.close()

    def shape(frame, points, outside=False):
        return dict(frame=frame, type='rectangle', points=list(points), outside=outside,
                    occluded=False, rotation=0, z_order=0, attributes=[])
    tracks, current, last = [], None, None
    # Same layout as the Camera 1 loader: a gap or track end is closed with an outside keyframe.
    for frame, tid, *box in rows:
        frame -= start_frame
        if current is None or last[1] != tid:
            if current is not None and last[0]+1 < FRAMES:
                current['shapes'].append(shape(last[0]+1, last[2], True))
            current = dict(frame=frame, label_id=label['id'], group=0, source='auto', shapes=[],
                           attributes=[dict(spec_id=spec_id['proposal_track_id'], value=str(tid))])
            tracks.append(current)
        elif frame > last[0]+1:
            current['shapes'].append(shape(last[0]+1, last[2], True))
        current['shapes'].append(shape(frame, box))
        last = frame, tid, box
    if current is not None and last[0]+1 < FRAMES:
        current['shapes'].append(shape(last[0]+1, last[2], True))
    return dict(version=0, tags=[], shapes=[], tracks=tracks)


def load(s, task, label, folder):
    state_file = folder/'state.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else dict(task=task)
    if state.get('state') == 'complete':
        return state
    if 'task_id' not in state:
        created = cvat.api(s, 'POST', '/tasks', json=dict(project_id=PROJECT_ID, name=task['name'], subset=SUBSET,
                                                          segment_size=FRAMES, overlap=0))
        state['task_id'] = created['id']
        save(state_file, state)
    task_id = state['task_id']
    if cvat.api(s, 'GET', f'/tasks/{task_id}').get('size', 0) == 0:
        if 'rq_id' not in state:
            with open(task['video'], 'rb') as handle:
                created = cvat.api(s, 'POST', f'/tasks/{task_id}/data/',
                                   data=dict(image_quality=95, use_cache='true', chunk_size=36, sorting_method='predefined'),
                                   files={'client_files[0]': (Path(task['video']).name, handle)})
            state['rq_id'] = created['rq_id']
            save(state_file, state)
        for _ in range(900):
            result = cvat.api(s, 'GET', '/requests/'+state['rq_id'])
            if result['status'] == 'finished':
                break
            if result['status'] == 'failed':
                raise RuntimeError(result.get('message'))
            time.sleep(2)
        else:
            raise TimeoutError(f'CVAT media preparation: task {task_id}')
    assert cvat.api(s, 'GET', f'/tasks/{task_id}')['size'] == FRAMES
    current = cvat.api(s, 'GET', f'/tasks/{task_id}/annotations/')
    if current.get('tracks') or current.get('tags') or current.get('shapes'):
        raise RuntimeError(f'Preserving existing annotations on task {task_id}; inspect before resuming')
    body = payload(task['database'], task['start_frame'], label)
    save(folder/'annotations_proposals.json', body)
    body['version'] = current.get('version', 0)
    cvat.api(s, 'PUT', f'/tasks/{task_id}/annotations/', json=body)
    back = cvat.api(s, 'GET', f'/tasks/{task_id}/annotations/')
    assert len(back['tracks']) == len(body['tracks'])
    for a, b in zip(sorted(body['tracks'], key=lambda t: t['frame']), sorted(back['tracks'], key=lambda t: t['frame'])):
        assert a['frame'] == b['frame'] and len(a['shapes']) == len(b['shapes'])
    jobs = cvat.api(s, 'GET', f'/jobs?task_id={task_id}')['results']
    assert len(jobs) == 1
    state.update(state='complete', job_id=jobs[0]['id'], frames=FRAMES,
                 url=f"http://localhost:8080/tasks/{task_id}/jobs/{jobs[0]['id']}", proposal_tracks=len(body['tracks']),
                 proposal_boxes=sum(not x['outside'] for t in body['tracks'] for x in t['shapes']), human_review_pending=True)
    save(state_file, state)
    print('LOADED', task['name'], state['url'], flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='private folder outside the repository')
    parser.add_argument('--load', action='store_true', help='create the CVAT tasks (default: draw, cut and check only)')
    args = parser.parse_args()
    os.umask(0o077)
    clips = list(csv.DictReader(open(LOCK/'CLIPS.csv')))
    by_id = {c['clip_id']: c for c in clips}
    chosen = draw(clips)
    known = sources()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    (args.output/'clips').mkdir(mode=0o700, exist_ok=True)
    tasks = []
    for clip_id in chosen:
        clip = by_id[clip_id]
        src = known[clip['source_id']]
        target = args.output/'clips'/f'{clip_id}.mp4'
        cut(clip, src['video'], target)
        tasks.append(dict(name=f'H6 {clip_id} full (Camera 2 test)', clip_id=clip_id, source_id=clip['source_id'],
                          source_file=clip['source_file'], start_frame=int(clip['start_frame']), frames=FRAMES,
                          IN=int(clip['IN']), OUT=int(clip['OUT']), video=str(target), video_sha256=sha(target),
                          database=str(src['database']), mapping_check=check_mapping(clip, src['video'], target)))
    record = dict(decision='DEC-081', seed=42, rule='random.Random(42).sample(sorted clips with crossings, 3)',
                  candidates=sum(c['has_crossing'] == 'True' for c in clips), drawn=chosen,
                  lock=str(LOCK.relative_to(ROOT)), lock_clips_sha256=sha(LOCK/'CLIPS.csv'),
                  code_sha256=sha(__file__), use='scoring_only_never_training', tasks=tasks)
    save(args.output/'plan.json', record)
    for t in tasks:
        print('PLAN', t['name'], t['source_id'], 'IN', t['IN'], 'OUT', t['OUT'], t['mapping_check'], flush=True)
    if not args.load:
        return
    s = cvat.session()
    labels = {l['name']: l for l in cvat.api(s, 'GET', f'/labels?project_id={PROJECT_ID}&page_size=100')['results']}
    states = []
    for t in tasks:
        folder = args.output/t['clip_id']
        folder.mkdir(mode=0o700, exist_ok=True)
        states.append(load(s, t, labels['person'], folder))
    with (args.output/'TASKS.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['order', 'clip_id', 'frames', 'proposal_tracks', 'proposal_boxes', 'url'])
        writer.writeheader()
        for i, st in enumerate(states, 1):
            writer.writerow(dict(order=i, clip_id=st['task']['clip_id'], frames=st['frames'],
                                 proposal_tracks=st['proposal_tracks'], proposal_boxes=st['proposal_boxes'], url=st['url']))
    save(args.output/'loaded.json', dict(state='complete', project_id=PROJECT_ID, tasks=len(states), ground_truth_accepted=False))
    print('COMPLETE', f'http://localhost:8080/projects/{PROJECT_ID}', flush=True)


if __name__ == '__main__':
    main()
