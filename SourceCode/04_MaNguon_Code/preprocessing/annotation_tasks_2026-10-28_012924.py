"""A1 (DEC-081): load the Camera 1 annotation tasks into local CVAT from the existing 17 Oct proposals.

Full-label clips (H2, Camera 1 part of H6) become video tasks with proposal tracks (boxes + IDs).
H3 clips become image tasks: frame 0 and every 30th frame, proposal boxes only, one task per clip,
named by its rank in the DEC-081 order so the owner labels in that order. Nothing is re-detected:
boxes are RT-DETR-L/BoT-SORT proposals cut from each recording's sqlite (clip frame f = recording
frame start_frame + f on the shared 10 FPS grid). Outputs stay private, outside the repository.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import time

import cv2

ROOT = Path(__file__).resolve().parents[2]
D01 = ROOT/'03_DuLieu/private/d01'
CLOUD = Path(os.environ.get('PEOPLECOUNT_PROPOSALS_ROOT', ROOT/'.private_data/annotation_proposals'))
STEP = 30  # DEC-081: one frame per 3 s at 10 FPS
PROJECT = 'PeopleCount annotation 2026-10-28 (DEC-081)'

spec = importlib.util.spec_from_file_location(
    'cvat_helper', ROOT/'04_MaNguon_Code/preprocessing/import_cctv_review_2026-10-18_015000.py')
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
save = helper.save


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def proposals(source_id, source_file):
    """Locate the recording's proposal sqlite and check it belongs to that recording."""
    found = list(CLOUD.glob(f'worker_*/proposals/{source_id}.sqlite'))
    found.extend(CLOUD.glob(f'proposals/{source_id}.sqlite'))
    assert len(found) == 1, (source_id, found)
    conn = sqlite3.connect(f'file:{found[0]}?mode=ro', uri=True)
    meta = dict(conn.execute('SELECT key, value FROM metadata'))
    assert json.loads(meta['source'])['filename'] == source_file and json.loads(meta['fps']) == 10
    return conn, found[0]


def plan(draw_path):
    draw = json.loads(Path(draw_path).read_text())
    clips = {c['clip_id']: c for c in csv.DictReader(open(D01/'CLIPS.csv'))}
    # Training blockers first (H2, H3 in DEC-081 order), then the validation clip (H6).
    tasks = [dict(kind='H2', rank=0, clip_id=c, subset='H2_train_full', name=f'H2 {c} full')
             for c in draw['full_label_camera1_development']]
    for row in draw['h3_order']:
        tasks.append(dict(kind='H3', rank=row['rank'], clip_id=row['clip_id'], subset='H3_train_boxes',
                          name=f'H3 {row["rank"]:02d} {row["clip_id"]} ({row["sampled_frames"]} frames)'))
    tasks += [dict(kind='H6', rank=0, clip_id=c, subset='H6_validation_full', name=f'H6 {c} full')
              for c in draw['full_label_camera1_validation']]
    for task in tasks:
        clip = clips[task['clip_id']]
        mapping = json.loads((D01/'mapping'/f'{task["clip_id"]}.json').read_text())
        assert int(clip['frames']) == mapping['frames'] and clip['source_id'] == mapping['source_id']
        assert (clip['split'] == 'validation') == (task['kind'] == 'H6')
        task.update(source_id=clip['source_id'], source_file=clip['source_file'], frames=mapping['frames'],
                    start_frame=mapping['start_frame'], video=str(D01/'clips'/f'{task["clip_id"]}.mp4'))
        task['task_frames'] = (list(range(0, task['frames'], STEP)) if task['kind'] == 'H3'
                               else list(range(task['frames'])))
    return draw, tasks


def payload(task, labels):
    """Proposal annotations in task frame numbers: tracks for full-label clips, shapes for H3 images."""
    person = labels['person']
    spec_id = {a['name']: a['id'] for a in person['attributes']}
    conn, _ = proposals(task['source_id'], task['source_file'])
    first = task['start_frame']
    if task['kind'] == 'H3':
        shapes = []
        for index, frame in enumerate(task['task_frames']):
            for tid, *box in conn.execute('SELECT track_id,x1,y1,x2,y2 FROM tracks WHERE frame=? ORDER BY track_id',
                                          (first+frame,)):
                shapes.append(dict(frame=index, label_id=person['id'], type='rectangle', points=box, occluded=False,
                                   outside=False, rotation=0, z_order=0, group=0, source='auto',
                                   attributes=[dict(spec_id=spec_id['proposal_track_id'], value=str(tid))]))
        conn.close()
        return dict(version=0, tags=[], shapes=shapes, tracks=[])
    length = task['frames']
    rows = conn.execute('SELECT frame,track_id,x1,y1,x2,y2 FROM tracks WHERE frame>=? AND frame<? ORDER BY track_id,frame',
                        (first, first+length))

    def shape(frame, points, outside=False):
        return dict(frame=frame, type='rectangle', points=list(points), outside=outside,
                    occluded=False, rotation=0, z_order=0, attributes=[])
    tracks, current, last = [], None, None
    # Same track layout as the 18 Oct import: a gap or track end is closed with an outside keyframe.
    for frame, tid, *box in rows:
        frame -= first
        if current is None or last[1] != tid:
            if current is not None and last[0]+1 < length:
                current['shapes'].append(shape(last[0]+1, last[2], True))
            current = dict(frame=frame, label_id=person['id'], group=0, source='auto', shapes=[],
                           attributes=[dict(spec_id=spec_id['proposal_track_id'], value=str(tid))])
            tracks.append(current)
        elif frame > last[0]+1:
            current['shapes'].append(shape(last[0]+1, last[2], True))
        current['shapes'].append(shape(frame, box))
        last = frame, tid, box
    if current is not None and last[0]+1 < length:
        current['shapes'].append(shape(last[0]+1, last[2], True))
    conn.close()
    return dict(version=0, tags=[], shapes=[], tracks=tracks)


def h3_images(task, folder):
    """Decode the clip once and keep every 30th frame as a lossless PNG."""
    folder.mkdir(mode=0o700, exist_ok=True)
    paths = [folder/f'{task["clip_id"]}_f{frame:04d}.png' for frame in task['task_frames']]
    if all(p.exists() for p in paths):
        return paths
    wanted = dict(zip(task['task_frames'], paths))
    capture = cv2.VideoCapture(task['video'])
    index = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if index in wanted:
            assert cv2.imwrite(str(wanted[index]), image)
        index += 1
    capture.release()
    assert index == task['frames'], (task['clip_id'], index)
    return paths


def project(s, output):
    state_file = output/'project.json'
    if state_file.exists():
        return json.loads(state_file.read_text())

    def attr(name, default='', kind='text', values=None, mutable=False):
        return dict(name=name, mutable=mutable, input_type=kind, default_value=default, values=values or [])
    # Same person label as the 18 Oct project: visibility and ignored stay separate (DEC-022).
    labels = [dict(name='person', type='rectangle', attributes=[
        attr('proposal_track_id'), attr('visibility', '1.0', 'number', ['0.0', '1.0', '0.01'], True),
        attr('ignored', 'false', 'checkbox', ['false'], True),
        attr('needs_visibility_review', 'true', 'checkbox', ['true'], True)])]
    created = helper.api(s, 'POST', '/projects', json=dict(name=PROJECT, labels=labels))
    save(state_file, created)
    return created


def load(s, task, project_id, labels, output):
    folder = output/task['name'].replace(' ', '_').replace('(', '').replace(')', '')
    folder.mkdir(mode=0o700, exist_ok=True)
    state_file = folder/'state.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else dict(task=task)
    if state.get('state') == 'complete':
        return state
    size = len(task['task_frames'])
    if task['kind'] == 'H3':
        files = h3_images(task, folder/'images')
    else:
        files = [Path(task['video'])]
    if 'task_id' not in state:
        created = helper.api(s, 'POST', '/tasks', json=dict(project_id=project_id, name=task['name'],
                             subset=task['subset'], segment_size=size, overlap=0))
        state['task_id'] = created['id']
        save(state_file, state)
    task_id = state['task_id']
    if helper.api(s, 'GET', f'/tasks/{task_id}').get('size', 0) == 0:
        if 'rq_id' not in state:
            handles = [p.open('rb') for p in files]
            try:
                created = helper.api(s, 'POST', f'/tasks/{task_id}/data/',
                                     data=dict(image_quality=95, use_cache='true', chunk_size=36, sorting_method='predefined'),
                                     files={f'client_files[{i}]': (p.name, h) for i, (p, h) in enumerate(zip(files, handles))})
            finally:
                for h in handles:
                    h.close()
            state['rq_id'] = created['rq_id']
            save(state_file, state)
        for _ in range(900):
            result = helper.api(s, 'GET', '/requests/'+state['rq_id'])
            if result['status'] == 'finished':
                break
            if result['status'] == 'failed':
                raise RuntimeError(result.get('message'))
            time.sleep(2)
        else:
            raise TimeoutError(f'CVAT media preparation: task {task_id}')
    assert helper.api(s, 'GET', f'/tasks/{task_id}')['size'] == size
    if task['kind'] == 'H3':
        names = [f['name'] for f in helper.api(s, 'GET', f'/tasks/{task_id}/data/meta')['frames']]
        assert [Path(n).name for n in names] == [p.name for p in files], 'CVAT changed the image order'
    current = helper.api(s, 'GET', f'/tasks/{task_id}/annotations/')
    if current.get('tracks') or current.get('tags') or current.get('shapes'):
        raise RuntimeError(f'Preserving existing annotations on task {task_id}; inspect before resuming')
    body = payload(task, labels)
    save(folder/'annotations_proposals.json', body)
    body['version'] = current.get('version', 0)
    helper.api(s, 'PUT', f'/tasks/{task_id}/annotations/', json=body)
    back = helper.api(s, 'GET', f'/tasks/{task_id}/annotations/')
    assert len(back['tracks']) == len(body['tracks']) and len(back['shapes']) == len(body['shapes'])
    key = lambda x: (x['frame'], x['points'])
    for a, b in zip(sorted(body['shapes'], key=key), sorted(back['shapes'], key=key)):
        assert a['frame'] == b['frame'] and max(abs(x-y) for x, y in zip(a['points'], b['points'])) < .011
    for a, b in zip(body['tracks'], back['tracks']):
        assert a['frame'] == b['frame'] and len(a['shapes']) == len(b['shapes'])
    jobs = helper.api(s, 'GET', f'/jobs?task_id={task_id}')['results']
    assert len(jobs) == 1
    state.update(state='complete', job_id=jobs[0]['id'], frames=size,
                 url=f'http://localhost:8080/tasks/{task_id}/jobs/{jobs[0]["id"]}',
                 proposal_tracks=len(body['tracks']),
                 proposal_boxes=len(body['shapes']) or sum(not x['outside'] for t in body['tracks'] for x in t['shapes']),
                 human_review_pending=True)
    save(state_file, state)
    print('LOADED', task['name'], state['url'], flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draw', type=Path, required=True, help='DEC-081 draw.json')
    parser.add_argument('--output', type=Path, required=True, help='private folder outside the repository')
    parser.add_argument('--load', action='store_true', help='create the CVAT project and tasks (default: plan only)')
    args = parser.parse_args()
    os.umask(0o077)
    draw, tasks = plan(args.draw)
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    record = dict(decision='DEC-081', draw=str(args.draw), draw_sha256=sha256(args.draw),
                  clips_sha256=sha256(D01/'CLIPS.csv'), code_sha256=sha256(__file__), step=STEP,
                  tasks=[{k: v for k, v in t.items() if k != 'task_frames'} | dict(task_frame_count=len(t['task_frames']))
                         for t in tasks])
    save(args.output/'plan.json', record)
    for t in tasks:
        print('PLAN', t['name'], t['source_id'], len(t['task_frames']), 'frames', flush=True)
    if not args.load:
        return
    s, _ = helper.session()
    proj = project(s, args.output)
    labels = {l['name']: l for l in helper.api(s, 'GET', f'/labels?project_id={proj["id"]}&page_size=100')['results']}
    states = [load(s, t, proj['id'], labels, args.output) for t in tasks]
    with (args.output/'TASKS.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['order', 'kind', 'clip_id', 'frames', 'proposal_boxes', 'url'])
        writer.writeheader()
        for i, st in enumerate(states, 1):
            writer.writerow(dict(order=i, kind=st['task']['kind'], clip_id=st['task']['clip_id'],
                                 frames=st['frames'], proposal_boxes=st['proposal_boxes'], url=st['url']))
    save(args.output/'loaded.json', dict(state='complete', project_id=proj['id'], tasks=len(states),
                                         ground_truth_accepted=False))
    print('COMPLETE', f'http://localhost:8080/projects/{proj["id"]}', flush=True)


if __name__ == '__main__':
    main()
