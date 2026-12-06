"""Cut 60-120 second review windows and import editable proposals into local CVAT."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import time

import requests

ROOT = Path(__file__).resolve().parents[2]
BASE = 'http://localhost:8080/api'


def save(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def session(token=None):
    s = requests.Session()
    if token is None:
        fields = dict(line.split(':', 1) for line in
                      Path(os.environ['CVAT_CREDENTIALS_FILE']).read_text().splitlines() if ':' in line)
        response = s.post(BASE+'/auth/login', json=dict(username=fields['Username'].strip(),
                          password=fields['Password'].strip()), timeout=30)
        response.raise_for_status()
        token = response.json()['key']
    s.headers['Authorization'] = 'Token '+token
    return s, token


def api(s, method, route, **kwargs):
    response = s.request(method, BASE+route, timeout=180, **kwargs)
    if not response.ok:
        raise RuntimeError(f'CVAT {method} {route}: {response.status_code}: {response.text[:1000]}')
    return response.json() if response.content else {}


def select(manifest, per_camera):
    recordings = {r['ready']['source']['id']: r for r in manifest['recordings']}
    selections = []
    kinds = ['crossing_in', 'crossing_out', 'count_drop_without_crossing',
             'prolonged_box_overlap', 'disappear_return_same_spot',
             'little_movement', 'empty_quiet', 'crossing_in', 'crossing_out']
    for camera in ['C01', 'C02']:
        chosen, used = [], set()
        for slot in range(per_camera):
            kind = kinds[slot % len(kinds)]
            candidates = [c for c in manifest['candidates'] if c['camera'] == camera and c['kind'] == kind]
            if kind == 'disappear_return_same_spot':
                candidates = [c for c in candidates if c['end_frame']-c['start_frame'] <= 800]
            def rank(case):
                prefer_same = case['details'].get('same_proposed_track', False)
                return (prefer_same, case['score'])
            candidates.sort(key=rank, reverse=True)
            def choose(pool):
                for case in pool:
                    if case['case_id'] in used:
                        continue
                    record = recordings[case['source_id']]
                    start, end = case['start_frame'], case['end_frame']
                    if case['kind'] in ['empty_quiet', 'little_movement']:
                        end = min(end, start+800)
                    length = min(1200, max(600, end-start+400))
                    frames = record['ready']['sampled_frames']
                    first = int(max(0, min((start+end-length)//2, frames-length)))
                    last = int(min(frames, first+length))
                    if any(w['source_id'] == case['source_id'] and
                           min(last, w['end_frame'])-max(first, w['start_frame']) > 100 for w in chosen):
                        continue
                    if sum(w['source_id'] == case['source_id'] for w in chosen) >= 2:
                        continue
                    return dict(window_id=f'{camera}_REVIEW_{slot+1:02d}', source_id=case['source_id'],
                        camera=camera, start_frame=first, end_frame=last, primary_case=case['case_id'],
                        primary_kind=case['kind'], duration_s=(last-first)/10,
                        source_offset_s=record['ready']['source_offset_s'],
                        original_start_s=first/10+record['ready']['source_offset_s'])
            picked = choose(candidates)
            if picked is None:
                pool = sorted((c for c in manifest['candidates'] if c['camera'] == camera and
                               c['end_frame']-c['start_frame'] <= 800), key=lambda c: c['score'], reverse=True)
                picked = choose(pool)
            if picked:
                chosen.append(picked); used.add(picked['primary_case'])
        selections.extend(chosen)
    assert len(selections) == per_camera*2
    assert all(60 <= w['duration_s'] <= 120 for w in selections)
    return selections


def annotation_payload(record, window, labels, cases):
    first, end = window['start_frame'], window['end_frame']
    length = end-first
    conn = sqlite3.connect(f"file:{record['database']}?mode=ro", uri=True)
    rows = conn.execute('SELECT frame,track_id,x1,y1,x2,y2 FROM tracks WHERE frame>=? AND frame<? ORDER BY track_id,frame', (first, end))
    tracks, current, last = [], None, None
    mapping = []
    person = labels['person']
    proposal_id = next(a['id'] for a in person['attributes'] if a['name'] == 'proposal_track_id')
    def shape(frame, points, outside=False):
        return dict(frame=frame, type='rectangle', points=list(points), outside=outside,
                    occluded=False, rotation=0, z_order=0, attributes=[])
    for frame, tid, *box in rows:
        frame -= first
        if current is None or last[1] != tid:
            if current is not None and last[0]+1 < length:
                current['shapes'].append(shape(last[0]+1, last[2], True))
            current = dict(frame=frame, label_id=person['id'], group=0, source='auto',
                attributes=[dict(spec_id=proposal_id, value=str(tid))], shapes=[])
            tracks.append(current)
            mapping.append(dict(local_track_index=len(tracks)-1, proposal_track_id=tid))
        elif frame > last[0]+1:
            current['shapes'].append(shape(last[0]+1, last[2], True))
        current['shapes'].append(shape(frame, box))
        last = frame, tid, box
    if current is not None and last[0]+1 < length:
        current['shapes'].append(shape(last[0]+1, last[2], True))
    conn.close()
    tags = []
    relevant = [c for c in cases if c['source_id'] == window['source_id'] and
                c['start_frame'] < end and c['end_frame'] > first and
                (c['kind'].startswith('crossing_') or c['case_id'] == window['primary_case'])]
    for case in relevant:
        crossing = case['kind'].startswith('crossing_')
        name = case['kind'].split('_')[1].upper() if crossing else 'Review'
        label = labels[name]
        specs = {a['name']: a['id'] for a in label['attributes']}
        exact = case['details'].get('exact_timestamp_s', case['start_frame']/10)
        tag_frame = max(0, min(length-1, int(math.floor(exact*10+.5))-first))
        values = dict(case_id=case['case_id'], case_type=case['kind'],
            source_timestamp_s=str(exact+window['source_offset_s']), review_status='unverified')
        tags.append(dict(label_id=label['id'], frame=tag_frame, source='auto', group=0,
                         attributes=[dict(spec_id=specs[k], value=v) for k, v in values.items()]))
    return dict(version=0, tags=tags, shapes=[], tracks=tracks), mapping


def import_one(window, record, manifest, output, project, labels, token):
    folder = output/window['window_id']; folder.mkdir(mode=0o700, exist_ok=True)
    state_file = folder/'state.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else dict(window=window)
    if state.get('state') == 'complete':
        return state
    video = folder/(window['window_id']+'.mp4')
    frames = window['end_frame']-window['start_frame']
    if not video.exists():
        temporary = video.with_suffix('.partial.mp4')
        command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-hwaccel', 'cuda', '-threads', '2',
            '-ss', str(window['start_frame']/10), '-i', record['video'], '-frames:v', str(frames),
            '-an', '-vf', 'setpts=N/(10*TB)', '-c:v', 'h264_nvenc', '-preset', 'p4', '-rc', 'vbr',
            '-cq', '20', '-b:v', '0', '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough',
            '-movflags', '+faststart', str(temporary)]
        with (folder/'encode.log').open('ab') as log:
            subprocess.run(command, check=True, stderr=log, stdout=subprocess.DEVNULL, timeout=300)
        temporary.rename(video)
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_frames,r_frame_rate,width,height', '-of', 'json', str(video)],
        capture_output=True, text=True, check=True, timeout=30)
    info = json.loads(result.stdout)['streams'][0]
    assert int(info['nb_frames']) == frames and info['r_frame_rate'] == '10/1', info
    payload, mapping = annotation_payload(record, window, labels, manifest['candidates'])
    save(folder/'annotations_proposals.json', payload)
    save(folder/'source_mapping.json', dict(window=window, original_source=record['ready'].get('parent_source', record['ready']['source']),
        parent_sampled_video=record['video'], proposal_tracks=mapping, visibility_unknown=True,
        ignored_unknown=True, occlusion_unknown=True, annotation_state='unverified_proposals'))
    s, _ = session(token)
    if 'task_id' not in state:
        task = api(s, 'POST', '/tasks', json=dict(project_id=project,
            name=window['window_id']+' '+window['primary_kind']+' '+window['source_id'],
            subset='C02_test_annotation_only' if window['camera'] == 'C02' else 'C01_annotation_pool',
            segment_size=frames, overlap=0))
        state['task_id'] = task['id']; save(state_file, state)
    task_id = state['task_id']
    task = api(s, 'GET', f'/tasks/{task_id}')
    if task.get('size', 0) == 0:
        if 'rq_id' not in state:
            with video.open('rb') as handle:
                created = api(s, 'POST', f'/tasks/{task_id}/data/',
                    data=dict(image_quality=90, use_cache='true', chunk_size=100),
                    files={'client_files[0]': (video.name, handle, 'video/mp4')})
            state['rq_id'] = created['rq_id']; save(state_file, state)
        for attempt in range(600):
            result = api(s, 'GET', '/requests/'+state['rq_id'])
            if result['status'] == 'finished': break
            if result['status'] == 'failed': raise RuntimeError(result.get('message'))
            time.sleep(2)
        else: raise TimeoutError(f'CVAT media preparation: task {task_id}')
    task = api(s, 'GET', f'/tasks/{task_id}')
    assert task['size'] == frames, task
    current = api(s, 'GET', f'/tasks/{task_id}/annotations/')
    if current.get('tracks') or current.get('tags') or current.get('shapes'):
        raise RuntimeError(f'Preserving existing annotations on task {task_id}; inspect before resuming')
    payload['version'] = current.get('version', 0)
    api(s, 'PUT', f'/tasks/{task_id}/annotations/', json=payload)
    downloaded = api(s, 'GET', f'/tasks/{task_id}/annotations/')
    assert len(downloaded['tracks']) == len(payload['tracks'])
    assert len(downloaded['tags']) == len(payload['tags'])
    for original, returned in zip(payload['tracks'], downloaded['tracks']):
        assert original['frame'] == returned['frame'] and len(original['shapes']) == len(returned['shapes'])
        for a, b in zip(original['shapes'], returned['shapes']):
            assert a['frame'] == b['frame'] and a['outside'] == b['outside']
            assert max(abs(x-y) for x, y in zip(a['points'], b['points'])) < .011
    jobs = api(s, 'GET', f'/jobs?task_id={task_id}')['results']
    assert len(jobs) == 1
    for frame in [0, frames-1]:
        response = s.get(BASE+f'/tasks/{task_id}/data/', params=dict(type='frame', number=frame, quality='compressed'), timeout=90)
        response.raise_for_status(); assert len(response.content) > 1000
        (folder/f'cvat_frame_{frame}.jpg').write_bytes(response.content)
    state.update(state='complete', task_id=task_id, job_id=jobs[0]['id'],
        url=f'http://localhost:8080/tasks/{task_id}/jobs/{jobs[0]["id"]}',
        tracks=len(payload['tracks']), boxes=sum(not shape['outside'] for track in payload['tracks'] for shape in track['shapes']),
        tags=len(payload['tags']), frames=frames, api_verified=True, human_review_pending=True)
    save(state_file, state)
    print('IMPORTED', window['window_id'], state['url'], state['tracks'], 'tracks', flush=True)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--per-camera', type=int, default=9)
    parser.add_argument('--import-cvat', action='store_true')
    args = parser.parse_args(); os.umask(0o077)
    manifest = json.loads(args.manifest.read_text())
    output = args.manifest.parent/'cvat_review'; output.mkdir(mode=0o700, exist_ok=True)
    plan_path = output/'selection.json'
    windows = json.loads(plan_path.read_text()) if plan_path.exists() else select(manifest, args.per_camera)
    if not plan_path.exists(): save(plan_path, windows)
    print('PLAN', len(windows), 'clips;', sum(w['duration_s'] for w in windows)/60, 'video minutes', flush=True)
    if not args.import_cvat: return
    s, token = session()
    state_file = output/'project.json'
    if state_file.exists():
        project = json.loads(state_file.read_text())
    else:
        def attr(name, default='', kind='text', values=None, mutable=False):
            return dict(name=name, mutable=mutable, input_type=kind, default_value=default, values=values or [])
        common = [attr('case_id'), attr('case_type'), attr('source_timestamp_s'),
                  attr('review_status', 'unverified', 'select', ['unverified', 'confirmed', 'rejected'])]
        definitions = [dict(name='person', type='rectangle', attributes=[attr('proposal_track_id'),
            attr('visibility', '1.0', 'number', ['0.0', '1.0', '0.01'], True),
            attr('ignored', 'false', 'checkbox', ['false'], True),
            attr('needs_visibility_review', 'true', 'checkbox', ['true'], True)])]
        definitions += [dict(name=name, type='tag', attributes=common) for name in ['IN', 'OUT', 'Review']]
        project = api(s, 'POST', '/projects', json=dict(name='PeopleCount proposal review 2026-10-18', labels=definitions))
        save(state_file, project)
    labels = {label['name']: label for label in api(s, 'GET', f'/labels?project_id={project["id"]}')['results']}
    records = {r['ready']['source']['id']: r for r in manifest['recordings']}
    def run(window):
        return import_one(window, records[window['source_id']], manifest, output, project['id'], labels, token)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, windows))
    for state in results:
        folder = output/state['window']['window_id']
        proposal = json.loads((folder/'annotations_proposals.json').read_text())
        state['in_candidates'] = sum(t['label_id'] == labels['IN']['id'] for t in proposal['tags'])
        state['out_candidates'] = sum(t['label_id'] == labels['OUT']['id'] for t in proposal['tags'])
        state['crossing_candidates'] = state['in_candidates']+state['out_candidates']
    results.sort(key=lambda state: (-state['crossing_candidates'], state['window']['window_id']))
    for rank, state in enumerate(results, 1):
        state['priority'] = rank
        window = state['window']
        expected_name = window['window_id']+' '+window['primary_kind']+' '+window['source_id']
        task = api(s, 'GET', f'/tasks/{state["task_id"]}')
        if task['name'] == expected_name:
            category = 'INOUT' if state['crossing_candidates'] else 'SUPPORT'
            api(s, 'PATCH', f'/tasks/{state["task_id"]}', json=dict(
                name=f'{rank:02d} {category} '+expected_name))
        save(output/window['window_id']/'state.json', state)
    save(output/'import_verified.json', dict(state='complete', project_id=project['id'], tasks=results,
        ground_truth_accepted=False, browser_visual_check_pending=True))
    with (output/'CVAT_REVIEW_LIST.csv').open('w', newline='') as handle:
        fields = ['priority','window_id','camera','primary_kind','source_id','original_start_s',
                  'duration_s','in_candidates','out_candidates','url']
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for state in results:
            writer.writerow({k: state.get(k, state['window'].get(k)) for k in fields})
    # Existing event catalogs may contain human corrections; imports must preserve them.
    if not (output.parent/'IN_OUT_EVENTS.csv').exists():
        with (output.parent/'IN_OUT_EVENTS.csv').open('w', newline='') as handle:
            fields = ['case_id','camera','source_file','direction','original_timestamp','original_elapsed_s',
                      'proposed_track_id','review_jobs','status']
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
            for case in manifest['candidates']:
                if not case['kind'].startswith('crossing_'): continue
                record = records[case['source_id']]['ready']
                local_time = case['details']['exact_timestamp_s']
                original_time = local_time+record['source_offset_s']
                stamp = f'{int(original_time)//3600:02d}:{int(original_time)//60%60:02d}:{original_time%60:06.3f}'
                jobs = [state['url'] for state in results if state['window']['source_id'] == case['source_id']
                        and state['window']['start_frame'] <= local_time*10 < state['window']['end_frame']]
                writer.writerow(dict(case_id=case['case_id'], camera=case['camera'],
                    source_file=record.get('parent_source', record['source'])['filename'],
                    direction=case['kind'].split('_')[1].upper(), original_timestamp=stamp,
                    original_elapsed_s=original_time, proposed_track_id=case['details']['track_ids'][0],
                    review_jobs=' | '.join(jobs), status='unverified_candidate'))
    (output/'START_HERE.txt').write_text(
        f'Open http://localhost:8080/projects/{project["id"]}\n'
        'All boxes, track identities and IN/OUT tags are automatic proposals.\n'
        'IN and OUT are editable frame tags. Review tags point to coordinate-based candidates.\n'
        'Person visibility/occluded/ignored defaults are not measurements; correct them and clear needs_visibility_review.\n'
        'Source timestamps and original proposed track IDs are saved beside each clip.\n'
        'The complete case and window lists remain in the parent folder. Camera 2 is annotation-only.\n')
    dataset = args.manifest.parent.parent
    aliases = {'review_cases.csv': args.manifest.parent/'cases.csv',
               'IN_OUT_EVENTS.csv': args.manifest.parent/'IN_OUT_EVENTS.csv',
               'review_cases_by_type': args.manifest.parent/'case_lists',
               'CVAT_REVIEW_LIST.csv': output/'CVAT_REVIEW_LIST.csv'}
    for name, target in aliases.items():
        link = dataset/name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(os.path.relpath(target, dataset), target_is_directory=target.is_dir())
    videos = dataset/'sampled_videos'; videos.mkdir(exist_ok=True)
    for record in manifest['recordings']:
        target = Path(record['video']).resolve()
        link = videos/target.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(os.path.relpath(target, videos))
    (dataset/'START_HERE.txt').write_text(
        f'CVAT: http://localhost:8080/projects/{project["id"]}\n'
        f'First batch: {len(results)} review clips, 60-120 seconds each, with editable proposals.\n'
        'IN/OUT comes first. CVAT_REVIEW_LIST.csv is sorted by proposed crossings; INOUT tasks precede SUPPORT tasks.\n'
        'IN_OUT_EVENTS.csv: all proposed crossing timestamps, original filenames and links to imported review jobs where available.\n'
        'CVAT_REVIEW_LIST.csv: direct job links, review reasons and original elapsed start times.\n'
        'review_cases.csv and review_cases_by_type/: complete timestamp lists for every scanned recording.\n'
        'sampled_videos/: complete 10 FPS recordings for further manual selection.\n'
        'The damaged Camera 2 recording is represented here by its before-07:22 and after-07:24 parts.\n'
        'Cloud-return originals and all caches are preserved in their dated folders.\n'
        'IN/OUT and Review are frame tags; boxes are person tracks. Correct the proposals and save in CVAT.\n'
        'Visibility, occlusion and ignored state require human correction. No labels have been frozen.\n')
    print('COMPLETE', output, flush=True)


if __name__ == '__main__':
    main()
