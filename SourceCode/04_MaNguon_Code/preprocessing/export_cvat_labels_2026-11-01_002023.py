#!/usr/bin/env python3
"""Save the human labels of a CVAT project to one new private dated package. Reads CVAT only.

Each task gets its annotations, task, job and frame records as JSON; the project also gets one
native CVAT backup that can be restored. Each task's JSON is read twice and must match, so a
save happening in the browser cannot slip into a half-read copy. The H6 validation clip is exported
with the rest: use= in INDEX.csv keeps its boxes out of training (DEC-056).
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import requests

SITE = 'http://localhost:8080'
BASE = SITE+'/api'
USE = {'H2': 'training', 'H3': 'training', 'H6': 'scoring_only_never_training'}


def session():
    """CVAT now wants a CSRF cookie before login and a fresh token after it, even with token auth."""
    s = requests.Session()
    s.get(BASE+'/auth/login', timeout=30)
    fields = dict(line.split(':', 1) for line in
                  Path(os.environ['CVAT_CREDENTIALS_FILE']).read_text().splitlines() if ':' in line)
    response = s.post(BASE+'/auth/login', timeout=30, headers={'X-CSRFToken': s.cookies.get('csrftoken', '')},
                      json=dict(username=fields['Username'].strip(), password=fields['Password'].strip()))
    response.raise_for_status()
    s.headers['Authorization'] = 'Token '+response.json()['key']
    s.headers['X-CSRFToken'] = s.cookies.get('csrftoken', '')
    return s


def api(s, method, route, **kwargs):
    response = s.request(method, BASE+route, timeout=180, **kwargs)
    if not response.ok:
        raise RuntimeError(f'CVAT {method} {route}: {response.status_code}: {response.text[:500]}')
    return response.json() if response.content else {}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def backup(s, project_id, target):
    created = api(s, 'POST', f'/projects/{project_id}/backup/export')
    for _ in range(600):
        result = api(s, 'GET', '/requests/'+created['rq_id'])
        if result['status'] == 'finished':
            break
        if result['status'] == 'failed':
            raise RuntimeError(result.get('message'))
        time.sleep(2)
    else:
        raise TimeoutError('CVAT project backup')
    with s.get(result['result_url'], stream=True, timeout=600) as response:
        response.raise_for_status()
        with target.open('xb') as stream:
            for block in response.iter_content(1024*1024):
                stream.write(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    s = session()
    project = api(s, 'GET', f'/projects/{args.project}')
    tasks = sorted(api(s, 'GET', f'/tasks?project_id={args.project}&page_size=100')['results'], key=lambda t: t['id'])
    (args.output/'tasks').mkdir(mode=0o700, parents=True)
    labels = api(s, 'GET', f'/labels?project_id={args.project}&page_size=100')['results']
    (args.output/'project.json').write_text(json.dumps(dict(project=project, labels=labels), indent=2)+'\n')
    index = []
    for task in tasks:
        job = api(s, 'GET', f"/jobs?task_id={task['id']}")['results'][0]
        annotations = api(s, 'GET', f"/jobs/{job['id']}/annotations/")
        record = dict(task=task, job=job, annotations=annotations,
                      data_meta=api(s, 'GET', f"/tasks/{task['id']}/data/meta"))
        if api(s, 'GET', f"/jobs/{job['id']}/annotations/") != annotations:
            raise RuntimeError(f"Task {task['id']} changed while reading; run again")
        name = task['name'].replace(' ', '_').replace('(', '').replace(')', '')
        (args.output/'tasks'/f"{task['id']}_{name}.json").write_text(json.dumps(record, indent=2)+'\n')
        boxes = len(annotations['shapes'])+sum(sum(not x['outside'] for x in t['shapes']) for t in annotations['tracks'])
        kind = task['name'].split()[0]
        index.append(dict(task_id=task['id'], job_id=job['id'], name=task['name'], kind=kind, use=USE[kind],
                          frames=task['size'], job_state=job['state'], saved=job['updated_date'],
                          tracks=len(annotations['tracks']), keyframe_or_shape_boxes=boxes))
    with (args.output/'INDEX.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(index[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(index)
    backup(s, args.project, args.output/f'cvat_project_{args.project}_backup.zip')
    shutil.copy2(__file__, args.output/Path(__file__).name)
    (args.output/'READ_FIRST.txt').write_text(
        'CVAT labels of Camera 1, exported from local CVAT. tasks/ holds one JSON per task; INDEX.csv says which may train.\n'
        'H2 and H3 are training boxes. H6 is validation scoring only and must never enter training (DEC-056).\n'
        'The zip is a native CVAT project backup, with media, that CVAT can restore. It holds private CCTV frames.\n')
    files = sorted(p for p in args.output.rglob('*') if p.is_file())
    (args.output/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(args.output)}\n' for p in files))
    print(f"{len(index)} tasks, {sum(r['keyframe_or_shape_boxes'] for r in index)} boxes, "
          f"backup {(args.output/f'cvat_project_{args.project}_backup.zip').stat().st_size/1e6:.1f} MB")


if __name__ == '__main__':
    main()
