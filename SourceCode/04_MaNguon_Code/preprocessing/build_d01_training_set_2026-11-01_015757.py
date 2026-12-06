#!/usr/bin/env python3
"""Build the Camera 1 training set for D2/D3 from the CVAT export of 1 Nov (specs/006, DEC-086).

Writes one new dated package and changes nothing else. Only H2 and H3 tasks are read: task 68 (H6)
is validation scoring only and must never enter training (DEC-056). The script stops unless every
count matches the spec, so a silent change in the labels cannot reach training.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import zipfile

import cv2
import numpy as np

W, H = 1920, 1080
SEED = 42
STEP = 30
ALL_FRAMES = {'C01_EVENT_004'}  # owner: eventful, every frame (DEC-086)
HELD_OUT = {'source_001': 1, 'source_002': 1, 'source_003': 3}
EXPECTED = {'images': 1328, 'boxes': 6231, 'H3_images': 578, 'H3_boxes': 2540,
            'C01_EVENT_004_images': 716, 'C01_EVENT_004_boxes': 3606,
            'C01_EVENT_021_images': 34, 'C01_EVENT_021_boxes': 85}
LABEL_POLICY = ('DEC-056/081/086: full-person boxes, corrected by the owner in CVAT. H3 frames as in CVAT; '
                'H2 boxes interpolated between keyframes, honouring outside. One class, person. '
                'Visibility is not used (DEC-085). No ignored boxes exist, so no grey-fill is applied.')
SPLIT_NOTE = ('False on purpose: the held-out clips share recordings with training (DEC-086). They pick '
              'checkpoints only, and scoring uses the separate-session validation clips.')
READY_NOTE = 'False until the owner accepts the spot-check images (spec 006, SC-002).'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def is_ignored(shape):
    return any(a['spec_id'] == 40 and a['value'] == 'true' for a in shape['attributes'])


def track_boxes(track, frames):
    """Boxes per frame as CVAT shows them: linear between keyframes, the last box held to the clip end."""
    shapes = sorted(track['shapes'], key=lambda s: s['frame'])
    boxes = {}
    for index, shape in enumerate(shapes):
        if shape['outside']:
            continue
        after = shapes[index + 1] if index + 1 < len(shapes) else None
        end = after['frame'] if after else frames
        start_points = np.array(shape['points'], float)
        for frame in range(shape['frame'], min(end, frames)):
            if after is None or after['outside']:
                boxes[frame] = start_points
            else:
                share = (frame - shape['frame']) / (after['frame'] - shape['frame'])
                boxes[frame] = start_points + (np.array(after['points'], float) - start_points) * share
    return boxes


def yolo_line(points):
    x1, y1, x2, y2 = points
    x1, x2 = sorted((max(0.0, min(W, x1)), max(0.0, min(W, x2))))
    y1, y2 = sorted((max(0.0, min(H, y1)), max(0.0, min(H, y2))))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f'Empty box after clipping: {points}')
    return f'0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}'


def load_tasks(export, annotation):
    tasks = []
    for row in read_csv(export / 'INDEX.csv'):
        if row['kind'] not in ('H2', 'H3'):
            if row['use'] == 'training':
                raise ValueError(f'Unexpected training task: {row}')
            continue
        if row['use'] != 'training':
            raise ValueError(f'Training task not marked training: {row}')
        task_id = int(row['task_id'])
        files = list((export / 'tasks').glob(f'{task_id}_*.json'))
        if len(files) != 1:
            raise ValueError(f'Task {task_id}: expected one export file')
        data = json.loads(files[0].read_text(encoding='utf-8'))
        state = json.loads((annotation / files[0].stem.split('_', 1)[1] / 'state.json').read_text())['task']
        tasks.append({'id': task_id, 'kind': row['kind'], 'data': data, 'clip': state['clip_id'],
                      'source': state['source_id'], 'video': state['video'], 'rank': state.get('rank'),
                      'task_frames': state.get('task_frames'), 'folder': annotation / files[0].stem.split('_', 1)[1]})
    if sorted(t['id'] for t in tasks) != list(range(39, 68)):
        raise ValueError('Expected tasks 39-67 exactly')
    return tasks


def collect(task):
    """Return {task frame: list of box points} and the clip frame of each task frame."""
    data = task['data']
    annotations = data['annotations']
    count = data['job']['frame_count']
    per_frame = collections.defaultdict(list)
    if task['kind'] == 'H2':
        if annotations['shapes'] or len(data['data_meta']['frames']) != 1:
            raise ValueError(f"Task {task['id']}: H2 must hold tracks on one video")
        for track in annotations['tracks']:
            if any(is_ignored(s) for s in track['shapes']):
                raise ValueError(f"Task {task['id']}: ignored box found; Camera 1 has no grey-fill rule")
            boxes = track_boxes(track, count)
            for shape in track['shapes']:  # interpolation must return every stored keyframe unchanged
                if not shape['outside'] and not np.allclose(boxes[shape['frame']], shape['points']):
                    raise ValueError(f"Task {task['id']}: keyframe {shape['frame']} not reproduced")
            for frame, points in boxes.items():
                per_frame[frame].append(points)
        chosen = range(count) if task['clip'] in ALL_FRAMES else range(0, count, STEP)
        return {frame: per_frame[frame] for frame in chosen}, {frame: frame for frame in chosen}
    if annotations['tracks']:
        raise ValueError(f"Task {task['id']}: H3 must hold single boxes")
    for shape in annotations['shapes']:
        if is_ignored(shape):
            raise ValueError(f"Task {task['id']}: ignored box found; Camera 1 has no grey-fill rule")
        per_frame[shape['frame']].append(np.array(shape['points'], float))
    if len(task['task_frames']) != count:
        raise ValueError(f"Task {task['id']}: frame list does not match CVAT")
    return {frame: per_frame[frame] for frame in range(count)}, dict(enumerate(task['task_frames']))


def draw_held_out(tasks, boxes):
    drawn = {}
    rng = random.Random(SEED)
    for source, count in HELD_OUT.items():  # dict order is the draw order; do not sort differently
        pool = sorted(t['clip'] for t in tasks if t['kind'] == 'H3' and t['source'] == source
                      and sum(len(v) for v in boxes[t['clip']].values()) > 0)
        drawn[source] = sorted(rng.sample(pool, count))
    return drawn


def check_backup(export, tasks):
    """Prove the frames used are the ones CVAT shows: compare them with the native backup."""
    with zipfile.ZipFile(export / 'cvat_project_4_backup.zip') as backup:
        names = set(backup.namelist())
        for order, task in enumerate(tasks):
            prefix = f'task_{order}/data/'
            title = json.loads(backup.read(f'task_{order}/task.json'))['name']
            if title != task['data']['task']['name']:
                raise ValueError(f'Backup order mismatch at {prefix}: {title}')
            if task['kind'] == 'H2':
                pairs = [(prefix + Path(task['video']).name, Path(task['video']))]
            else:
                pairs = [(prefix + f['name'], task['folder'] / 'images' / f['name'])
                         for f in task['data']['data_meta']['frames']]
            for name, path in pairs:
                if name not in names:
                    raise ValueError(f'Backup is missing {name}')
                if hashlib.sha256(backup.read(name)).hexdigest() != sha256(path):
                    raise ValueError(f'{path} differs from the CVAT backup')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--annotation', type=Path, required=True)
    parser.add_argument('--clips-csv', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--labels-only', action='store_true', help='Repeat check: lists and labels, no images')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    tasks = load_tasks(args.export, args.annotation)
    splits = {r['clip_id']: r for r in read_csv(args.clips_csv)}
    for task in tasks:
        if splits[task['clip']]['split'] != 'development' or splits[task['clip']]['source_id'] != task['source']:
            raise ValueError(f"{task['clip']} is not a development clip of {task['source']}")
    if not args.labels_only:
        check_backup(args.export, tasks)

    boxes, clip_frames = {}, {}
    for task in tasks:
        boxes[task['clip']], clip_frames[task['clip']] = collect(task)
    held_out = draw_held_out(tasks, boxes)
    held_clips = {clip for clips in held_out.values() for clip in clips}

    working = args.out.with_name(args.out.name + '.partial')
    for role in ('train', 'val'):
        (working / 'labels' / role).mkdir(parents=True)
        (working / 'images' / role).mkdir(parents=True)
    rows, counts = [], collections.Counter()
    for task in tasks:
        clip = task['clip']
        role = 'val' if clip in held_clips else 'train'
        wanted = sorted(boxes[clip])
        capture, position = None, 0
        if task['kind'] == 'H2' and not args.labels_only:
            capture = cv2.VideoCapture(task['video'])
            if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != task['data']['job']['frame_count']:
                raise ValueError(f'{clip}: video and CVAT frame counts differ')
        for frame in wanted:
            clip_frame = clip_frames[clip][frame]
            stem = f'{clip}_f{clip_frame:06d}'
            image_path = working / 'images' / role / f'{stem}.png'
            if not args.labels_only:
                if capture is not None:
                    image = None
                    while position <= frame:
                        ok, image = capture.read()
                        if not ok:
                            raise ValueError(f'{clip}: decoding stopped at frame {position}')
                        position += 1
                    if not cv2.imwrite(str(image_path), image):
                        raise OSError(image_path)
                else:
                    shutil.copyfile(task['folder'] / 'images' / task['data']['data_meta']['frames'][frame]['name'],
                                    image_path)
                if capture is None and cv2.imread(str(image_path)).shape != (H, W, 3):
                    raise ValueError(f'{image_path}: unexpected size')
            lines = [yolo_line(points) for points in boxes[clip][frame]]
            (working / 'labels' / role / f'{stem}.txt').write_text(''.join(line + '\n' for line in lines))
            rows.append({'image': f'{stem}.png', 'role': role, 'kind': task['kind'], 'task_id': task['id'],
                         'clip_id': clip, 'source_id': task['source'], 'task_frame': frame,
                         'clip_frame': clip_frame, 'boxes': len(lines)})
            group = 'H3' if task['kind'] == 'H3' else clip
            counts[f'{group}_images'] += 1
            counts[f'{group}_boxes'] += len(lines)
            counts['images'] += 1
            counts['boxes'] += len(lines)
            counts[f'{role}_images'] += 1
            counts[f'{role}_boxes'] += len(lines)
            counts['negatives'] += not lines
        if capture is not None:
            capture.release()
    for key, value in EXPECTED.items():
        if counts[key] != value:
            raise ValueError(f'{key}: expected {value}, got {counts[key]}')
    if counts['negatives'] != 20:
        raise ValueError(f"Expected the 20 empty frames, got {counts['negatives']}")

    fields = list(rows[0])
    with (working / 'IMAGES.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (working / 'data.yaml').write_text('train: images/train\nval: images/val\nnames:\n  0: person\n')
    order = sorted((t for t in tasks if t['kind'] == 'H3'), key=lambda t: t['rank'])
    manifest = {
        'dataset': 'camera1', 'training_ready': False, 'training_ready_note': READY_NOTE,
        'separate_session_split_frozen': False, 'separate_session_split_note': SPLIT_NOTE,
        'label_policy': LABEL_POLICY, 'data_yaml_sha256': sha256(working / 'data.yaml'),
        'decisions': ['DEC-056', 'DEC-081', 'DEC-085', 'DEC-086'], 'spec': 'specs/006-camera1-data-training',
        'seed': SEED, 'held_out': held_out, 'counts': dict(sorted(counts.items())),
        'stopping_point': {'clips_finished': len(order), 'clips_set': 27, 'order_followed': False,
                           'note': 'All 27 H3 clips finished, out of the DEC-081 order.',
                           'set_order': [t['clip'] for t in order]},
        'excluded': 'CVAT task 68 (H6, C01_EVENT_029) and every validation or test clip',
        'inputs': {'cvat_index_sha256': sha256(args.export / 'INDEX.csv'),
                   'clips_csv_sha256': sha256(args.clips_csv),
                   'task_json_sha256': {str(t['id']): sha256(next((args.export / 'tasks').glob(f"{t['id']}_*.json")))
                                        for t in tasks}},
        'script': f'04_MaNguon_Code/preprocessing/{Path(__file__).name}', 'script_sha256': sha256(__file__),
    }
    (working / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (working / 'READ_FIRST.txt').write_text(
        'Private Camera 1 training set (specs/006, DEC-086). Holds CCTV frames: keep local.\n'
        'images/ and labels/ are for D2/D3 training. val is the 5 held-out clips: they pick checkpoints only and\n'
        'are never reported. spotcheck/ is for the owner. training_ready stays false until the owner accepts it.\n')
    if not args.labels_only:
        spot = working / 'spotcheck'
        spot.mkdir()
        rng = random.Random(SEED)
        people = [r for r in rows if r['boxes']]
        picks = (rng.sample([r for r in people if r['clip_id'] == 'C01_EVENT_004'], 5)
                 + rng.sample([r for r in people if r['clip_id'] == 'C01_EVENT_021'], 3)
                 + rng.sample([r for r in people if r['kind'] == 'H3'], 12))
        for row in picks:
            image = cv2.imread(str(working / 'images' / row['role'] / row['image']))
            for line in (working / 'labels' / row['role'] / row['image'].replace('.png', '.txt')).read_text().splitlines():
                _, cx, cy, bw, bh = (float(v) for v in line.split())
                corner = (int((cx - bw / 2) * W), int((cy - bh / 2) * H))
                other = (int((cx + bw / 2) * W), int((cy + bh / 2) * H))
                cv2.rectangle(image, corner, other, (0, 255, 0), 2)
            cv2.imwrite(str(spot / row['image'].replace('.png', '.jpg')), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths = sorted(p for p in working.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
        with (working / 'SHA256SUMS').open('w') as stream:
            for path in paths:
                stream.write(f'{sha256(path)}  {path.relative_to(working)}\n')
    os.rename(working, args.out)
    print(json.dumps({'out': str(args.out), 'held_out': held_out, 'counts': dict(sorted(counts.items()))}, indent=1))


if __name__ == '__main__':
    main()
