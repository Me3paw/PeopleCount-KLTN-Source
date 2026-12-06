#!/usr/bin/env python3
"""Regenerate unreviewed Camera 2 events from preserved RT-DETR-L/BoT-SORT tracks."""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3

REPO = Path(__file__).resolve().parents[3]
DEFAULT_LINE = REPO / '.private_data/line_lock_2026-10-29_000501/C02_2026-10-26_104920_5df12ee6.json'
DEFAULT_OUTPUT = REPO / '.private_data' / Path(__file__).parent.name


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class CentroidCrossings:
    """Plain finite-segment crossings; every crossing counts, with no gap bridging."""
    def __init__(self, geometry):
        self.a, self.b = [(x * geometry['width'], y * geometry['height'])
                          for x, y in geometry['line_normalized']]
        self.vector = (self.b[0] - self.a[0], self.b[1] - self.a[1])
        self.inside = geometry['in_side_sign']
        if math.hypot(*self.vector) == 0 or self.inside not in (-1, 1):
            raise ValueError('Invalid locked counting line')
        self.states = {}

    def update(self, frame, track, box):
        if not all(map(math.isfinite, box)) or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('Invalid cached box')
        point = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        signed = self.vector[0] * (point[1] - self.a[1]) - self.vector[1] * (point[0] - self.a[0])
        state = self.states.get(track)
        if state is not None and frame <= state['last_frame']:
            raise ValueError('Duplicate or unordered track observation')
        if state is None or frame != state['last_frame'] + 1:
            state = {'last_frame': frame, 'anchor': None}
            self.states[track] = state
        state['last_frame'] = frame
        # A touch followed by retreat is not a crossing. Keep the last nonzero side
        # through observations exactly on the line, but never through missing frames.
        if signed == 0:
            return None
        previous = state['anchor']
        state['anchor'] = (frame, point, signed)
        if previous is None or (previous[2] > 0) == (signed > 0):
            return None
        old_frame, old_point, old_signed = previous
        fraction = old_signed / (old_signed - signed)
        intersection = (old_point[0] + fraction * (point[0] - old_point[0]),
                        old_point[1] + fraction * (point[1] - old_point[1]))
        along = ((intersection[0] - self.a[0]) * self.vector[0]
                 + (intersection[1] - self.a[1]) * self.vector[1]) / sum(v*v for v in self.vector)
        if not 0 <= along <= 1:
            return None
        return {'track_id': track, 'crossing_frame': old_frame + fraction * (frame - old_frame),
                'direction': 'IN' if (1 if signed > 0 else -1) == self.inside else 'OUT'}


def write_csv(path, fields, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def prepare(review, line_path, output):
    os.umask(0o077)
    if output.exists():
        raise FileExistsError('Refusing to replace a review or its saved corrections')
    geometry = json.loads(line_path.read_text())
    if geometry['camera'] != 'C02' or geometry['revision'] != '5df12ee6a44a40cab1e59f0b5d5d4d69':
        raise ValueError('Expected the DEC-083 locked Camera 2 line')
    manifest_path = review / 'review_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    recordings = [r for r in manifest['recordings'] if r['ready']['source']['camera'] == 'C02']
    if not recordings:
        raise ValueError('No Camera 2 recordings')
    previous_csv = review / 'IN_OUT_EVENTS.csv'
    preserved = {str(previous_csv): digest(previous_csv), str(line_path): digest(line_path)}
    frozen = REPO / '03_DuLieu/private/d01/events_final_2026-11-01_001308'
    for path in (frozen / 'EVENTS.csv', frozen / 'CLIPS.csv'):
        preserved[str(path)] = digest(path)
    with previous_csv.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        old_fields = reader.fieldnames
        old_rows = [r for r in reader if r['camera'] == 'C02']
    all_events, sources = [], []
    for recording in recordings:
        source = recording['ready']['source']
        sid = source['id']
        db = Path(recording['database']).resolve(strict=True)
        root = Path(recording['root'])
        with sqlite3.connect(f'{db.as_uri()}?mode=ro', uri=True) as connection:
            metadata = {k: json.loads(v) for k, v in connection.execute('select key,value from metadata')}
        detector_path = root / 'manifest.json'
        inherited = {}
        if not detector_path.is_file():
            parent = recording['ready']['parent_source']
            candidates = {Path(r['root']) for r in recordings
                          if (Path(r['root']) / 'manifest.json').is_file()
                          and (Path(r['root']) / 'proposals' / f'{parent["id"]}.sqlite').is_file()}
            if len(candidates) != 1:
                raise ValueError(f'Cannot uniquely establish parent provenance for {sid}')
            parent_root, = candidates
            parent_db = parent_root / 'proposals' / f'{parent["id"]}.sqlite'
            parent_hash = digest(parent_db)
            if parent_hash != metadata['parent_track_sqlite_sha256']:
                raise ValueError(f'Parent tracks changed for {sid}')
            if metadata['source_first_frame'] / 10 != float(recording['ready']['source_offset_s']):
                raise ValueError(f'Split-part offset mismatch for {sid}')
            detector_path = parent_root / 'manifest.json'
            with sqlite3.connect(f'{parent_db.resolve().as_uri()}?mode=ro', uri=True) as connection:
                parent_metadata = {k: json.loads(v) for k, v in connection.execute('select key,value from metadata')}
            inherited = dict(parent_database=str(parent_db), parent_sqlite_sha256=parent_hash,
                             source_first_frame=metadata['source_first_frame'],
                             source_end_frame_exclusive=metadata['source_end_frame_exclusive'])
        else:
            parent_metadata = metadata
        detector = json.loads(detector_path.read_text())
        if (Path(detector['weights']).name != 'rtdetr-l.pt'
                or detector['tracker']['tracker_type'] != 'botsort' or detector['fps'] != 10):
            raise ValueError(f'Unexpected detector/tracker or sample grid for {sid}')
        before = digest(db)
        expected_hash = recording['ready']['files'][f'proposals/{sid}.sqlite']
        if before != expected_hash:
            raise ValueError(f'Cached database does not match its recorded hash for {sid}')
        counter = CentroidCrossings(geometry)
        events, observations = [], 0
        offset = float(recording['ready'].get('source_offset_s', 0))
        duration = float(recording['ready']['sampled_duration_s'])
        with sqlite3.connect(f'{db.as_uri()}?mode=ro', uri=True) as connection:
            if metadata['fps'] != 10 or parent_metadata['tracker'] != detector['tracker']:
                raise ValueError(f'Unexpected cached tracker metadata for {sid}')
            rows = connection.execute('select frame,track_id,x1,y1,x2,y2 from tracks order by frame,track_id')
            for frame, track, *box in rows:
                if not 0 <= frame < recording['ready']['sampled_frames']:
                    raise ValueError(f'Track frame outside sampled video for {sid}')
                observations += 1
                event = counter.update(frame, track, box)
                if event:
                    stamp = offset + event['crossing_frame'] / 10
                    if not offset <= stamp < offset + duration:
                        raise ValueError('Crossing outside recording part')
                    events.append(event | {'timestamp_s': stamp})
        if digest(db) != before:
            raise ValueError(f'Cached tracks changed during regeneration for {sid}')
        original = re.sub(r'_(?:after_07m24s|before_07m22s)(?=\.mp4$)', '', source['filename'])
        for index, event in enumerate(sorted(events, key=lambda e: (e['timestamp_s'], e['track_id'])), 1):
            stamp = event['timestamp_s']
            all_events.append(dict(case_id=f'{sid}_centroid_{index:06d}', camera='C02', source_file=original,
                direction=event['direction'], original_timestamp=f'{int(stamp)//3600:02d}:{int(stamp)//60%60:02d}:{stamp%60:06.3f}',
                original_elapsed_s=f'{stamp:.9f}', proposed_track_id=event['track_id'], review_jobs='',
                status='unverified_candidate', human_truth=''))
        sources.append(dict(source_id=sid, database=str(db), sqlite_sha256=before,
            detector_manifest_sha256=digest(detector_path), detector='RT-DETR-L',
            weights_sha256=detector['weights_sha256'], tracker=detector['tracker'],
            fps=10, source_offset_s=offset, observations=observations, events=len(events), **inherited))
        print(f'{sid}: {len(events)} unreviewed events from {observations} cached boxes', flush=True)
    output.mkdir(mode=0o700, parents=True)
    (output / 'camera_geometry').mkdir()
    shutil.copy2(line_path, output / 'camera_geometry/C02.json')
    write_csv(output / 'IN_OUT_EVENTS.csv', old_fields, all_events)
    write_csv(output / 'previous_C02_events.csv', old_fields, old_rows)
    manifest.update(recordings=recordings, annotation_state='unverified_proposals',
                    regenerated_from_cached_tracks=True, counting_point='bbox_centroid',
                    counting_line_revision=geometry['revision'], config={'fps': 10, 'counter': 'plain finite-segment centroid crossings'})
    (output / 'review_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if any(digest(path) != value for path, value in preserved.items()):
        raise ValueError('A preserved input changed during regeneration')
    counts = dict(collections.Counter(row['direction'] for row in all_events))
    report = dict(schema_version=1, purpose='annotation proposals only; human review required',
        detector_inference_rerun=False, tracking_rerun=False, event_proposals_regenerated=True,
        counting_point='bbox_centroid', finite_segment=True, repeat_crossings=True,
        gap_bridging=False, line_revision=geometry['revision'], line_sha256=digest(line_path),
        previous_C02_rows=len(old_rows), previous_C02_corrections=sum(bool(r.get('human_truth')) for r in old_rows),
        previous_labels='preserved in previous_C02_events.csv; not transferred to changed proposals',
        preserved_input_hashes=preserved, sources=sources, events=len(all_events), counts=counts,
        generated_csv_sha256=digest(output / 'IN_OUT_EVENTS.csv'),
        preserved_selector='clip_selector_v2_2026-10-25_210723', runtime_verified=False)
    (output / 'regeneration.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'review_root': str(output), 'events': len(all_events), 'counts': counts,
                      'preserved_C02_corrections': report['previous_C02_corrections']}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-root', type=Path, required=True)
    parser.add_argument('--line', type=Path, default=DEFAULT_LINE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    prepare(args.review_root, args.line, args.output)
