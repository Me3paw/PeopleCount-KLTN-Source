#!/usr/bin/env python3
"""Full-recording Camera 2 review, sharing saved corrections with port 8766."""
import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

from event_store import EventStore, make_handler, parse_truth, tailnet_ip, timestamp_allowed

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REVIEW = REPO / '.private_data/cam02_event_review_2026-11-01_134327'
LINE = REPO / '.private_data/line_lock_2026-11-01_191447/C02_2026-11-01_191424_2ca21196.json'
LINE_SHA256 = '7c671b2d98e371a0cfeb1fa856f1337abe0d280b1f5341589f4f8c707f3871dd'
PROPOSALS = REPO / '.private_data/cam02_clip_proposals_2026-11-02_165446/proposals.json'
EVENT_FIELDS = {'event_id', 'source_id', 'source_file', 'timestamp_s', 'direction', 'origin_case_id', 'reviewed'}


def digest(content):
    return hashlib.sha256(content).hexdigest()


class RecordingStore(EventStore):
    def __init__(self, root, line=LINE, line_sha256=LINE_SHA256, proposal_path=PROPOSALS):
        content = Path(line).read_bytes()
        if digest(content) != line_sha256:
            raise ValueError('Frozen Camera 2 line hash mismatch')
        saved = json.loads(content)
        self.locked_geometry = {key: saved[key] for key in ('camera', 'width', 'height', 'line_normalized', 'in_side_sign', 'revision')}
        if self.locked_geometry['camera'] != 'C02':
            raise ValueError('Expected the frozen Camera 2 line')
        super().__init__(root, root)
        self.proposal_path = Path(proposal_path) if proposal_path is not None else None
        self.proposals = None
        if self.proposal_path:
            raw = self.proposal_path.read_bytes()
            self.proposals = json.loads(raw)
            self.proposal_id = digest(raw)[:16]
            selected = []
            for cut in self.proposals['cuts']:
                rec = self.recordings[cut['source_id']]
                if not (rec['offset'] <= cut['start_s'] < cut['end_s'] <= rec['offset']+rec['duration']):
                    raise ValueError('Clip proposal outside its recording part')
                if abs(cut['end_s']-cut['start_s']-150)>.001:
                    raise ValueError('Clip proposal outside the agreed length limits')
                selected.extend(cut['event_ids'])
            if len(selected) != len(set(selected)) or len(selected) != self.proposals['selected_events']:
                raise ValueError('Duplicate or missing selected event in clip proposals')

    def geometry(self, source_id):
        if source_id not in self.recordings:
            raise LookupError('Unknown Camera 2 recording part')
        line = self.locked_geometry
        return dict(camera='C02', width=line['width'], height=line['height'], geometry=line)

    def _payload(self):
        before = self.csv_path.read_bytes()
        rows = self.rows()
        if self.csv_path.read_bytes() != before:
            raise FileExistsError('Events changed while reading; reload')
        recordings = []
        for rec in self.recordings.values():
            recordings.append(dict(source_id=rec['source_id'], source_file=rec['filename'],
                canonical_source_file=rec['source_file'], duration_s=rec['duration'], offset_s=rec['offset'], fps=10,
                width=self.locked_geometry['width'], height=self.locked_geometry['height'],
                geometry=self.locked_geometry))
        recordings.sort(key=lambda r: (r['source_file'], r['offset_s']))
        events = []
        for row in rows:
            truth = row['human_truth']
            if truth and truth['deleted']:
                continue
            events.append(dict(event_id=row['case_id'], source_id=row['source_id'],
                source_file=self.recordings[row['source_id']]['source_file'],
                timestamp_s=truth['timestamp_s'] if truth else row['original_elapsed_s'],
                direction=truth['direction'] if truth else row['proposed_direction'],
                origin_case_id=row['case_id'], reviewed=truth is not None))
        payload = dict(manifest=dict(schema_version=1, session_id=self.session_id + '-recordings',
                                 recordings=recordings), events=events,
                    proposed_cuts=dict(cuts=[]), events_sha256=digest(before), flags={}, checked=[])
        if self.proposals is not None:
            originals = {r['source_id']: r for r in recordings}
            previews = []
            for cut in self.proposals['cuts']:
                original = originals[cut['source_id']]
                previews.append(dict(original, clip_id=cut['clip_id'],
                    source_offset_s=original['offset_s'], source_duration_s=original['duration_s'],
                    offset_s=cut['start_s'], duration_s=cut['end_s']-cut['start_s'],
                    event_ids=cut['event_ids'], padding_before_s=cut['padding_before_s'],
                    padding_after_s=cut['padding_after_s'], boundary_limited=cut['boundary_limited'],
                    context_overlaps=cut['context_overlaps']))
            payload['manifest']['recordings'] = previews
            payload['manifest']['session_id'] = self.session_id + '-clips-' + self.proposal_id
            payload['proposed_cuts'] = self.proposals
            outside = [e['event_id'] for e in events if e['reviewed'] and not any(
                cut['source_id']==e['source_id'] and cut['start_s']<=e['timestamp_s']<cut['end_s']
                for cut in self.proposals['cuts'])]
            payload['clip_selection'] = dict(proposed_clips=len(previews), selected_events=self.proposals['selected_events'],
                unreviewed_preserved=sum(not e['reviewed'] for e in events), outside_clip_event_ids=outside)
        return payload

    def payload(self):
        lock = self._locked()
        try:
            with self.thread_lock:
                return self._payload()
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def save_batch(self, expected_hash, submitted):
        if not isinstance(submitted, list) or len(submitted) > 100000:
            raise ValueError('Invalid event list')
        lock = self._locked()
        try:
            with self.thread_lock:
                before = self.csv_path.read_bytes()
                if digest(before) != expected_hash:
                    raise FileExistsError('Saved reviews changed on 8766 or another tab. Reload before saving.')
                snapshot = self._payload()
                baseline = {e['event_id']: e for e in snapshot['events']}
                with self.csv_path.open(encoding='utf-8-sig', newline='') as stream:
                    reader = csv.DictReader(stream)
                    headers, rows = list(reader.fieldnames or []), list(reader)
                required = {'case_id', 'camera', 'source_file', 'direction', 'original_timestamp',
                            'original_elapsed_s', 'status', 'human_truth'}
                if not required <= set(headers) or len(headers) != len(set(headers)):
                    raise ValueError('Invalid shared CSV headers')
                if any(None in row or any(v is None for v in row.values()) for row in rows):
                    raise ValueError('Malformed shared CSV; nothing saved')
                by_id = {row['case_id']: row for row in rows}
                if len(by_id) != len(rows):
                    raise ValueError('Duplicate event identity in shared CSV')
                wanted = {}
                for event in submitted:
                    if not isinstance(event, dict) or set(event) != EVENT_FIELDS:
                        raise ValueError('Invalid event fields')
                    eid, sid = event['event_id'], event['source_id']
                    if not isinstance(eid, str) or eid in wanted or sid not in self.recordings:
                        raise ValueError('Invalid or duplicate event identity')
                    rec = self.recordings[sid]
                    if event['source_file'] != rec['source_file'] or not isinstance(event['reviewed'], bool):
                        raise ValueError('Event identity or review state mismatch')
                    truth = dict(timestamp_s=event['timestamp_s'], direction=event['direction'], deleted=False)
                    parse_truth(json.dumps(truth))
                    if not timestamp_allowed(event['timestamp_s'], rec['offset'], rec['duration']):
                        raise ValueError('Timestamp is outside this recording part')
                    old = baseline.get(eid)
                    if old:
                        if event['source_id'] != old['source_id'] or event['origin_case_id'] != old['origin_case_id']:
                            raise ValueError('Cannot move an event to another recording')
                        if old['reviewed'] and not event['reviewed']:
                            raise ValueError('Cannot clear a saved review')
                    elif eid in by_id or not re.fullmatch(re.escape(sid) + r'_manual_[a-f0-9]{32}', eid):
                        raise ValueError('Invalid new event identity')
                    elif event['origin_case_id']:
                        raise ValueError('New events cannot claim a proposal identity')
                    wanted[eid] = (event, truth)
                # Validate the entire batch before writing. The same file lock and atomic
                # CSV replacement as 8766 prevent partial saves and lost corrections.
                changed = False
                for eid, old in baseline.items():
                    row = by_id[eid]
                    if eid not in wanted:
                        truth = dict(timestamp_s=float(old['timestamp_s']), direction=old['direction'], deleted=True)
                    else:
                        event, truth = wanted[eid]
                        modified = (float(event['timestamp_s']) != float(old['timestamp_s'])
                                    or event['direction'] != old['direction'])
                        if not modified and event['reviewed'] == old['reviewed']:
                            continue
                    row['human_truth'] = json.dumps(parse_truth(json.dumps(truth)), separators=(',', ':'))
                    changed = True
                for eid, (event, truth) in wanted.items():
                    if eid in baseline:
                        continue
                    rec = self.recordings[event['source_id']]
                    stamp = float(truth['timestamp_s'])
                    row = {key: '' for key in headers}
                    row.update(case_id=eid, camera='C02', source_file=rec['source_file'],
                        direction=truth['direction'], original_elapsed_s=str(stamp),
                        original_timestamp=f'{int(stamp)//3600:02d}:{int(stamp)//60%60:02d}:{stamp%60:06.3f}',
                        status='human_added', human_truth=json.dumps(parse_truth(json.dumps(truth)), separators=(',', ':')))
                    # 8766 displays manual events beneath the preceding event in
                    # their recording. Keep that anchor in the same file group.
                    anchors = [index for index, prior in enumerate(rows)
                               if prior['source_file'] == rec['source_file'] and prior['camera'] == 'C02']
                    rows.insert(anchors[-1] + 1 if anchors else len(rows), row)
                    changed = True
                if changed:
                    backup = self.review_root / f'IN_OUT_EVENTS_before_recording_save_{datetime.now():%Y-%m-%d_%H%M%S_%f}.csv'
                    with backup.open('xb') as stream:
                        stream.write(before)
                        stream.flush()
                        os.fsync(stream.fileno())
                    backup.chmod(0o600)
                    self._atomic_csv(headers, rows)
                return self._payload()
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()


def recording_handler(store, port_getter, origins=()):
    base = make_handler(store, HERE, port_getter, origins)

    class Handler(base):
        def _serve_get(self):
            if urlsplit(self.path).path != '/api/data':
                return super()._serve_get()
            if self.headers.get('Host') not in {urlsplit(o).netloc for o in
                    (f'http://localhost:{port_getter()}', f'http://127.0.0.1:{port_getter()}', *origins)}:
                return self.reply({'error': 'Use the local or Tailscale reviewer address'}, 403)
            try:
                self.reply(store.payload())
            except FileExistsError as error:
                self.reply({'error': str(error)}, 409)

        def do_POST(self):
            if not self._same_origin():
                self.close_connection = True
                return self.reply({'error': 'Save from this reviewer page'}, 403)
            if urlsplit(self.path).path != '/api/batch':
                return self.reply({'error': 'Unknown endpoint'}, 404)
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if self.headers.get_content_type() != 'application/json' or not 0 < length <= 2_000_000:
                    raise ValueError('Invalid save request')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict) or set(payload) != {'events_sha256', 'events'}:
                    raise ValueError('Invalid save fields')
                self.reply(store.save_batch(payload['events_sha256'], payload['events']))
            except FileExistsError as error:
                self.reply({'error': str(error)}, 409)
            except (ValueError, TypeError, KeyError) as error:
                self.reply({'error': str(error)}, 400)
            except Exception:
                self.reply({'error': 'Save failed; reload before trying again'}, 500)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-root', type=Path, default=REVIEW)
    parser.add_argument('--proposal-file', type=Path, default=PROPOSALS)
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--tailscale-origin', action='append', default=[])
    args = parser.parse_args()
    for origin in args.tailscale_origin:
        parsed = urlsplit(origin)
        if (parsed.scheme != 'http' or not parsed.hostname or not tailnet_ip(parsed.hostname)
                or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment):
            parser.error('Expected an exact HTTP Tailscale-IP origin')
    os.umask(0o077)
    store = RecordingStore(args.review_root, proposal_path=args.proposal_file)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), recording_handler(
        store, lambda: server.server_address[1], args.tailscale_origin))
    print(f'Camera 2 proposed-clip reviewer: http://localhost:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
