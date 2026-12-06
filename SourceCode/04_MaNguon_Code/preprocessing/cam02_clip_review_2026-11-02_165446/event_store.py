#!/usr/bin/env python3
"""Private local review UI for correcting proposed CCTV crossing events."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import mimetypes
import os
import re
import tempfile
import threading
import ipaddress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from count_audit import classify_cases
from camera_geometry import GeometryStore, validate_points

HERE = Path(__file__).resolve().parent
DEFAULT_REVIEW = HERE.parents[2] / '.private_data' / 'cam02_event_review_2026-11-01_134327'
DEFAULT_DATA = DEFAULT_REVIEW
ID_PREFIX = re.compile(r'^(source_\d{3}(?:_after_07m24s|_before_07m22s)?)_')


def byte_range(header, size):
    if header is None:
        return 0, size - 1
    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
    if not match or not any(match.groups()) or size == 0:
        raise ValueError('Invalid byte range')
    first, last = match.groups()
    if not first:
        count = int(last)
        if count <= 0:
            raise ValueError('Invalid byte range')
        return max(0, size - count), size - 1
    start = int(first)
    end = min(int(last), size - 1) if last else size - 1
    if start >= size or start > end:
        raise ValueError('Unsatisfiable byte range')
    return start, end


def part_id(case_id):
    match = ID_PREFIX.match(case_id)
    if not match:
        raise ValueError('Invalid event case_id')
    return match.group(1)


def parse_truth(raw):
    if not raw:
        return None
    value = json.loads(raw)
    if (not isinstance(value, dict) or set(value) != {'timestamp_s', 'direction', 'deleted'}
            or isinstance(value['timestamp_s'], bool) or not isinstance(value['timestamp_s'], (int, float))
            or not math.isfinite(value['timestamp_s']) or value['direction'] not in {'IN', 'OUT'}
            or not isinstance(value['deleted'], bool)):
        raise ValueError('Invalid human_truth JSON')
    return {'timestamp_s': float(value['timestamp_s']), 'direction': value['direction'], 'deleted': value['deleted']}


def timestamp_allowed(seconds, offset, duration):
    return (isinstance(seconds, (int, float)) and not isinstance(seconds, bool)
            and math.isfinite(seconds) and offset <= seconds < offset + duration)


class EventStore:
    def __init__(self, review_root, dataset_root):
        self.review_root = Path(review_root).resolve(strict=True)
        self.dataset_root = Path(dataset_root).resolve(strict=True)
        self.manifest_path = (self.review_root / 'review_manifest.json').resolve(strict=True)
        self.csv_path = (self.review_root / 'IN_OUT_EVENTS.csv').resolve(strict=True)
        if not self.csv_path.is_relative_to(self.dataset_root):
            raise ValueError('Event CSV must resolve under the fixed private dataset root')
        self.session_id = hashlib.sha256(f'{self.review_root}\0{self.csv_path}'.encode()).hexdigest()[:16]
        manifest = json.loads(self.manifest_path.read_text(encoding='utf-8'))
        self.recordings = {}
        for recording in manifest['recordings']:
            ready = recording['ready']
            source = ready['source']
            if source['camera'] != 'C02':
                raise ValueError('This review accepts Camera 2 only; Camera 1 is frozen')
            source_id = source['id']
            video = Path(recording['video']).resolve(strict=True)
            geometry = (Path(recording['root']).resolve(strict=True) / 'geometry' / f"{source['camera']}.json")
            if not video.is_file() or not geometry.is_file():
                raise ValueError(f'Missing video or saved geometry for {source_id}')
            offset = float(ready.get('source_offset_s', 0))
            duration = float(ready.get('sampled_duration_s', source['duration']))
            original_name = re.sub(r'_(?:after_07m24s|before_07m22s)(?=\.mp4$)', '', source['filename'])
            self.recordings[source_id] = {
                'source_id': source_id, 'filename': source['filename'], 'source_file': original_name, 'camera': source['camera'],
                'video': video, 'geometry': geometry, 'offset': offset, 'duration': duration,
            }
        self.thread_lock = threading.RLock()
        self.lock_path = self.dataset_root / '.private_data' / 'clip_selector_v2.lock'

    def _locked(self):
        self.lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        stream = self.lock_path.open('a+b')
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        return stream

    def rows(self):
        with self.thread_lock:
            with self.csv_path.open('r', encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                if not reader.fieldnames or not {'case_id', 'camera', 'source_file', 'direction', 'original_timestamp', 'original_elapsed_s'} <= set(reader.fieldnames):
                    raise ValueError('Event CSV is missing required columns')
                result = []
                seen = set()
                previous_case_id = None
                for row in reader:
                    case_id = row['case_id']
                    if not case_id or case_id in seen:
                        raise ValueError('Event CSV contains a missing or duplicate case_id')
                    seen.add(case_id)
                    sid = part_id(case_id)
                    recording = self.recordings.get(sid)
                    if recording is None:
                        continue
                    if row['camera'] != recording['camera'] or row['source_file'] != recording['source_file']:
                        raise ValueError(f'Event row identity does not match {case_id}')
                    original = float(row['original_elapsed_s'])
                    if not timestamp_allowed(original, recording['offset'], recording['duration']):
                        continue
                    raw = row.get('human_truth', '') or ''
                    truth = parse_truth(raw)
                    geometry = self.geometry(sid)['geometry']
                    result.append({
                        'case_id': case_id, 'camera': row['camera'], 'source_file': row['source_file'],
                        'source_id': sid, 'filename': recording['filename'], 'offset_s': recording['offset'],
                        'duration_s': recording['duration'], 'original_timestamp': row['original_timestamp'],
                        'original_elapsed_s': original, 'proposed_direction': row['direction'],
                        'proposed_track_id': row.get('proposed_track_id', ''),
                        'human_truth_raw': raw, 'human_truth': truth, 'geometry': geometry,
                        'is_manual': row.get('status') == 'human_added',
                        'insert_after': previous_case_id if row.get('status') == 'human_added' else None,
                    })
                    previous_case_id = case_id
                return self.attach_audit_flags(result)

    def attach_audit_flags(self, events):
        path=self.review_root/'selector_count_audit.json'
        if not path.exists():return events
        path=path.resolve(strict=True)
        if not path.is_relative_to(self.dataset_root):
            raise ValueError('Audit file must remain under the private dataset root')
        catalog=json.loads(path.read_text())
        by_id={event['case_id']:event for event in events}
        for warning in classify_cases(catalog['cases'],events,radius=10):
            for case_id in warning['nearby_case_ids']:
                by_id[case_id].setdefault('audit_flags',[]).append(warning)
        return events

    def geometry(self, source_id):
        recording = self.recordings.get(source_id)
        if recording is None:
            raise LookupError('Unknown usable video part')
        with self.thread_lock:
            override = self.review_root / 'camera_geometry' / f"{recording['camera']}.json"
            saved = json.loads((override if override.exists() else recording['geometry']).read_text())
            keys = ('camera', 'width', 'height', 'line_normalized', 'in_side_sign', 'points',
                    'room_point_normalized', 'revision', 'status', 'source_time_s', 'saved_at')
            geometry = {key: saved[key] for key in keys if key in saved}
            return dict(camera=recording['camera'], width=saved['width'], height=saved['height'], geometry=geometry)

    def save_geometry(self, source_id, payload):
        recording = self.recordings.get(source_id)
        if recording is None:
            raise LookupError('Unknown usable video part')
        if not isinstance(payload, dict) or set(payload) != {'points', 'expected_revision', 'source_time_s'}:
            raise ValueError('Invalid camera-line fields')
        validate_points(payload['points'])
        if not timestamp_allowed(payload['source_time_s'], recording['offset'], recording['duration']):
            raise ValueError('Reference frame is outside this usable video part')
        lock = self._locked()
        try:
            with self.thread_lock:
                current = self.geometry(source_id)['geometry']
                if payload['expected_revision'] != current.get('revision'):
                    raise FileExistsError('The camera line changed in another tab. Reload before redrawing.')
                folder = self.review_root / 'camera_geometry'
                geometry_store = GeometryStore(folder)
                target = folder / f"{recording['camera']}.json"
                if not target.exists():
                    with target.open('xb') as handle:
                        handle.write(recording['geometry'].read_bytes())
                    target.chmod(0o600)
                previous = folder / f"{recording['camera']}_before_{current.get('revision', 'initial')}.json"
                if not previous.exists():
                    with previous.open('xb') as handle:
                        handle.write(target.read_bytes())
                    previous.chmod(0o600)
                return geometry_store.save(recording['video'], payload)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def video(self, source_id):
        recording = self.recordings.get(source_id)
        if not recording:
            return None
        return recording['video']

    def save(self, case_id, expected_raw, truth):
        sid = part_id(case_id)
        recording = self.recordings.get(sid)
        if recording is None:
            raise ValueError('Event has no usable video part')
        if not isinstance(expected_raw, str):
            raise ValueError('Expected saved state must be a string')
        if not isinstance(truth, dict) or set(truth) != {'timestamp_s', 'direction', 'deleted'}:
            raise ValueError('Invalid correction payload')
        parse_truth(json.dumps(truth, separators=(',', ':')))
        if not timestamp_allowed(truth['timestamp_s'], recording['offset'], recording['duration']):
            raise ValueError('Timestamp is outside this usable video part')
        lock = self._locked()
        try:
            with self.thread_lock:
                with self.csv_path.open('r', encoding='utf-8-sig', newline='') as stream:
                    reader = csv.DictReader(stream)
                    headers = list(reader.fieldnames or [])
                    if len(headers) != len(set(headers)) or not headers:
                        raise ValueError('Event CSV has invalid headers')
                    if 'human_truth' not in headers:
                        self._backup_original()
                        headers.append('human_truth')
                    rows = list(reader)
                if any(None in row or any(value is None for value in row.values()) for row in rows):
                    raise ValueError('Event CSV contains a malformed row; no cells were changed')
                matches = [row for row in rows if row.get('case_id') == case_id]
                if len(matches) != 1:
                    raise LookupError('Event case_id is missing or duplicated')
                row = matches[0]
                if (row.get('source_file') != recording['source_file'] or row.get('camera') != recording['camera']
                        or part_id(case_id) != sid):
                    raise ValueError('Event row identity validation failed')
                previous = row.get('human_truth', '') or ''
                if previous != expected_raw:
                    raise StaleWrite(previous)
                row['human_truth'] = json.dumps({
                    'timestamp_s': float(truth['timestamp_s']), 'direction': truth['direction'],
                    'deleted': truth['deleted'],
                }, separators=(',', ':'), ensure_ascii=True)
                self._atomic_csv(headers, rows)
                return row['human_truth']
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def _backup_original(self):
        private = self.dataset_root / '.private_data'
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        backup = private / 'IN_OUT_EVENTS.before_human_truth.csv'
        data = self.csv_path.read_bytes()
        if backup.exists():
            if backup.read_bytes() != data:
                raise ValueError('The private original CSV backup does not match; refusing to add human_truth')
            return
        fd = os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except Exception:
            backup.unlink(missing_ok=True)
            raise

    def add(self, case_id, after_case_id, initial_truth, truth):
        sid = part_id(after_case_id)
        if not re.fullmatch(re.escape(sid)+r'_manual_[a-f0-9]{32}', case_id):
            raise ValueError('Invalid new event identity')
        recording = self.recordings.get(sid)
        if recording is None:
            raise ValueError('Event has no usable video part')
        for value in (initial_truth, truth):
            parse_truth(json.dumps(value))
            if not timestamp_allowed(value['timestamp_s'], recording['offset'], recording['duration']):
                raise ValueError('Timestamp is outside this usable video part')
        if initial_truth['deleted']:
            raise ValueError('A new event must start undeleted')
        lock = self._locked()
        try:
            with self.thread_lock:
                with self.csv_path.open(encoding='utf-8-sig', newline='') as stream:
                    reader = csv.DictReader(stream)
                    headers, rows = list(reader.fieldnames or []), list(reader)
                required = {'case_id', 'camera', 'source_file', 'direction', 'original_timestamp', 'original_elapsed_s', 'status'}
                if not required <= set(headers) or len(headers) != len(set(headers)):
                    raise ValueError('Event CSV has invalid headers')
                if any(None in row or any(value is None for value in row.values()) for row in rows):
                    raise ValueError('Event CSV contains a malformed row')
                duplicate = next((row for row in rows if row['case_id'] == case_id), None)
                if duplicate is not None:
                    raise StaleWrite(duplicate.get('human_truth', ''))
                anchors = [(index, row) for index, row in enumerate(rows) if row['case_id'] == after_case_id]
                if len(anchors) != 1:
                    raise LookupError('Save the preceding event before adding another')
                index, anchor = anchors[0]
                if anchor['source_file'] != recording['source_file'] or anchor['camera'] != recording['camera']:
                    raise ValueError('Preceding event identity does not match')
                if 'human_truth' not in headers:
                    self._backup_original()
                    headers.append('human_truth')
                stamp = float(initial_truth['timestamp_s'])
                raw = json.dumps(parse_truth(json.dumps(truth)), separators=(',', ':'))
                row = {key: '' for key in headers}
                row.update(case_id=case_id, camera=recording['camera'], source_file=recording['source_file'],
                    direction=initial_truth['direction'], original_elapsed_s=str(stamp),
                    original_timestamp=f'{int(stamp)//3600:02d}:{int(stamp)//60%60:02d}:{stamp%60:06.3f}',
                    status='human_added', human_truth=raw)
                rows.insert(index+1, row)
                self._atomic_csv(headers, rows)
                return raw
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def _atomic_csv(self, headers, rows):
        original_mode = self.csv_path.stat().st_mode & 0o777
        fd, name = tempfile.mkstemp(prefix='.human_truth.', suffix='.tmp', dir=self.csv_path.parent)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=headers, extrasaction='ignore', lineterminator='\n')
                writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(name, original_mode)
            os.replace(name, self.csv_path)
            dir_fd = os.open(self.csv_path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            Path(name).unlink(missing_ok=True)


class StaleWrite(Exception):
    def __init__(self, current):
        self.current = current


def tailnet_ip(host):
    # The owner reaches the reviewer by Tailscale IP, forwarded to the local server.
    try:
        return ipaddress.ip_address(host) in ipaddress.ip_network('100.64.0.0/10')
    except ValueError:
        return False


def make_handler(store, asset_root, port_getter, extra_origins=()):
    def allowed_origins():
        port = port_getter()
        return {f'http://127.0.0.1:{port}', f'http://localhost:{port}', *extra_origins}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def reply(self, payload, status=200):
            body = json.dumps(payload, ensure_ascii=True).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _same_origin(self):
            host = self.headers.get('Host', '')
            origin = self.headers.get('Origin', '')
            return origin in allowed_origins() and urlsplit(origin).netloc == host

        def do_POST(self):
            if not self._same_origin():
                self.close_connection = True
                self.reply({'error': 'Save from this local selector page.'}, 403)
                return
            route = urlsplit(self.path).path
            if route not in {'/api/save', '/api/add', '/api/geometry'}:
                self.reply({'error': 'Unknown endpoint.'}, 404)
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 8192 or self.headers.get_content_type() != 'application/json':
                    raise ValueError('Invalid save request')
                payload = json.loads(self.rfile.read(length))
                if route == '/api/geometry':
                    if not isinstance(payload, dict) or set(payload) != {'source_id', 'points', 'expected_revision', 'source_time_s'}:
                        raise ValueError('Invalid camera-line request')
                    source_id = payload.pop('source_id')
                    store.save_geometry(source_id, payload)
                    self.reply(store.geometry(source_id))
                    return
                if route == '/api/add':
                    if set(payload) != {'case_id', 'after_case_id', 'initial_truth', 'human_truth'}:
                        raise ValueError('Invalid new event fields')
                    raw = store.add(payload['case_id'], payload['after_case_id'], payload['initial_truth'], payload['human_truth'])
                else:
                    if set(payload) != {'case_id', 'expected_human_truth_raw', 'human_truth'}:
                        raise ValueError('Invalid save fields')
                    raw = store.save(payload['case_id'], payload['expected_human_truth_raw'], payload['human_truth'])
                self.reply({'human_truth_raw': raw})
            except FileExistsError as error:
                self.reply({'error': str(error)}, 409)
            except StaleWrite as error:
                self.reply({'error': 'This event changed in another session.', 'human_truth_raw': error.current}, 409)
            except LookupError as error:
                self.reply({'error': str(error)}, 404)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                self.reply({'error': str(error)}, 400)
            except Exception:
                self.reply({'error': 'Save failed; the previous CSV remains available.'}, 500)

        def do_GET(self):
            try:
                self._serve_get()
            except (BrokenPipeError, ConnectionResetError):
                # Browsers routinely cancel obsolete video range requests while seeking.
                self.close_connection = True

        def _serve_get(self):
            if self.headers.get('Host') not in {urlsplit(origin).netloc for origin in allowed_origins()}:
                self.send_error(403, 'Use the local selector address')
                return
            path = unquote(urlsplit(self.path).path)
            if path == '/api/geometry':
                try:
                    query = parse_qs(urlsplit(self.path).query)
                    self.reply(store.geometry(query.get('source_id', [''])[0]))
                except LookupError as error:
                    self.reply({'error': str(error)}, 404)
                return
            if path == '/api/events':
                try:
                    self.reply({'session_id': store.session_id, 'events': store.rows()})
                except Exception:
                    self.reply({'error': 'Could not read the private review data.'}, 500)
                return
            if path in {'/', '/index.html'}:
                target = asset_root / 'index.html'
            elif path in {'/app.js', '/style.css', '/logic.js', '/boundary.js'}:
                target = asset_root / path.lstrip('/')
            elif path.startswith('/video/'):
                target = store.video(path[len('/video/'):])
            else:
                target = None
            if target is None or not target.is_file():
                self.send_error(404)
                return
            size = target.stat().st_size
            try:
                start, end = byte_range(self.headers.get('Range'), size)
            except ValueError:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            partial = self.headers.get('Range') is not None
            self.send_response(206 if partial else 200)
            self.send_header('Content-Type', mimetypes.guess_type(target.name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            if target.suffix == '.html':
                self.send_header('Content-Security-Policy', "default-src 'self'; media-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            if partial:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            with target.open('rb') as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = stream.read(min(262144, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--review-root', type=Path, default=DEFAULT_REVIEW)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--tailscale-origin', action='append', default=[])
    args = parser.parse_args()
    for origin in args.tailscale_origin:
        parsed = urlsplit(origin)
        if (parsed.scheme not in {'http', 'https'} or not parsed.hostname
                or not (parsed.hostname.endswith('.ts.net') or tailnet_ip(parsed.hostname)) or parsed.username or parsed.password
                or parsed.path or parsed.query or parsed.fragment):
            parser.error('Tailscale origin must be an exact http(s) origin on .ts.net or a tailnet IP')
    store = EventStore(args.review_root, args.data_root)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(
        store, HERE, lambda: server.server_address[1], args.tailscale_origin))
    print(f'Private event review: http://localhost:{server.server_address[1]}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
