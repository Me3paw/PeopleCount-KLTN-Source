#!/usr/bin/env python3
"""Private full-recording audit selector with attention flags. Writes only the audit copy's
events.csv and flags_checked.json."""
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
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
FIELDS = ('event_id', 'source_id', 'source_file', 'timestamp_s', 'direction', 'origin_case_id')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def byte_range(header, size):
    if not header:
        return 0, size - 1
    match = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
    if not match or not any(match.groups()) or size == 0:
        raise ValueError('Invalid byte range')
    a, b = match.groups()
    if not a:
        count = int(b)
        if count < 1:
            raise ValueError('Invalid byte range')
        return max(0, size - count), size - 1
    start = int(a)
    end = min(int(b), size - 1) if b else size - 1
    if start >= size or start > end:
        raise ValueError('Unsatisfiable byte range')
    return start, end


class AuditData:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        self.manifest_path = self.root / 'manifest.json'
        self.events_path = self.root / 'events.csv'
        self.cuts_path = self.root / 'proposed_cuts.json'
        self.flags_path = self.root / 'flags.json'
        self.checked_path = self.root / 'flags_checked.json'
        for path in (self.manifest_path, self.events_path, self.cuts_path):
            if not path.is_file() or not path.resolve().is_relative_to(self.root):
                raise ValueError(f'Missing or unsafe audit input: {path.name}')
        self.manifest = json.loads(self.manifest_path.read_text())
        cuts = json.loads(self.cuts_path.read_text())
        if self.manifest.get('schema_version') != 1 or cuts.get('schema_version') != 1:
            raise ValueError('Unsupported audit manifest schema')
        self.recordings = {}
        for item in self.manifest['recordings']:
            sid = item['source_id']
            video = Path(item['video']).resolve(strict=True)
            if sid in self.recordings or not video.is_file() or item.get('offset_s') != 0:
                raise ValueError(f'Invalid full-recording entry: {sid}')
            duration = float(item['duration_s'])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f'Invalid duration: {sid}')
            self.recordings[sid] = {**item, 'video_path': video, 'duration_s': duration}
        self.cuts = cuts
        self.flags = json.loads(self.flags_path.read_text())['flags'] if self.flags_path.is_file() else {}
        self.lock_path = self.root / '.audit-selector.lock'
        self.expected_hash = digest(self.events_path)
        self._validate_events(self._read_events())

    def _read_events(self):
        with self.events_path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError(f'events.csv header must be: {",".join(FIELDS)}')
            return list(reader)

    def _validate_events(self, rows):
        seen = set()
        for row in rows:
            eid, sid = row['event_id'], row['source_id']
            if not eid or eid in seen or sid not in self.recordings:
                raise ValueError('Invalid or duplicate event identity')
            seen.add(eid)
            rec = self.recordings[sid]
            if row['source_file'] != rec['source_file']:
                raise ValueError(f'Event source mismatch: {eid}')
            self._valid_event(row, rec)

    @staticmethod
    def _valid_event(row, rec):
        t = float(row['timestamp_s'])
        if not math.isfinite(t) or t < 0 or t >= rec['duration_s'] or row['direction'] not in ('IN', 'OUT'):
            raise ValueError(f'Invalid event value: {row.get("event_id", "new event")}')

    def payload(self):
        lock = self.lock_path.open('a+b')
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
            actual = digest(self.events_path)
            if actual != self.expected_hash:
                raise FileExistsError('Audit events changed on disk; restart the selector to reload')
            rows = self._read_events()
            if digest(self.events_path) != actual:
                raise FileExistsError('Audit events changed while reading; reload the selector')
            return {'manifest': self.manifest, 'events': rows, 'proposed_cuts': self.cuts,
                    'events_sha256': actual, 'flags': self.flags, 'checked': sorted(self._read_checked())}
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def _read_checked(self):
        return set(json.loads(self.checked_path.read_text())) if self.checked_path.is_file() else set()

    def set_checked(self, event_id, checked):
        if event_id not in self.flags or not isinstance(checked, bool):
            raise ValueError('Unknown flagged event')
        lock = self.lock_path.open('a+b')
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            done = self._read_checked()
            done = done | {event_id} if checked else done - {event_id}
            fd, name = tempfile.mkstemp(prefix='.checked-', suffix='.json', dir=self.root)
            try:
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    json.dump(sorted(done), f, indent=2)
                os.replace(name, self.checked_path)
            finally:
                if os.path.exists(name):
                    os.unlink(name)
            return sorted(done)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def save(self, expected_hash, rows):
        if not isinstance(rows, list) or len(rows) > 100000:
            raise ValueError('Invalid events payload')
        self._validate_events(rows)
        lock = self.lock_path.open('a+b')
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if digest(self.events_path) != expected_hash or expected_hash != self.expected_hash:
                raise FileExistsError('Audit events changed on disk; reload before saving')
            timestamp = datetime.now().astimezone().strftime('%Y-%m-%d_%H%M%S_%f')
            suffix = 0
            while True:
                backup = self.root / f'events_{timestamp}_{suffix}.csv'
                try:
                    target = backup.open('xb')
                    break
                except FileExistsError:
                    suffix += 1
            with target as stream:
                with self.events_path.open('rb') as source:
                    for block in iter(lambda: source.read(1024 * 1024), b''):
                        stream.write(block)
                stream.flush()
                os.fsync(stream.fileno())
            backup.chmod(0o600)
            fd, name = tempfile.mkstemp(prefix='.events-', suffix='.csv', dir=self.root)
            try:
                with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
                    writer.writeheader()
                    writer.writerows([{key: row[key] for key in FIELDS} for row in rows])
                    f.flush()
                    os.fsync(f.fileno())
                os.chmod(name, 0o600)
                os.replace(name, self.events_path)
            finally:
                if os.path.exists(name):
                    os.unlink(name)
            self.expected_hash = digest(self.events_path)
            return self.expected_hash
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()


def make_handler(data):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, status, obj):
            raw = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

        def _local(self):
            port = self.server.server_port
            return self.headers.get('Host', '') in {f'127.0.0.1:{port}', f'localhost:{port}'}

        def _same_origin(self):
            return self.headers.get('Origin') == f"http://{self.headers.get('Host', '')}"

        def do_GET(self):
            if not self._local():
                return self._json(403, {'error': 'Local requests only'})
            route = urlsplit(self.path).path
            if route == '/api/data':
                try:
                    return self._json(200, data.payload())
                except FileExistsError as exc:
                    return self._json(409, {'error': str(exc)})
            if route.startswith('/video/'):
                sid = route[len('/video/'):]
                rec = data.recordings.get(sid)
                if rec is None:
                    return self._json(404, {'error': 'Unknown recording'})
                path = rec['video_path']
                size = path.stat().st_size
                try:
                    start, end = byte_range(self.headers.get('Range'), size)
                except ValueError:
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.end_headers()
                    return
                length = end - start + 1
                try:
                    self.send_response(206 if self.headers.get('Range') else 200)
                    self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
                    self.send_header('Accept-Ranges', 'bytes')
                    self.send_header('Content-Length', str(length))
                    if self.headers.get('Range'):
                        self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
                    self.end_headers()
                except (BrokenPipeError, ConnectionResetError):
                    return
                with path.open('rb') as stream:
                    stream.seek(start)
                    remaining = length
                    try:
                        while remaining:
                            block = stream.read(min(1024 * 1024, remaining))
                            if not block:
                                break
                            self.wfile.write(block)
                            remaining -= len(block)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                return
            name = {'/':'index.html', '/app.js':'app.js', '/style.css':'style.css'}.get(route)
            if name:
                raw = (HERE / name).read_bytes()
                self.send_response(200)
                self.send_header('Content-Type', mimetypes.guess_type(name)[0] + '; charset=utf-8')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._json(404, {'error':'Not found'})

        def do_POST(self):
            route = urlsplit(self.path).path
            if not self._local() or not self._same_origin() or route not in ('/api/save', '/api/checked'):
                return self._json(403, {'error':'Local save endpoint only'})
            try:
                if self.headers.get_content_type() != 'application/json':
                    raise ValueError('Content-Type must be application/json')
                length = int(self.headers.get('Content-Length', '0'))
                if length < 2 or length > 20_000_000:
                    raise ValueError('Invalid request size')
                payload = json.loads(self.rfile.read(length))
                if route == '/api/checked':
                    if set(payload) != {'event_id', 'checked'}:
                        raise ValueError('Invalid check fields')
                    return self._json(200, {'checked': data.set_checked(payload['event_id'], payload['checked'])})
                if set(payload) != {'events_sha256', 'events'}:
                    raise ValueError('Invalid save fields')
                sha = data.save(payload['events_sha256'], payload['events'])
                self._json(200, {'events_sha256':sha})
            except FileExistsError as exc:
                self._json(409, {'error':str(exc)})
            except Exception as exc:
                self._json(400, {'error':str(exc)})

        def log_message(self, *_):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8768)
    args = parser.parse_args()
    data = AuditData(args.data_root)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(data))
    print(f'D01 audit selector: http://127.0.0.1:{args.port}/')
    server.serve_forever()

if __name__ == '__main__':
    main()
