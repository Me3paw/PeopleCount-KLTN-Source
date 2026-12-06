"""Local annotation proposals only; no training, counting, or ground-truth acceptance."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.parse import quote


FPS = 10
SIZE = 640
CHUNK_FRAMES = 600
ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "03_DuLieu/weights/annotation_helper/rtdetr-l.pt"
STOP = False


def atomic_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def identity(path: Path) -> list:
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def connect(run: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(run / "queue.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=60000")
    return conn


def probe(path: Path) -> dict:
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate:format=duration,start_time", "-of", "json", str(path)
    ], capture_output=True, text=True, check=True, timeout=60)
    data = json.loads(result.stdout)
    width, height = (int(data["streams"][0][key]) for key in ("width", "height"))
    duration = float(data["format"]["duration"])
    if width <= 0 or height <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid source dimensions or duration")
    return dict(width=width, height=height, duration=duration,
                original_fps=data["streams"][0]["r_frame_rate"],
                original_start_pts=float(data["format"].get("start_time", 0)))


def prepare(source_root: Path, run: Path, limit_seconds: float | None = None) -> None:
    if run.exists():
        raise FileExistsError(f"Preserving existing run: {run}")
    paths = sorted(p for p in source_root.glob("*.mp4") if p.name.startswith(("D01_", "D02_")))
    if not paths or not WEIGHTS.is_file():
        raise ValueError("Source videos or RT-DETR-L weights missing")
    run.mkdir(parents=True, mode=0o700)
    (run / "chunks").mkdir()
    (run / "proposals").mkdir()
    (run / "logs").mkdir()
    (run / "config/Ultralytics").mkdir(parents=True)
    recordings = []
    if limit_seconds is not None:
        paths = [p for p in paths if p.name.startswith("D01_")][:1]
    for i, path in enumerate(paths):
        before = identity(path)
        info = probe(path)
        sha = digest(path)
        if before != identity(path):
            raise ValueError(f"Source changed during preparation: {path.name}")
        duration = min(info["duration"], limit_seconds) if limit_seconds is not None else info["duration"]
        recordings.append(dict(id=f"source_{i:03d}", filename=path.name,
                               camera="C01" if path.name.startswith("D01_") else "C02",
                               identity=before, sha256=sha, **info,
                               scan_duration=duration, frames=math.ceil(duration * FPS - 1e-6)))
        print(f"Prepared {i + 1}/{len(paths)}: {path.name}", flush=True)
    chunk_frames = 100 if limit_seconds is not None else CHUNK_FRAMES
    config = dict(schema_version=1, purpose="unverified annotation proposals only", fps=FPS,
                  image_size=SIZE, confidence=0.1, classes=[0], chunk_frames=chunk_frames,
                  script_sha256=digest(Path(__file__)),
                  packages={name: importlib.metadata.version(name) for name in
                            ("ultralytics", "torch", "numpy", "opencv-python", "lap", "scipy")},
                  weights=str(WEIGHTS), weights_sha256=digest(WEIGHTS),
                  tracker=dict(tracker_type="botsort", track_high_thresh=0.25,
                               track_low_thresh=0.1, new_track_thresh=0.25, track_buffer=30,
                               match_thresh=0.8, fuse_score=True, gmc_method="none",
                               proximity_thresh=0.5, appearance_thresh=0.8,
                               with_reid=False, model="auto"),
                  counting_geometry=None, event_labels_generated=False,
                  recording_order="Camera 1 first; identical annotation settings on Camera 2",
                  preprocessing="FFmpeg accurate input seek; fps=10:start_time=0; bilinear stretch to 640 square",
                  recordings=recordings)
    atomic_json(run / "manifest.json", config)
    conn = connect(run)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE jobs (
        id INTEGER PRIMARY KEY, source_id TEXT, first_frame INTEGER, expected_frames INTEGER,
        state TEXT DEFAULT 'pending', worker TEXT, frames_done INTEGER DEFAULT 0,
        updated REAL, seconds REAL, sha256 TEXT, actual_frames INTEGER, error TEXT)""")
    for record in recordings:
        for start in range(0, record["frames"], chunk_frames):
            conn.execute("INSERT INTO jobs(source_id,first_frame,expected_frames) VALUES(?,?,?)",
                         (record["id"], start, min(chunk_frames, record["frames"] - start)))
    conn.commit()
    conn.close()
    atomic_json(run / "status.json", dict(state="prepared", created=time.time(), sources=len(recordings)))


def libraries(run: Path, threads: int):
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", WANDB_MODE="disabled",
                      YOLO_CONFIG_DIR=str(run / "config"), OMP_NUM_THREADS=str(threads),
                      MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
    import cv2
    import numpy as np
    import torch
    from ultralytics import RTDETR, settings
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.bot_sort import BOTSORT
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    settings.update({key: False for key in (
        "sync", "wandb", "clearml", "comet", "dvc", "mlflow", "neptune", "raytune", "tensorboard")})
    return np, torch, RTDETR, Boxes, BOTSORT


def claim(conn: sqlite3.Connection, worker: str):
    conn.execute("BEGIN IMMEDIATE")
    row = conn.execute("SELECT * FROM jobs WHERE state='pending' ORDER BY id LIMIT 1").fetchone()
    if row:
        conn.execute("UPDATE jobs SET state='working',worker=?,updated=?,frames_done=0,error=NULL WHERE id=?",
                     (worker, time.time(), row["id"]))
    conn.commit()
    return row


def read_exact(stream, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        part = stream.read(size - len(data))
        if not part:
            break
        data.extend(part)
    if data and len(data) != size:
        raise ValueError("Partial decoded frame")
    return bytes(data)


def decoded(record: dict, first: int, count: int, error_path: Path):
    source = Path(record["identity"][0])
    if identity(source) != record["identity"]:
        raise ValueError("Source size or modification time changed")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-ss", f"{first / FPS:.6f}",
           "-i", str(source), "-an", "-sn", "-dn", "-map", "0:v:0", "-vf",
           f"fps={FPS}:start_time=0,scale={SIZE}:{SIZE}:flags=bilinear", "-frames:v", str(count),
           "-threads", "2", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    with error_path.open("wb") as errors:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors)
        try:
            while True:
                data = read_exact(proc.stdout, SIZE * SIZE * 3)
                if not data:
                    break
                yield data
            if proc.wait(timeout=30):
                raise RuntimeError(f"FFmpeg decode failed; see {error_path}")
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    if identity(source) != record["identity"]:
        raise ValueError("Source changed during decoding")


def validate_detections(rows, width: int, height: int) -> None:
    import numpy as np
    if rows.ndim != 2 or rows.shape[1] != 6 or not np.isfinite(rows).all():
        raise ValueError("Invalid detections")
    if len(rows) and (np.any(rows[:, 0:2] < 0) or np.any(rows[:, 2] > width)
                      or np.any(rows[:, 3] > height) or np.any(rows[:, 2] <= rows[:, 0])
                      or np.any(rows[:, 3] <= rows[:, 1]) or np.any(rows[:, 4] < 0)
                      or np.any(rows[:, 4] > 1) or np.any(rows[:, 5] != 0)):
        raise ValueError("Detection coordinates, confidence or person class invalid")


def worker(run: Path, device: str) -> None:
    global STOP
    name = "gpu" if device == "0" else "cpu"
    lock = (run / f"{name}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    threads, batch, precision = (4, 4, 16) if device == "0" else (8, 1, 32)
    np, torch, RTDETR, _, _ = libraries(run, threads)
    config = json.loads((run / "manifest.json").read_text())
    if config["script_sha256"] != digest(Path(__file__)):
        raise ValueError("Worker script changed after manifest preparation")
    if digest(Path(config["weights"])) != config["weights_sha256"]:
        raise ValueError("Annotation weights changed")
    model = RTDETR(config["weights"])
    records = {r["id"]: r for r in config["recordings"]}
    conn = connect(run)
    model.predict([np.zeros((SIZE, SIZE, 3), np.uint8)] * batch, device=device,
                  quantize=precision, imgsz=SIZE, conf=config["confidence"], classes=[0],
                  verbose=False, save=False)
    atomic_json(run / f"{name}_runtime.json", dict(pid=os.getpid(), device=str(model.predictor.device),
                torch=torch.__version__, threads=threads, batch=batch, precision=precision))
    while not STOP:
        job = claim(conn, name)
        if job is None:
            break
        record = records[job["source_id"]]
        out = run / "chunks" / f"{job['id']:06d}.npz"
        started = time.monotonic()
        try:
            counts, rows, buffer = [], [], []
            error_path = run / "logs" / f"decode_{name}.log"
            def infer():
                results = model.predict(buffer, device=device, quantize=precision, imgsz=SIZE,
                                        conf=config["confidence"], classes=[0], verbose=False, save=False)
                for result in results:
                    boxes = result.boxes.cpu().numpy().data.copy()
                    boxes[:, [0, 2]] *= record["width"] / SIZE
                    boxes[:, [1, 3]] *= record["height"] / SIZE
                    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, record["width"])
                    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, record["height"])
                    boxes = boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]
                    validate_detections(boxes, record["width"], record["height"])
                    counts.append(len(boxes))
                    rows.append(boxes.astype(np.float32))
                buffer.clear()
            frames = decoded(record, job["first_frame"], job["expected_frames"], error_path)
            try:
                last_update = time.monotonic()
                for data in frames:
                    if STOP:
                        raise InterruptedError("Worker stop requested")
                    buffer.append(np.frombuffer(data, np.uint8).reshape(SIZE, SIZE, 3))
                    if len(buffer) == batch:
                        infer()
                    if time.monotonic() - last_update >= 10:
                        conn.execute("UPDATE jobs SET frames_done=?,updated=? WHERE id=?",
                                     (len(counts), time.time(), job["id"]))
                        conn.commit()
                        last_update = time.monotonic()
                if buffer:
                    infer()
            finally:
                frames.close()
            missing = job["expected_frames"] - len(counts)
            is_last = job["first_frame"] + job["expected_frames"] == record["frames"]
            if missing < 0 or (missing and (not is_last or missing > 2)) or not counts:
                raise ValueError(f"Decoded {len(counts)} frames; expected {job['expected_frames']}")
            temp = out.with_suffix(".partial.npz")
            np.savez_compressed(temp, counts=np.array(counts, np.int32),
                                boxes=np.concatenate(rows, axis=0), first_frame=job["first_frame"],
                                fps=FPS, original_width=record["width"], original_height=record["height"])
            temp.replace(out)
            elapsed = time.monotonic() - started
            conn.execute("UPDATE jobs SET state='done',frames_done=?,actual_frames=?,seconds=?,sha256=?,updated=? WHERE id=?",
                         (len(counts), len(counts), elapsed, digest(out), time.time(), job["id"]))
            conn.commit()
            print(f"{name} completed job {job['id']}: {record['filename']} "
                  f"@{job['first_frame'] / FPS:.1f}s, {len(counts) / elapsed:.1f} fps", flush=True)
        except BaseException as exc:
            conn.execute("UPDATE jobs SET state=?,error=?,updated=? WHERE id=?",
                         ("pending" if isinstance(exc, InterruptedError) else "failed", str(exc), time.time(), job["id"]))
            conn.commit()
            raise
    conn.close()


def track_source(run: Path, config: dict, record: dict, conn, np, Boxes, BOTSORT) -> None:
    source_id = record["id"]
    out = run / "proposals" / f"{source_id}.sqlite"
    if out.exists():
        return
    jobs = conn.execute("SELECT * FROM jobs WHERE source_id=? ORDER BY first_frame", (source_id,)).fetchall()
    if not jobs or any(job["state"] != "done" for job in jobs):
        return
    tracker = BOTSORT(SimpleNamespace(**config["tracker"]))
    tracker.reset()
    partial = out.with_suffix(".partial.sqlite")
    if partial.exists():
        partial.unlink()
    dest = sqlite3.connect(partial)
    dest.execute("CREATE TABLE tracks(frame INTEGER,track_id INTEGER,x1 REAL,y1 REAL,x2 REAL,y2 REAL,confidence REAL)")
    dest.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
    metadata = dict(annotation_state="unverified_proposal", visibility="not inferred; human review required",
                    ignored="not inferred; human review required", source=record, fps=FPS,
                    tracker=config["tracker"], source_manifest_sha256=digest(run / "manifest.json"))
    dest.executemany("INSERT INTO metadata VALUES(?,?)", [(k, json.dumps(v)) for k, v in metadata.items()])
    activity_path = run / "proposals" / f"{source_id}_activity.csv"
    activity_temp = activity_path.with_suffix(".partial.csv")
    previous, source_frames, track_rows = {}, 0, 0
    activity = {}
    for job in jobs:
        if STOP:
            raise InterruptedError("Tracking stop requested")
        path = run / "chunks" / f"{job['id']:06d}.npz"
        if digest(path) != job["sha256"]:
            raise ValueError("Detection cache checksum mismatch")
        with np.load(path, allow_pickle=False) as cache:
            counts, boxes = cache["counts"], cache["boxes"]
            if int(cache["first_frame"]) != job["first_frame"] or len(counts) != job["actual_frames"] or int(counts.sum()) != len(boxes):
                raise ValueError("Detection cache frame mapping mismatch")
            cursor = 0
            for local_frame, count in enumerate(counts):
                frame = job["first_frame"] + local_frame
                detections = boxes[cursor:cursor + count]
                cursor += count
                validate_detections(detections, record["width"], record["height"])
                tracked = tracker.update(Boxes(detections, (record["height"], record["width"])))
                values = []
                movement = 0.0
                for track in tracked:
                    x1, y1, x2, y2, tid, confidence = map(float, track[:6])
                    x1, x2 = max(0, x1), min(record["width"], x2)
                    y1, y2 = max(0, y1), min(record["height"], y2)
                    if x2 <= x1 or y2 <= y1 or not all(map(math.isfinite, (x1, y1, x2, y2, confidence))):
                        raise ValueError("Invalid tracked proposal")
                    tid = int(tid)
                    values.append((frame, tid, x1, y1, x2, y2, confidence))
                    point = ((x1 + x2) / 2, (y1 + y2) / 2)
                    old = previous.get(tid)
                    if old and old[0] == frame - 1:
                        movement += math.hypot(point[0] - old[1][0], point[1] - old[1][1]) / math.hypot(record["width"], record["height"])
                    previous[tid] = (frame, point)
                previous = {tid: value for tid, value in previous.items() if value[0] >= frame - 30}
                dest.executemany("INSERT INTO tracks VALUES(?,?,?,?,?,?,?)", values)
                track_rows += len(values)
                second = frame // FPS
                item = activity.setdefault(second, [0, 0, 0, 0.0])
                item[0] += 1
                item[1] += len(values)
                item[2] = max(item[2], len(values))
                item[3] += movement
                source_frames += 1
        dest.commit()
    dest.execute("CREATE INDEX tracks_frame ON tracks(frame)")
    dest.execute("CREATE INDEX tracks_id_frame ON tracks(track_id,frame)")
    dest.execute("INSERT INTO metadata VALUES('processed_frames',?)", (str(source_frames),))
    dest.commit()
    if dest.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise ValueError("Proposal database integrity failed")
    dest.close()
    with activity_temp.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["elapsed_s", "mean_proposed_people", "max_proposed_people", "normalized_motion", "preview_url"])
        for second, (n, total, maximum, movement) in sorted(activity.items()):
            writer.writerow([second, round(total / n, 3), maximum, round(movement / n, 6),
                             f"http://localhost:8765/?source={quote(record['filename'])}&time={second}"])
    activity_temp.replace(activity_path)
    partial.replace(out)
    atomic_json(out.with_suffix(".json"), dict(source_id=source_id, frames=source_frames, track_rows=track_rows,
                annotation_state="unverified_proposal", sqlite_sha256=digest(out),
                activity_sha256=digest(activity_path), complete=True))
    print(f"BoT-SORT proposals ready: {source_id}, {source_frames} frames, {track_rows} boxes", flush=True)


def summary(run: Path) -> dict:
    conn = connect(run)
    grouped = {row["state"]: dict(row) for row in conn.execute(
        "SELECT state,COUNT(*) jobs,SUM(expected_frames) planned_frames,SUM(frames_done) frames_done FROM jobs GROUP BY state")}
    rates = [dict(row) for row in conn.execute(
        "SELECT worker,SUM(actual_frames) frames,SUM(seconds) seconds FROM jobs WHERE state='done' GROUP BY worker")]
    failures = [dict(row) for row in conn.execute("SELECT id,worker,error FROM jobs WHERE state='failed'")]
    conn.close()
    return dict(states=grouped, workers=[dict(r, fps=round(r["frames"] / r["seconds"], 2)) for r in rates],
                proposals_ready=len(list((run / "proposals").glob("*.sqlite"))), failures=failures)


def run_all(run: Path) -> None:
    lock = (run / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in ("gpu", "cpu"):
        with (run / f"{name}.lock").open("a") as worker_lock:
            fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = json.loads((run / "manifest.json").read_text())
    if config["script_sha256"] != digest(Path(__file__)):
        raise ValueError("Coordinator script changed after manifest preparation")
    for record in config["recordings"]:
        if identity(Path(record["identity"][0])) != record["identity"]:
            raise ValueError("Source identity no longer matches prepared manifest")
    conn = connect(run)
    if conn.execute("SELECT COUNT(*) FROM jobs WHERE state='failed'").fetchone()[0]:
        raise ValueError("Failed jobs require investigation before resuming")
    conn.execute("UPDATE jobs SET state='pending',worker=NULL,frames_done=0 WHERE state='working'")
    conn.commit()
    np, _, _, Boxes, BOTSORT = libraries(run, 2)
    children, streams = [], []
    started = time.time()
    try:
        for name, device in (("gpu", "0"), ("cpu", "cpu")):
            stream = (run / "logs" / f"{name}.log").open("ab", buffering=0)
            streams.append(stream)
            children.append(subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                                               "worker", "--run", str(run), "--device", device],
                                              stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT))
        atomic_json(run / "processes.json", dict(coordinator=os.getpid(), workers=[c.pid for c in children]))
        while not STOP:
            for child in children:
                if child.poll() not in (None, 0):
                    raise RuntimeError(f"Annotation worker {child.pid} failed; see private logs")
            for record in config["recordings"]:
                track_source(run, config, record, conn, np, Boxes, BOTSORT)
            progress = summary(run)
            complete = progress["proposals_ready"] == len(config["recordings"])
            atomic_json(run / "status.json", dict(state="verifying_sources" if complete else "running",
                        started=started, updated=time.time(), **progress))
            if complete:
                for record in config["recordings"]:
                    path = Path(record["identity"][0])
                    if identity(path) != record["identity"] or digest(path) != record["sha256"]:
                        raise ValueError("Original source preservation check failed")
                atomic_json(run / "source_preservation.json", dict(verified=time.time(),
                            sha256_unchanged=len(config["recordings"]), identity_unchanged=True))
                atomic_json(run / "status.json", dict(state="complete", started=started,
                            updated=time.time(), **progress))
                print("All annotation proposals complete; original hashes unchanged; human review pending", flush=True)
                return
            if all(c.poll() == 0 for c in children):
                raise RuntimeError("Workers exited with incomplete proposals")
            time.sleep(2)
        raise InterruptedError("Coordinator stop requested")
    except BaseException as exc:
        atomic_json(run / "status.json", dict(state="stopped" if isinstance(exc, InterruptedError) else "failed",
                    started=started, updated=time.time(), error=str(exc), **summary(run)))
        raise
    finally:
        for child in children:
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for stream in streams:
            stream.close()
        conn.close()


def stop_requested(signum, frame):
    global STOP
    STOP = True


def main() -> None:
    os.umask(0o077)
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "worker", "status"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--device", choices=("0", "cpu"))
    parser.add_argument("--pilot-seconds", type=float)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.command == "prepare":
        if args.sources is None:
            parser.error("--sources is required for prepare")
        if args.pilot_seconds is not None and not (0 < args.pilot_seconds <= 60):
            parser.error("Pilot must be between zero and 60 seconds")
        prepare(args.sources.resolve(), run, args.pilot_seconds)
    elif args.command == "run":
        run_all(run)
    elif args.command == "worker":
        if args.device is None:
            parser.error("Worker device required")
        worker(run, args.device)
    else:
        print(json.dumps(summary(run), indent=2))


if __name__ == "__main__":
    main()
