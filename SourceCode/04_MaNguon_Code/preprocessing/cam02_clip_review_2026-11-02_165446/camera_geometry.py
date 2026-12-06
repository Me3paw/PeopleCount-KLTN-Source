"""Versioned, private camera-boundary drafts. Saving never starts annotation."""
from datetime import datetime
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import uuid


def validate_points(points):
    if not isinstance(points, list) or len(points) != 3:
        raise ValueError("Choose two line endpoints and one point inside the room.")
    clean = []
    for point in points:
        if not isinstance(point, list) or len(point) != 2 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1
                for v in point):
            raise ValueError("Drawing points must be inside the video image.")
        clean.append([float(v) for v in point])
    a, b, room = clean
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    if length < .005:
        raise ValueError("The line endpoints are too close together.")
    cross = (b[0] - a[0]) * (room[1] - a[1]) - (b[1] - a[1]) * (room[0] - a[0])
    if abs(cross) / length < .005:
        raise ValueError("Click farther inside the room, away from the line.")
    return clean, 1 if cross > 0 else -1


class GeometryStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock = threading.Lock()
        self.dimensions = {}

    def info(self, source):
        stat = source.stat()
        key = (str(source.resolve()), stat.st_size, stat.st_mtime_ns)
        if key not in self.dimensions:
            result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                     "stream=width,height", "-of", "json", str(source)],
                                    capture_output=True, text=True, check=True, timeout=30)
            stream = json.loads(result.stdout)["streams"][0]
            self.dimensions[key] = (int(stream["width"]), int(stream["height"]))
        return key, self.dimensions[key]

    def camera(self, source):
        match = re.match(r"D0([12])_", source.name)
        if not match:
            raise ValueError("Choose a D01 or D02 recording from the archive.")
        return "C0" + match[1]

    def read(self, source):
        camera = self.camera(source)
        _, (width, height) = self.info(source)
        path = self.root / f"{camera}.json"
        saved = json.loads(path.read_text()) if path.exists() else None
        if saved and (saved["width"], saved["height"]) != (width, height):
            raise ValueError("This camera's saved line uses a different resolution. Review its camera configuration first.")
        return dict(camera=camera, width=width, height=height, geometry=saved)

    def save(self, source, payload):
        if not isinstance(payload, dict):
            raise ValueError("Invalid line drawing.")
        points, sign = validate_points(payload.get("points"))
        timestamp = payload.get("source_time_s")
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("Invalid reference frame time.")
        with self.lock:
            current = self.read(source)
            previous = current["geometry"]
            if payload.get("expected_revision") != (previous["revision"] if previous else None):
                raise FileExistsError("The saved line changed in another tab. Reload before saving.")
            identity, _ = self.info(source)
            revision = uuid.uuid4().hex
            value = dict(schema_version=1, camera=current["camera"], revision=revision,
                         status="human_adjusted_pending_manual_review_lock", width=current["width"], height=current["height"],
                         points=points, line_normalized=points[:2], room_point_normalized=points[2], in_side_sign=sign,
                         line_pixels=[[round(x * current["width"], 3), round(y * current["height"], 3)] for x, y in points[:2]],
                         reference_point="bbox_counting_point", finite_segment=True, roi=None,
                         event_rule="OUT side to room side is IN; room side to OUT side is OUT; overlap/disappearance alone is no event",
                         source_identity=list(identity), source_time_s=float(timestamp), saved_at=datetime.now().astimezone().isoformat())
            content = json.dumps(value, indent=2) + "\n"
            archive = self.root / f"{current['camera']}_{datetime.now():%Y-%m-%d_%H%M%S}_{revision[:8]}.json"
            with archive.open("x") as handle:
                handle.write(content)
            archive.chmod(0o600)
            with tempfile.NamedTemporaryFile(mode="w", dir=self.root, suffix=".partial", delete=False) as handle:
                handle.write(content)
                temp = Path(handle.name)
            temp.replace(self.root / f"{current['camera']}.json")
            return value
