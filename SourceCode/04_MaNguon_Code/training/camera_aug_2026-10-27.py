"""Camera-condition augmentations for detector training (our extension, owner-locked 27 Oct 2026).

Ultralytics 8.4.124 has no greyscale, low-resolution, blur, JPEG or lens option (its
albumentations hook is not installed), so this module adds one transform to the training
pipeline. It runs after Ultralytics' mosaic/perspective/HSV/flip steps and before Format, on
the final training image, so a 4x low-res step matches UCSD's 238 -> 960 upscale. Validation
images are never touched. Each step is drawn independently, so a UCSD-like image can be grey,
low-res and compressed at once; with the locked probabilities about 62% of images stay clean.
The values were chosen knowing UCSD and Grand Central are greyscale and low resolution and the
CCTV lenses bend slightly (no test results seen); the thesis discloses this.
"""
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np

KEYS = {"lens": {"p", "k_max"}, "grey": {"p"}, "lowres": {"p", "factor_min", "factor_max"},
        "blur": {"p", "sigma_min", "sigma_max"}, "jpeg": {"p", "quality_min", "quality_max"}}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(config):
    if set(config) != set(KEYS) | {"min_box_px", "min_area_kept"}:
        raise ValueError(f"Camera augmentation config needs exactly {sorted(KEYS)} plus min_box_px, min_area_kept")
    for name, keys in KEYS.items():
        if set(config[name]) != keys or not 0 <= config[name]["p"] <= 1:
            raise ValueError(f"{name} needs {sorted(keys)} with 0 <= p <= 1")
    return config


class CameraAug:
    """Lens bend, greyscale, low resolution, blur and JPEG, in capture order."""

    def __init__(self, config):
        self.c = validate(config)

    def __call__(self, labels):
        img = np.ascontiguousarray(labels["img"])
        c = self.c
        if random.random() < c["lens"]["p"]:
            img, labels = self.lens(img, labels, random.uniform(0.0, c["lens"]["k_max"]))
        if random.random() < c["grey"]["p"]:
            # Grey copied to 3 channels, the same as greyscale video is decoded at inference.
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        if random.random() < c["lowres"]["p"]:
            h, w = img.shape[:2]
            f = random.uniform(c["lowres"]["factor_min"], c["lowres"]["factor_max"])
            small = cv2.resize(img, (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA)
            img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        if random.random() < c["blur"]["p"]:
            img = cv2.GaussianBlur(img, (0, 0), random.uniform(c["blur"]["sigma_min"], c["blur"]["sigma_max"]))
        if random.random() < c["jpeg"]["p"]:
            quality = random.randint(c["jpeg"]["quality_min"], c["jpeg"]["quality_max"])
            img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)
        labels["img"] = img
        return labels

    def lens(self, img, labels, k):
        """Barrel bend of strength k, zoomed by 1 + k so no empty corners remain."""
        h, w = img.shape[:2]
        cx, cy, radius, zoom = w / 2, h / 2, np.hypot(w / 2, h / 2), 1 + k
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ux, uy = (xx - cx) / (radius * zoom), (yy - cy) / (radius * zoom)
        bend = 1 + k * (ux ** 2 + uy ** 2)
        img = cv2.remap(img, (ux * bend * radius + cx).astype(np.float32), (uy * bend * radius + cy).astype(np.float32),
                        cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        instances = labels["instances"]
        if len(instances):
            instances.convert_bbox("xyxy")
            instances.denormalize(w, h)
            boxes = instances.bboxes
            # Edges of a box curve under the bend, so refit around points along each edge, not 4 corners.
            t = np.linspace(0, 1, 12)
            moved = []
            for x1, y1, x2, y2 in boxes:
                pts = np.concatenate([np.c_[x1 + (x2 - x1) * t, np.full(12, y1)], np.c_[x1 + (x2 - x1) * t, np.full(12, y2)],
                                      np.c_[np.full(12, x1), y1 + (y2 - y1) * t], np.c_[np.full(12, x2), y1 + (y2 - y1) * t]])
                s = (pts - [cx, cy]) / radius
                rs = np.hypot(s[:, 0], s[:, 1])
                r = rs.copy()
                for _ in range(10):  # invert rs = r (1 + k r^2)
                    r = rs / (1 + k * r ** 2)
                scale = np.where(rs > 0, r / np.maximum(rs, 1e-12), 1.0)
                p = s * scale[:, None] * zoom * radius + [cx, cy]
                moved.append([*p.min(0), *p.max(0)])
            moved = np.array(moved, dtype=np.float32).reshape(-1, 4)
            clipped = moved.copy()
            clipped[:, [0, 2]] = clipped[:, [0, 2]].clip(0, w)
            clipped[:, [1, 3]] = clipped[:, [1, 3]].clip(0, h)
            bw, bh = clipped[:, 2] - clipped[:, 0], clipped[:, 3] - clipped[:, 1]
            full = (moved[:, 2] - moved[:, 0]) * (moved[:, 3] - moved[:, 1])
            # Same survival rule as Ultralytics' box_candidates: > min_box_px and >= 10% of the area kept.
            keep = (bw > self.c["min_box_px"]) & (bh > self.c["min_box_px"]) & (bw * bh >= self.c["min_area_kept"] * np.maximum(full, 1e-9))
            instances.update(clipped)
            labels["instances"] = instances[keep]
            labels["cls"] = labels["cls"][keep]
        return img, labels


_installed = None


def install(config):
    """Insert CameraAug into every augmented YOLODataset pipeline, including the close_mosaic rebuild."""
    global _installed
    from ultralytics.data.dataset import YOLODataset
    validate(config)
    if _installed is not None:
        if _installed != config:
            raise RuntimeError("A different camera augmentation is already installed")
        return
    original = YOLODataset.build_transforms

    def build_transforms(self, hyp=None):
        transforms = original(self, hyp)
        if self.augment:  # training only; the last step is Format
            transforms.insert(len(transforms.transforms) - 1, CameraAug(config))
        return transforms

    YOLODataset.build_transforms = build_transforms
    _installed = dict(config)


def load(path):
    """Read, validate and install a config file; return the record kept in run.json."""
    path = Path(path).resolve(strict=True)
    config = json.loads(path.read_text())
    install(config)
    return {"config": config, "config_file": path.name, "config_sha256": sha256(path),
            "code_sha256": sha256(__file__),
            "placement": "after Ultralytics mosaic/perspective/HSV/flips, before Format; training images only",
            "label": "our extension, chosen knowing the greyscale/low-resolution test sets (DEC-065)"}
