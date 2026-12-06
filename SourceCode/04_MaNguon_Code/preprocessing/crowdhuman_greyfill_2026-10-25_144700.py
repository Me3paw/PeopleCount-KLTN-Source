"""Build the DEC-047 grey-filled CrowdHuman YOLO dataset.

Ignore regions (tag `mask`, and the visible box of persons flagged extra.ignore=1) are painted
value 114, except pixels inside a kept person's visible box, then removed from the labels.
Kept persons are labelled with their full box (fbox, DEC-022) clipped to the image. Originals
are never modified; unpainted images are hard-linked. training_ready stays false until the
owner accepts the visual spot-check.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "03_DuLieu/public/processed/crowdhuman"
GREY = 114
POLICY = ("DEC-047: grey-fill (114) each mask rectangle and each ignore-flagged person's visible box, "
          "clipped to the image, except pixels inside kept persons' visible boxes; drop those boxes "
          "from labels; kept persons use clipped fbox; same treatment for train and val")


def clip(box, width, height):
    x, y, w, h = box
    x1, y1 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    x2, y2 = min(width, int(np.ceil(x + w))), min(height, int(np.ceil(y + h)))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def split_boxes(record):
    kept, ignored = [], []
    for box in record["gtboxes"]:
        if box["tag"] == "mask":
            ignored.append(box["fbox"])
        elif box.get("extra", {}).get("ignore") == 1:
            # The visible box only: the full box covers neighbours hidden behind this person.
            ignored.append(box["vbox"])
        else:
            kept.append(box)
    return kept, ignored


def process(task):
    split, line, out = task
    record = json.loads(line)
    src = SOURCE / "images" / split / f"{record['ID']}.jpg"
    dst = out / "images" / split / src.name
    image = Image.open(src)
    image.load()
    width, height = image.size
    kept, ignored = split_boxes(record)
    paint = np.zeros((height, width), bool)
    clipped_regions = 0
    for box in ignored:
        x1, y1, x2, y2 = rect = clip(box, width, height) or (0, 0, 0, 0)
        clipped_regions += rect != (int(box[0]), int(box[1]), int(box[0] + box[2]), int(box[1] + box[3]))
        paint[y1:y2, x1:x2] = True
    for box in kept:
        rect = clip(box["vbox"], width, height)
        if rect:
            x1, y1, x2, y2 = rect
            paint[y1:y2, x1:x2] = False
    painted = int(paint.sum())
    if painted:
        pixels = np.asarray(image.convert("RGB")).copy()
        pixels[paint] = GREY
        Image.fromarray(pixels).save(dst, quality=95)
    else:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    labels = []
    for box in kept:
        rect = clip(box["fbox"], width, height)
        if rect:
            x1, y1, x2, y2 = rect
            labels.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                          f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    (out / "labels" / split / f"{record['ID']}.txt").write_text("\n".join(labels) + ("\n" if labels else ""))
    return {"split": split, "id": record["ID"], "painted_pixels": painted, "pixels": width * height,
            "ignore_regions": len(ignored), "clipped_regions": clipped_regions, "kept": len(kept),
            "labels": len(labels)}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def spotcheck(out, results, count):
    painted = sorted((r for r in results if r["split"] == "train" and r["painted_pixels"]), key=lambda r: r["id"])
    sample = random.Random(42).sample(painted, min(count, len(painted)))
    records = {}
    for line in (SOURCE / "annotations/annotation_train.odgt").read_text().splitlines():
        record = json.loads(line)
        records[record["ID"]] = record
    (out / "spotcheck").mkdir()
    for index, item in enumerate(sample):
        record = records[item["id"]]
        original = Image.open(SOURCE / "images/train" / f"{item['id']}.jpg").convert("RGB")
        result = Image.open(out / "images/train" / f"{item['id']}.jpg").convert("RGB")
        width, height = original.size
        kept, ignored = split_boxes(record)
        draw = ImageDraw.Draw(result)
        for box in ignored:
            rect = clip(box, width, height)
            if rect:
                draw.rectangle(rect, outline=(255, 0, 0), width=2)
        for box in kept:
            for key, colour, thickness in (("fbox", (0, 255, 0), 2), ("vbox", (0, 128, 255), 1)):
                rect = clip(box[key], width, height)
                if rect:
                    draw.rectangle(rect, outline=colour, width=thickness)
        pair = Image.new("RGB", (width * 2, height))
        pair.paste(original, (0, 0))
        pair.paste(result, (width, 0))
        pair.thumbnail((2400, 1200))
        pair.save(out / "spotcheck" / f"{index:02d}_{item['id'].replace(',', '_')}.jpg", quality=90)
    return [r["id"] for r in sample]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Process only the first N images per split (test runs)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--spotcheck", type=int, default=20)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True)  # refuses to overwrite an existing build
    tasks = []
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        lines = (SOURCE / f"annotations/annotation_{split}.odgt").read_text().splitlines()
        tasks += [(split, line, out) for line in lines[:args.limit]]
    with Pool(args.workers) as pool:
        results = pool.map(process, tasks, chunksize=32)
    yaml_path = out / "data.yaml"
    yaml_path.write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")
    summary = {}
    for split in ("train", "val"):
        rows = [r for r in results if r["split"] == split]
        summary[split] = {
            "images": len(rows),
            "painted_images": sum(1 for r in rows if r["painted_pixels"]),
            "painted_pixel_fraction": round(sum(r["painted_pixels"] for r in rows) / sum(r["pixels"] for r in rows), 6),
            "ignore_regions": sum(r["ignore_regions"] for r in rows),
            "ignore_regions_clipped_to_image": sum(r["clipped_regions"] for r in rows),
            "kept_persons": sum(r["kept"] for r in rows),
            "labels_written": sum(r["labels"] for r in rows),
        }
    sample = spotcheck(out, results, args.spotcheck)
    manifest = {
        "dataset": "crowdhuman",
        "training_ready": False,
        "training_ready_note": "Set true only after the owner accepts the spot-check images (DEC-047).",
        "label_policy": POLICY,
        "data_yaml_sha256": sha256(yaml_path),
        "source_annotations_sha256": {s: sha256(SOURCE / f"annotations/annotation_{s}.odgt") for s in ("train", "val")},
        "script": str(Path(__file__).relative_to(ROOT)),
        "script_sha256": sha256(Path(__file__)),
        "limit": args.limit,
        "summary": summary,
        "spotcheck_ids": sample,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
