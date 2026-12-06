"""Seed-42 training with the camera augmentations (DEC-065), through the protected core.

The core (training_core_2026-11-01_021903.py, the Camera 1 copy of DEC-086) is unchanged: this entrypoint installs
camera_aug_2026-10-27 into Ultralytics' training pipeline, adds its config and hashes to the
plan so run.json records them, then runs the core's normal checks and training.
Usage: train_camaug_2026-10-27.py --branch yolov8s|yolov8s_cbam --camera-aug CONFIG <core arguments>
"""
import argparse
import sys
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
core = import_module("training_core_2026-11-01_021903")
camera_aug = import_module("camera_aug_2026-10-27")


def main():
    front = argparse.ArgumentParser(add_help=False)
    front.add_argument("--branch", choices=("yolov8s", "yolov8s_cbam"), required=True)
    front.add_argument("--camera-aug", type=Path, required=True)
    known, rest = front.parse_known_args()
    record = camera_aug.load(known.camera_aug)
    build_plan = core.build_plan
    core.build_plan = lambda args, branch: dict(build_plan(args, branch), camera_augmentation=record)
    sys.argv = [sys.argv[0], *rest]
    core.main(known.branch)


if __name__ == "__main__":
    main()
