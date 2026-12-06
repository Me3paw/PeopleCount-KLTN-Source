"""Use the preserved, hash-authenticated helper with its relocated weights path."""
from importlib import import_module
from pathlib import Path

helper = import_module("annotation_helper_2026-10-17_194925")
helper.ROOT = Path(__file__).resolve().parents[2]
helper.WEIGHTS = helper.ROOT / "03_DuLieu/weights/annotation_helper/rtdetr-l.pt"

if __name__ == "__main__":
    helper.main()
