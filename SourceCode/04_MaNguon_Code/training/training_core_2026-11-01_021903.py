"""Seed-42 training for the standard and CBAM branches; no dataset conversion."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
COCO_SHA256 = "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"
BUDGETS = {"crowdhuman": (100, 15), "camera1": (50, 10)}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parser(branch):
    result = argparse.ArgumentParser(description=f"Train {branch}, seed 42; requires prepared, approved data.")
    result.add_argument("--stage", choices=tuple(BUDGETS), required=True)
    result.add_argument("--data", type=Path, required=True)
    result.add_argument("--manifest", type=Path, required=True)
    result.add_argument("--settings", type=Path, required=True, help="Shared JSON hyperparameters for both branches")
    result.add_argument("--output", type=Path, required=True, help="New directory under .private_data or 03_DuLieu/weights")
    result.add_argument("--weights", type=Path, default=ROOT / "03_DuLieu/weights/ultralytics/yolov8s.pt")
    result.add_argument("--parent", type=Path)
    result.add_argument("--parent-manifest", type=Path)
    result.add_argument("--epochs", type=int)
    result.add_argument("--device", default="0")
    result.add_argument("--dry-run", action="store_true")
    return result


def build_plan(args, branch):
    import yaml
    if branch not in ("yolov8s", "yolov8s_cbam"):
        raise ValueError("Unknown training branch")
    data = args.data.resolve(strict=True)
    manifest = json.loads(args.manifest.read_text())
    settings = json.loads(args.settings.read_text())
    dataset = yaml.safe_load(data.read_text())
    if not isinstance(manifest, dict):
        raise ValueError("Dataset manifest must be a JSON object")
    if not isinstance(dataset, dict) or not all(dataset.get(key) for key in ("train", "val", "names")):
        raise ValueError("Dataset YAML must explicitly supply train, val and names")
    if manifest.get("dataset") != args.stage or manifest.get("training_ready") is not True:
        raise ValueError("Manifest must identify this dataset and record human-approved training_ready=true")
    if manifest.get("data_yaml_sha256") != sha256(data):
        raise ValueError("Dataset YAML hash does not match the manifest")
    if not isinstance(manifest.get("label_policy"), str) or not manifest["label_policy"].strip() or manifest["label_policy"].lower() in ("pending", "unresolved"):
        raise ValueError("An explicit accepted label/ignored-region policy is required")
    names = dataset["names"]
    if names not in ({0: "person"}, {"0": "person"}, ["person"]):
        raise ValueError("Training data must use a single person class")
    held_out = json.dumps({k: dataset.get(k) for k in ("path", "train", "val")}).lower()
    if any(token in held_out for token in ("camera2", "camera_2", "camera-2", "d02", "mot20")):
        raise ValueError("Camera 2 and MOT20 cannot enter training or validation")
    if dataset["train"] == dataset["val"]:
        raise ValueError("Training and validation inputs must differ")
    # DEC-086: D2/D3 pick checkpoints on held-out development clips that share recordings with training;
    # scoring stays on the separate-session validation clips, which must not be used here.
    if args.stage == "camera1" and manifest.get("held_out_clips_frozen") is not True:
        raise ValueError("Camera 1 requires the frozen held-out development clips of DEC-086")
    required = {"optimizer", "lr0", "imgsz", "batch", "nbs"}
    if not isinstance(settings, dict) or not required <= settings.keys():
        raise ValueError("Settings must explicitly supply optimizer, lr0, imgsz, batch and nbs")
    reserved = {"data", "model", "seed", "deterministic", "device", "project", "name", "exist_ok",
                "epochs", "patience", "pretrained", "resume", "save", "val", "classes", "single_cls",
                "split", "cfg", "save_dir", "mode", "task"}
    if settings.keys() & reserved:
        raise ValueError(f"Settings cannot override controlled fields: {sorted(settings.keys() & reserved)}")
    for key in ("imgsz", "batch", "nbs"):
        if isinstance(settings[key], bool) or not isinstance(settings[key], int) or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    maximum, patience = BUDGETS[args.stage]
    epochs = args.epochs if args.epochs is not None else maximum
    if not 1 <= epochs <= maximum:
        raise ValueError(f"This stage permits 1–{maximum} epochs")
    output = args.output.resolve()
    allowed = (ROOT / ".private_data", ROOT / "03_DuLieu/weights")
    if not any(output.is_relative_to(p) and output != p for p in allowed) or output.exists():
        raise ValueError("Output must be a new directory under .private_data or 03_DuLieu/weights")
    parent = None
    initial = args.weights.resolve()
    if args.stage == "camera1":
        if args.parent is None or args.parent_manifest is None:
            raise ValueError("Camera 1 must continue this branch's selected CrowdHuman checkpoint")
        initial = args.parent.resolve(strict=True)
        parent = json.loads(args.parent_manifest.read_text())
        if any(parent.get(k) != v for k, v in {"branch": branch, "stage": "crowdhuman", "seed": SEED, "status": "completed"}.items()):
            raise ValueError("Parent must be a completed seed-42 CrowdHuman run of the same branch")
        if parent.get("checkpoint_sha256") != sha256(initial):
            raise ValueError("Parent checkpoint hash mismatch")
    elif args.parent is not None or args.parent_manifest is not None:
        raise ValueError("CrowdHuman starts from local COCO weights, without a parent run")
    if not initial.is_file():
        raise FileNotFoundError(f"Local initial weights are required: {initial}")
    if args.stage == "crowdhuman" and sha256(initial) != COCO_SHA256:
        raise ValueError("CrowdHuman must start from the pinned COCO YOLOv8s checkpoint")
    return {"branch": branch, "stage": args.stage, "seed": SEED, "data": str(data),
            "data_yaml_sha256": sha256(data), "dataset_manifest": str(args.manifest.resolve()),
            "dataset_manifest_sha256": sha256(args.manifest), "settings": settings,
            "settings_sha256": sha256(args.settings), "epochs": epochs, "patience": patience,
            "device": args.device, "output": str(output), "initial_weights": str(initial),
            "initial_weights_sha256": sha256(initial), "parent": parent,
            "privacy": "local_only", "status": "planned",
            "validation_scope": "configuration and supplied provenance; image/label contents are not independently certified"}


def initialize_model(branch, weights, architecture_path, adaptation=False):
    import torch
    import yaml
    from ultralytics import YOLO
    from paper_cbam import architecture, register, transfer, PaperCBAM
    register()
    torch.manual_seed(SEED)
    base = YOLO(str(weights))
    if adaptation:
        has_cbam = any(isinstance(layer, PaperCBAM) for layer in base.model.modules())
        if has_cbam != (branch == "yolov8s_cbam") or base.model.model[-1].nc != 1:
            raise ValueError("Parent architecture does not match this person-only branch")
        return base, {"continued_checkpoint": str(weights)}
    if branch == "yolov8s_cbam":
        config, old_head = architecture(base)
        new_head = old_head + 3
    else:
        config = deepcopy(base.model.yaml)
        config["nc"] = 1
        old_head = new_head = len(base.model.model) - 1
    architecture_path.write_text(yaml.safe_dump(config, sort_keys=False))
    model = YOLO(str(architecture_path), task="detect")
    info = transfer(base, model, old_head, new_head)
    model.model.names = {0: "person"}
    model.ckpt = {"model": model.model}
    return model, info


def train(plan):
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["COMET_MODE"] = "DISABLED"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.umask(0o077)
    import torch
    import ultralytics
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=False)
    def write_status(value):
        (output / "run.json").write_text(json.dumps(value, indent=2) + "\n")
    plan = dict(plan, git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                torch_version=torch.__version__, ultralytics_version=ultralytics.__version__,
                code_sha256=sha256(__file__), status="initializing")
    write_status(plan)
    try:
        model, info = initialize_model(plan["branch"], Path(plan["initial_weights"]), output / "architecture.yaml", plan["stage"] == "camera1")
        expected = {key: value.detach().cpu().clone() for key, value in model.model.state_dict().items()}
        def check_transfer(trainer):
            current = trainer.model.state_dict()
            if any(not torch.equal(current[key].detach().cpu(), value) for key, value in expected.items()):
                raise RuntimeError("Trainer discarded or changed transferred initialization")
            (output / "resolved_training_args.json").write_text(json.dumps(vars(trainer.args), indent=2, default=str) + "\n")
        model.add_callback("on_pretrain_routine_end", check_transfer)
        write_status(dict(plan, transfer=info, status="training"))
        settings = dict(amp=False, plots=False, workers=0)
        settings.update(plan["settings"])
        model.train(**settings, data=plan["data"], epochs=plan["epochs"], patience=plan["patience"],
                    seed=SEED, deterministic=True, device=plan["device"], project=str(output), name="fit",
                    exist_ok=False, pretrained=True, save=True, val=True)
        best = Path(model.trainer.best)
        if not best.is_file():
            raise RuntimeError("No selected checkpoint was produced")
        # Confirm the saved custom architecture can be loaded before recording success.
        from ultralytics import YOLO
        YOLO(str(best))
        result = dict(plan, transfer=info, status="completed", checkpoint=str(best.resolve()),
                      checkpoint_sha256=sha256(best), epochs_completed=int(model.trainer.epoch) + 1)
        write_status(result)
        (output / "selected_checkpoint.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    except BaseException as error:
        write_status(dict(plan, status="failed", error=f"{type(error).__name__}: {error}"))
        raise


def main(branch):
    command = parser(branch)
    args = command.parse_args()
    try:
        plan = build_plan(args, branch)
    except (ValueError, OSError, TypeError) as error:
        command.error(str(error))
    print(json.dumps(plan if args.dry_run else train(plan), indent=2))
