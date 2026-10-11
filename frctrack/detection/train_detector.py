"""Two-stage YOLO11 training: robot-vs-background pretrain, then alliance + bumper fine-tune."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from frctrack.config import Config
from frctrack.detection.dataset import build_dataset


def weights_path(cfg: Config, name: str) -> Path:
    """Base checkpoints (e.g. yolo11s.pt) are cached under data/.cache/weights, not the CWD."""
    d = cfg.data / ".cache" / "weights"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def detector_weights(cfg: Config, name: str | None = None) -> Path:
    """data/models/detector/<name>/best.pt (default: config detection.weights)."""
    return cfg.data / "models" / "detector" / (name or cfg.detection.weights) / "best.pt"


def detector_weight_list(cfg: Config, name: str | None = None) -> list[Path]:
    """`vM1+vA0` -> the weights of each model: the detector fuses their boxes (see detection.infer.Detector)."""
    return [detector_weights(cfg, n) for n in (name or cfg.detection.weights).split("+")]


def train(cfg: Config, manifest, stage: str, rounds: list[str], epochs: int | None = None,
          init: Path | None = None, name: str | None = None) -> dict:
    """Train a detector stage on label rounds. `init` overrides the starting weights; `name` the output
    directory (default: the stage name, which is what inference loads)."""
    from ultralytics import YOLO

    if stage not in ("pretrain", "finetune"):
        raise ValueError(stage)
    d = cfg.detection
    data_yaml = build_dataset(cfg.data, manifest, rounds, f"detect_{stage}",
                              single_class=stage == "pretrain", val_frac=d.val_frac)
    pre = cfg.data / "models" / "detector" / "pretrain" / "best.pt"
    if init is None:
        init = pre if stage == "finetune" and pre.exists() else weights_path(cfg, d.model)
    name = name or stage
    out = cfg.data / "models" / "detector"
    model = YOLO(str(init))
    res = model.train(
        data=str(data_yaml), imgsz=d.imgsz, batch=d.batch, workers=d.workers, amp=True,
        epochs=epochs or (d.epochs_pretrain if stage == "pretrain" else d.epochs_finetune),
        project=str(out / "runs"), name=name, exist_ok=True, seed=0, patience=30,
        hsv_h=0.0,          # hue jitter could turn red bumpers blue
        fliplr=0.5, mosaic=1.0, close_mosaic=10, plots=True, verbose=False)
    run_dir = Path(res.save_dir) if hasattr(res, "save_dir") else Path(model.trainer.save_dir)
    dst = out / name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "weights" / "best.pt", dst / "best.pt")
    metrics = {k: float(v) for k, v in model.trainer.metrics.items()}
    metrics["rounds"] = rounds
    metrics["init"] = str(init)
    (dst / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def evaluate(cfg: Config, manifest, weights: Path, rounds: list[str], name: str = "detect_heldout") -> dict:
    """mAP of `weights` on the held-out matches' labels from `rounds` (the fixed test set)."""
    from ultralytics import YOLO

    data_yaml = build_dataset(cfg.data, manifest, rounds, name, heldout_only=True)
    res = YOLO(str(weights)).val(data=str(data_yaml), imgsz=cfg.detection.imgsz, batch=cfg.detection.batch,
                                 workers=cfg.detection.workers, plots=False, verbose=False,
                                 project=str(cfg.data / "models" / "detector" / "eval"), name=weights.parent.name, exist_ok=True)
    out = {"weights": str(weights), "test_rounds": rounds, "mAP50": float(res.box.map50), "mAP50-95": float(res.box.map),
           "per_class_mAP50": {res.names[i]: float(v) for i, v in zip(res.box.ap_class_index, res.box.ap50)}}
    return out
