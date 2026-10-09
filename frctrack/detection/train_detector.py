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


def detector_weights(cfg: Config, stage: str = "finetune") -> Path:
    return cfg.data / "models" / "detector" / stage / "best.pt"


def train(cfg: Config, manifest, stage: str, rounds: list[str]) -> dict:
    from ultralytics import YOLO

    if stage not in ("pretrain", "finetune"):
        raise ValueError(stage)
    d = cfg.detection
    data_yaml = build_dataset(cfg.data, manifest, rounds, f"detect_{stage}",
                              single_class=stage == "pretrain", val_frac=d.val_frac)
    pre = detector_weights(cfg, "pretrain")
    init = pre if stage == "finetune" and pre.exists() else weights_path(cfg, d.model)
    out = cfg.data / "models" / "detector"
    model = YOLO(str(init))
    res = model.train(
        data=str(data_yaml), imgsz=d.imgsz, batch=d.batch, workers=d.workers, amp=True,
        epochs=d.epochs_pretrain if stage == "pretrain" else d.epochs_finetune,
        project=str(out / "runs"), name=stage, exist_ok=True, seed=0, patience=30,
        hsv_h=0.0,          # hue jitter could turn red bumpers blue
        fliplr=0.5, mosaic=1.0, close_mosaic=10, plots=True, verbose=False)
    run_dir = Path(res.save_dir) if hasattr(res, "save_dir") else Path(model.trainer.save_dir)
    dst = out / stage
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "weights" / "best.pt", dst / "best.pt")
    metrics = {k: float(v) for k, v in model.trainer.metrics.items()}
    metrics["rounds"] = rounds
    (dst / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
