"""YOLO-format detection datasets assembled from label rounds.

Canonical labels live in `data/labels/detect/<round>/<match_key>/<frame_idx:06d>.txt` (YOLO
normalized xywh, classes below). A dataset is a directory of hard links to sampled frames plus
label files, split by match so no match leaks across train/val.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import yaml

CLASSES = ("robot_red", "robot_blue", "bumper")
ROBOT_CLASSES = (0, 1)
BUMPER_CLS = 2


def heldout_matches(data: Path) -> set[str]:
    f = data / "splits" / "heldout.yaml"
    return set(yaml.safe_load(f.read_text())["matches"]) if f.exists() else set()


def label_dir(data: Path, round_name: str) -> Path:
    return data / "labels" / "detect" / round_name


def write_labels(path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    """boxes: (cls, cx, cy, w, h) normalized."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes))


def read_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            c, *v = line.split()
            out.append((int(c), *map(float, v)))
    return out


def collect(data: Path, rounds: list[str]) -> dict[tuple[str, int], Path]:
    """(match_key, frame_idx) -> label file; later rounds override earlier ones."""
    out: dict[tuple[str, int], Path] = {}
    for r in rounds:
        for f in label_dir(data, r).glob("*/*.txt"):
            out[(f.parent.name, int(f.stem))] = f
    return out


def _is_val(match_key: str, val_frac: float) -> bool:
    return int(hashlib.md5(match_key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < val_frac


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_dataset(data: Path, manifest, rounds: list[str], name: str, single_class: bool = False,
                  val_frac: float = 0.15, heldout_only: bool = False) -> Path:
    """Materialize `data/datasets/<name>/` and return its data.yaml. `single_class` maps both robot
    classes to `robot` and drops bumpers (detector pretraining). Held-out matches are excluded, or
    with `heldout_only` are the only ones used (all in the val split: the fixed test set)."""
    root = data / "datasets" / name
    shutil.rmtree(root, ignore_errors=True)
    held = heldout_matches(data)
    paths = {(r["match_key"], r["frame_idx"]): data / r["path"] for r in manifest.query(
        "SELECT match_key, frame_idx, path FROM frames")}
    n = {"train": 0, "val": 0}
    for (mk, idx), lab in sorted(collect(data, rounds).items()):
        img = paths.get((mk, idx))
        if (mk in held) != heldout_only or img is None or not img.exists():
            continue
        split = "val" if heldout_only or _is_val(mk, val_frac) else "train"
        boxes = read_labels(lab)
        if single_class:
            boxes = [(0, *b[1:]) for b in boxes if b[0] in ROBOT_CLASSES]
        stem = f"{mk}_{idx:06d}"
        _link(img, root / "images" / split / f"{stem}.jpg")
        write_labels(root / "labels" / split / f"{stem}.txt", boxes)
        n[split] += 1
    if (not n["train"] and not heldout_only) or not n["val"]:
        raise RuntimeError(f"dataset {name} has an empty split: {n}")
    yaml_path = root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "path": str(root), "train": "images/val" if heldout_only else "images/train", "val": "images/val",
        "names": {0: "robot"} if single_class else dict(enumerate(CLASSES))}))
    return yaml_path
