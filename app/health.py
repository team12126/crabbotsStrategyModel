"""Is everything the app needs in place? One plain line per item, so a missing piece is found in seconds."""
from __future__ import annotations

import shutil
from pathlib import Path

from app import settings


def _file(ok_path: Path) -> bool:
    return ok_path.is_file() and ok_path.stat().st_size > 0


def checks(lib, gpu: str) -> list[dict]:
    """[{id, label, ok, level, detail}]: `level` is 'needed' (nothing works without it), 'advised' or 'optional'."""
    out = []

    def add(id_, label, ok, level, good, bad):
        out.append({"id": id_, "label": label, "ok": bool(ok), "level": level, "detail": good if ok else bad})

    models, cfg = lib.data / "models", lib.cfg
    for w in str(cfg.detection.weights).split("+"):
        add(f"detector-{w}", f"Robot detector {w}", _file(models / "detector" / w / "best.pt"), "needed",
            "found", f"missing: {models / 'detector' / w / 'best.pt'}")
    if cfg.detection.person_model:
        add("person", "Spectator filter", _file(models / cfg.detection.person_model), "needed", "found",
            f"missing: {models / cfg.detection.person_model}")
    add("camera-model", "Camera set-up model", _file(models / "keypoints" / cfg.calibration.keypoints / "best.pt"), "needed",
        f"{cfg.calibration.keypoints} found", f"missing: {models / 'keypoints' / cfg.calibration.keypoints / 'best.pt'}")
    ocr = models / "ocr" / cfg.identity.ocr_model
    add("bumper-reader", "Bumper number reader", ocr.is_dir() and any(ocr.iterdir()), "needed",
        f"{cfg.identity.ocr_model} found", f"missing: {ocr}")
    if cfg.identity.appearance_model:
        add("appearance", "Robot appearance model", _file(models / "appearance" / cfg.identity.appearance_model / "best.pt"),
            "advised", "found", "missing; robots that look alike are told apart by number reads only")
    add("ffmpeg", "ffmpeg (reads and writes video)", shutil.which("ffmpeg") and shutil.which("ffprobe"), "needed",
        "found", "not found on this computer")
    add("deno", "deno (lets it download from YouTube)", shutil.which("deno"), "optional",
        "found", "not found: downloads may fail, your own video files still work")
    add("gpu", "NVIDIA graphics card", gpu, "advised", gpu,
        "none found: processing runs on the processor and takes many times longer")
    add("manifest", "Event and match list", (lib.data / "manifest.db").is_file(), "advised", "found",
        "missing: choose matches is empty; your own video files still work")
    add("tba", "Blue Alliance key", settings.tba_key(lib.data), "optional", "set",
        "not set: only needed for matches that are not in the event list")
    free = shutil.disk_usage(lib.data).free / 1e9
    add("disk", "Free disk space", free >= 20, "advised", f"{free:.0f} GB free",
        f"only {free:.0f} GB free: videos and results need about 1 GB per match")
    return out
