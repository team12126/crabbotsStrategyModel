"""Calibrated reference views and the per-frame calibrator built on them.

A reference is one frame of a camera view with marked observations (-> fitted camera) and a
polygon marking the part of the image that shows that view (composite broadcast layouts put
other cameras in the remaining panels). References are stored per event, since an event's
broadcast camera rig is fixed: data/calib/<event_key>/<name>.json + .jpg.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from frctrack.calibration.camera import Camera, FloorMap, fit_camera_robust
from frctrack.calibration.homography import apply
from frctrack.calibration.register import Registrar, in_reference
from frctrack.config import CalibrationConfig


@dataclass
class Reference:
    name: str
    image: np.ndarray
    camera: Camera
    rms_px: float
    region: np.ndarray            # polygon (pixels) of the calibrated view within the reference image
    points: dict[str, list[float]]
    lines: dict[str, list[list[float]]]

    @property
    def size(self) -> tuple[int, int]:
        return self.image.shape[1], self.image.shape[0]

    @property
    def floor_map(self) -> FloorMap:
        return FloorMap(self.camera)


def calib_dir(data: Path, event_key: str) -> Path:
    return data / "calib" / event_key


def save_reference(data: Path, event_key: str, name: str, image: np.ndarray, points: dict[str, list[float]],
                   known3d: dict[str, np.ndarray], region: list[list[float]] | None,
                   lines: dict[str, list[list[float]]] | None = None, max_rms_px: float = 8.0,
                   fitted: tuple[Camera, float] | None = None) -> Reference:
    """`points`: named 3D point (floor landmark or tag) -> pixel; `lines`: floor line ("x=8.27") ->
    pixels sampled along it. Fits a camera whose principal point is the view region's centre, unless `fitted`
    gives a (camera, rms px) already fitted to the points: refitting that one from scratch can lose it."""
    lines = lines or {}
    h, w = image.shape[:2]
    region = region or [[0, 0], [w, 0], [w, h], [0, h]]
    reg = np.asarray(region, float)
    centre = tuple(((reg.min(axis=0) + reg.max(axis=0)) / 2).tolist())
    if fitted is None:
        cam, rms, dropped = fit_camera_robust(points, known3d, lines, centre, width_px=float(np.ptp(reg[:, 0])))
    else:
        (cam, rms), dropped = fitted, []
    if dropped:
        points = {k: v for k, v in points.items() if k.split("_")[0] not in dropped}
    if rms > max_rms_px:
        raise ValueError(f"calibration rms {rms:.1f}px exceeds {max_rms_px}px (dropped {dropped})")
    d = calib_dir(data, event_key)
    d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(d / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (d / f"{name}.json").write_text(json.dumps(
        {"name": name, "points": points, "lines": lines, "region": region, "camera": cam.to_json(),
         "rms_px": rms}, indent=2))
    return Reference(name, image, cam, rms, reg, points, lines)


def load_references(data: Path, event_key: str) -> list[Reference]:
    refs = []
    for f in sorted(calib_dir(data, event_key).glob("*.json")):
        d = json.loads(f.read_text())
        refs.append(Reference(d["name"], cv2.imread(str(f.with_suffix(".jpg"))), Camera.from_json(d["camera"]),
                              d["rms_px"], np.asarray(d["region"], float), d["points"], d.get("lines", {})))
    return refs


@dataclass
class FrameCalibration:
    floor: FloorMap | None = None
    ref: Reference | None = None

    @property
    def valid(self) -> bool:
        return self.floor is not None

    def usable(self, pts_px: np.ndarray) -> np.ndarray:
        """Points of this frame that lie in the calibrated view (not another composite panel)."""
        pts_px = np.asarray(pts_px, float).reshape(-1, 2)
        if not self.valid:
            return np.zeros(len(pts_px), bool)
        ok = in_reference(self.floor.M, pts_px, self.ref.size)
        q = apply(self.floor.M, pts_px).astype(np.float32)
        poly = self.ref.region.astype(np.float32)
        return ok & np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in q])


class ReferenceCalibrator:
    """Registers frames to the best-matching reference every `recalib_every_n` (moving camera) or
    `fixed_every_n` frames and on cuts; in between the last registration is reused. While
    registration fails (another camera, replay, close-up) it is retried every few frames. New
    registrations to the same reference are EMA-smoothed."""

    def __init__(self, refs: list[Reference], cfg: CalibrationConfig, masks=(), moving: bool = False):
        if not refs:
            raise ValueError("no calibration references")
        self.refs = refs
        self.cfg = cfg
        self.every = cfg.recalib_every_n if moving else cfg.fixed_every_n
        self.registrars = [Registrar(r.image, masks, min_inliers=cfg.min_inliers) for r in refs]
        self._last = FrameCalibration()
        self._n = 0
        self._since_fail = 0

    def update(self, image: np.ndarray, cut: bool) -> FrameCalibration:
        due = self._n % self.every == 0 if self._last.valid else self._since_fail % 3 == 0
        if cut or due:
            best = None
            for ref, reg in zip(self.refs, self.registrars):
                r = reg(image)
                if r is not None and (best is None or r.inliers > best[1].inliers):
                    best = (ref, r)
            if best is None:
                self._last = FrameCalibration()
            else:
                ref, r = best
                M = r.M / r.M[2, 2]
                if not cut and self._last.valid and self._last.ref is ref:
                    a = self.cfg.smoothing_alpha
                    M = a * M + (1 - a) * self._last.floor.M
                self._last = FrameCalibration(FloorMap(ref.camera, M), ref)
        self._since_fail = 0 if self._last.valid else self._since_fail + 1
        self._n += 1
        return self._last
