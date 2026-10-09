"""Robot/bumper detection with alliance assignment."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from frctrack.config import DetectionConfig
from frctrack.detection.dataset import CLASSES

RED, BLUE, BUMPER = (CLASSES.index(c) for c in CLASSES)


@dataclass
class Detection:
    xyxy: np.ndarray                 # robot box, pixels
    conf: float
    alliance: str | None             # 'red' | 'blue' | None (ambiguous)
    alliance_p: float
    bumper_xyxy: np.ndarray | None = None
    embedding: np.ndarray | None = None
    followed: bool = False           # not detected: found by visual following (tracking/follow.py)

    @property
    def ground_px(self) -> np.ndarray:
        """Where the robot touches the carpet: bottom-centre of the bumper (bumpers ride just above
        the floor), else bottom-centre of the robot box."""
        x1, _, x2, y2 = self.bumper_xyxy if self.bumper_xyxy is not None else self.xyxy
        return np.array([(x1 + x2) / 2, y2])


def bumper_red_fraction(image: np.ndarray, xyxy: np.ndarray, min_px: int = 12) -> float | None:
    """Fraction of saturated bumper pixels that are red (vs blue); None if too few coloured pixels."""
    x1, y1, x2, y2 = np.round(xyxy).astype(int)
    crop = image[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sat = (s > 90) & (v > 50)
    red = int(np.sum(sat & ((h < 10) | (h > 165))))
    blue = int(np.sum(sat & (h > 95) & (h < 130)))
    return None if red + blue < min_px else red / (red + blue)


def _ioa(inner: np.ndarray, outer: np.ndarray) -> float:
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def assemble(image: np.ndarray, boxes: np.ndarray, confs: np.ndarray, classes: np.ndarray,
             alliance_min_p: float) -> list[Detection]:
    """Attach each bumper to the robot box that best contains it; resolve alliance from the
    detector class, cross-checked against bumper colour."""
    robots = [i for i, c in enumerate(classes) if c in (RED, BLUE)]
    bumpers = [i for i, c in enumerate(classes) if c == BUMPER]
    attach: dict[int, int] = {}
    for b in sorted(bumpers, key=lambda i: -confs[i]):
        scores = [(_ioa(boxes[b], boxes[r]), r) for r in robots if r not in attach.values()]
        if scores and (best := max(scores))[0] > 0.5:
            attach[b] = best[1]
    bumper_of = {r: b for b, r in attach.items()}
    dets = []
    for r in robots:
        cls_red = classes[r] == RED
        b = bumper_of.get(r)
        frac = bumper_red_fraction(image, boxes[b]) if b is not None else None
        p = 1.0 if frac is None else (frac if cls_red else 1 - frac)
        alliance = ("red" if cls_red else "blue") if p >= alliance_min_p else None
        dets.append(Detection(boxes[r].copy(), float(confs[r]), alliance, float(p),
                              boxes[b].copy() if b is not None else None))
    return dets


class StaticFilter:
    """Drops detections that sit at the same pixel location (IoU > iou) in >= `frac` of the last
    `window_s` seconds: with a fixed broadcast camera these are field structures (hub signs, ramps).
    A robot parked that long is dropped too; its track then coasts in place."""

    def __init__(self, window_s: float = 10.0, every_s: float = 0.5, frac: float = 0.9, iou: float = 0.7):
        from collections import deque

        self.window_s, self.every_s, self.frac, self.iou = window_s, every_s, frac, iou
        self.history: deque = deque()          # (t, [boxes])
        self._last = -1e9

    def __call__(self, t: float, dets: list[Detection], cut: bool = False) -> list[Detection]:
        if cut:
            self.history.clear()
        while self.history and t - self.history[0][0] > self.window_s:
            self.history.popleft()
        n = len(self.history)
        full = n and t - self.history[0][0] >= 0.8 * self.window_s
        keep = []
        for d in dets:
            hits = sum(any(_iou(d.xyxy, b) > self.iou for b in boxes) for _, boxes in self.history)
            if not (full and hits >= self.frac * n):
                keep.append(d)
        if t - self._last >= self.every_s:
            self.history.append((t, [d.xyxy.copy() for d in dets]))
            self._last = t
        return keep


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Detector:
    def __init__(self, weights: Path, cfg: DetectionConfig, device: int | str = 0, augment: bool = False):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.cfg = cfg
        self.device = device
        self.augment = augment            # test-time augmentation (flip + scales): slower, higher recall

    def raw(self, images: list[np.ndarray]):
        return self.model.predict(images, imgsz=self.cfg.imgsz, conf=self.cfg.conf_low, agnostic_nms=True,
                                  device=self.device, verbose=False, augment=self.augment)

    def __call__(self, images: list[np.ndarray]) -> list[list[Detection]]:
        out = []
        for img, r in zip(images, self.raw(images)):
            b = r.boxes
            out.append(assemble(img, b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                                b.cls.cpu().numpy().astype(int), self.cfg.alliance_min_p))
        return out
