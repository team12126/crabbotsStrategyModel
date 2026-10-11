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

    def __call__(self, t: float, dets: list[Detection], cut: bool = False,
                 protect: list[np.ndarray] | None = None) -> list[Detection]:
        """`protect`: boxes of robots known to have moved (tracker): detections on them are kept even when static."""
        if cut:
            self.history.clear()
        while self.history and t - self.history[0][0] > self.window_s:
            self.history.popleft()
        n = len(self.history)
        full = n and t - self.history[0][0] >= 0.8 * self.window_s
        keep = list(dets)
        if full and dets:
            H = [(k, b) for k, (_, boxes) in enumerate(self.history) for b in boxes]
            if H:
                ent = np.array([k for k, _ in H])
                iou = _iou_matrix(np.array([d.xyxy for d in dets]), np.array([b for _, b in H]))
                keep = []
                for i, d in enumerate(dets):
                    hits = len(np.unique(ent[iou[i] > self.iou]))      # history entries with a match
                    if hits < self.frac * n or (protect and any(_iou(d.xyxy, q) >= 0.5 for q in protect)):
                        keep.append(d)
        if t - self._last >= self.every_s:
            self.history.append((t, [d.xyxy.copy() for d in dets]))
            self._last = t
        return keep


def _iou_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """IoU of every box in A (N, 4) with every box in B (M, 4)."""
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda X: (X[:, 2] - X[:, 0]) * (X[:, 3] - X[:, 1])  # noqa: E731
    union = area(A)[:, None] + area(B)[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def fuse_boxes(per_model: list[tuple[np.ndarray, np.ndarray, np.ndarray]], iou: float = 0.55
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted box fusion over models. `per_model`: [(xyxy (n,4), conf (n,), cls (n,))]. Robot boxes (red or blue
    class) and bumper boxes are fused separately: boxes overlapping >= `iou` form one cluster, whose box is the
    confidence-weighted mean, whose class is the confidence-weighted vote (red/blue) and whose score is the sum
    over models of that model's best confidence in the cluster, divided by the number of models, so a robot only
    one model sees scores low and one both see scores high."""
    n_models = len(per_model)
    boxes, confs, classes = [], [], []
    for kind in (False, True):                       # robots, then bumpers
        items = []
        for m, (xy, cf, cl) in enumerate(per_model):
            for b, c, k in zip(xy, cf, cl):
                if (int(k) == BUMPER) == kind:
                    items.append((float(c), m, b, int(k)))
        clusters: list[dict] = []
        for c, m, b, k in sorted(items, key=lambda t: -t[0]):
            for cl_ in clusters:
                if _iou(b, cl_["box"]) >= iou:
                    cl_["members"].append((c, m, b, k))
                    w = np.array([t[0] for t in cl_["members"]])
                    cl_["box"] = (np.array([t[2] for t in cl_["members"]]) * w[:, None]).sum(0) / w.sum()
                    break
            else:
                clusters.append({"box": b.astype(float).copy(), "members": [(c, m, b, k)]})
        for cl_ in clusters:
            best = {}
            for c, m, _, _ in cl_["members"]:
                best[m] = max(best.get(m, 0.0), c)
            votes: dict[int, float] = {}
            for c, _, _, k in cl_["members"]:
                votes[k] = votes.get(k, 0.0) + c
            boxes.append(cl_["box"]); confs.append(sum(best.values()) / n_models); classes.append(max(votes, key=votes.get))
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    return np.array(boxes), np.array(confs), np.array(classes, int)


class Detector:
    """One YOLO detector, or several whose boxes are fused (`weights` a path or a list of paths): a robot only
    one model finds scores low, one both find scores high, which raises the share of robots found at the same
    precision (held-out reviewed frames: 91% -> 97% found with vM1 + vA0)."""

    def __init__(self, weights: Path | list[Path], cfg: DetectionConfig, device: int | str = 0, augment: bool = False):
        from ultralytics import YOLO

        paths = [weights] if isinstance(weights, (str, Path)) else list(weights)
        self.models = [YOLO(str(w)) for w in paths]
        self.model = self.models[0]
        self.cfg = cfg
        self.device = device
        self.augment = augment            # test-time augmentation (flip + scales): slower, higher recall

    def raw(self, images: list[np.ndarray]):
        return self.model.predict(images, imgsz=self.cfg.imgsz, conf=self.cfg.conf_low, agnostic_nms=True,
                                  device=self.device, verbose=False, augment=self.augment)

    def __call__(self, images: list[np.ndarray]) -> list[list[Detection]]:
        out = []
        if len(self.models) == 1:
            for img, r in zip(images, self.raw(images)):
                b = r.boxes
                out.append(assemble(img, b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                                    b.cls.cpu().numpy().astype(int), self.cfg.alliance_min_p))
            return out
        results = [m.predict(images, imgsz=self.cfg.imgsz, conf=self.cfg.conf_low, agnostic_nms=True, device=self.device,
                             verbose=False, augment=self.augment) for m in self.models]
        for k, img in enumerate(images):
            per = [(r[k].boxes.xyxy.cpu().numpy(), r[k].boxes.conf.cpu().numpy(),
                    r[k].boxes.cls.cpu().numpy().astype(int)) for r in results]
            xy, cf, cl = fuse_boxes(per)
            out.append(assemble(img, xy, cf, cl, self.cfg.alliance_min_p))
        return out
