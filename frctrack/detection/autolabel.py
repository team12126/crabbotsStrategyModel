"""Pre-annotation of sampled frames.

Round r0 has no trained detector, so it bootstraps from Grounding DINO (zero-shot "robot",
"bumper") with alliance taken from bumper colour. Later rounds use the current YOLO detector.
Every round writes YOLO labels plus a per-frame uncertainty score so review effort goes to the
least-confident frames first.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from frctrack.detection.dataset import BUMPER_CLS, label_dir, write_labels
from frctrack.detection.infer import _ioa, bumper_red_fraction

log = logging.getLogger(__name__)

GDINO_MODEL = "IDEA-Research/grounding-dino-base"
RED_CLS, BLUE_CLS = 0, 1


@dataclass
class FrameLabels:
    boxes: list[tuple[int, np.ndarray]]   # (class, xyxy pixels)
    uncertainty: float                    # higher = review first


def in_masks(xyxy: np.ndarray, size: tuple[int, int], masks) -> bool:
    w, h = size
    cx, cy = (xyxy[0] + xyxy[2]) / 2 / w, (xyxy[1] + xyxy[3]) / 2 / h
    return any(x <= cx <= x + mw and y <= cy <= y + mh for x, y, mw, mh in masks)


def _robot_from_bumper(b: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Robot box when only the bumper was found: same width, extends one bumper-width above it."""
    w = b[2] - b[0]
    pad = 0.05 * w
    return np.array([max(0, b[0] - pad), max(0, b[1] - w), min(size[0], b[2] + pad), b[3]])


def bootstrap_labels(image: np.ndarray, dets: list[tuple[str, float, np.ndarray]], masks,
                     min_score: float = 0.25, color_p: float = 0.8) -> FrameLabels:
    """Combine zero-shot detections into labels. Only bumpers with a clear alliance colour count;
    a robot box is kept only when it contains such a bumper."""
    size = (image.shape[1], image.shape[0])
    dets = [(l, s, b) for l, s, b in dets if s >= min_score and not in_masks(b, size, masks)]
    bumpers, uncertain = [], []
    for label, score, box in dets:
        if "bumper" not in label:
            continue
        frac = bumper_red_fraction(image, box)
        if frac is None:
            continue
        if frac >= color_p or frac <= 1 - color_p:
            bumpers.append((RED_CLS if frac >= color_p else BLUE_CLS, score, box))
        else:
            uncertain.append(score)
    robots = [(s, b) for l, s, b in dets if "robot" in l and "bumper" not in l]
    out: list[tuple[int, np.ndarray]] = []
    used: set[int] = set()
    for cls, score, bb in sorted(bumpers, key=lambda t: -t[1]):
        cands = [(_ioa(bb, rb), i) for i, (_, rb) in enumerate(robots) if i not in used]
        best = max(cands) if cands else (0.0, -1)
        if best[0] > 0.6 and (robots[best[1]][1][3] - bb[3]) < 0.5 * (bb[3] - bb[1]):
            used.add(best[1])
            rbox = robots[best[1]][1]
        else:
            rbox = _robot_from_bumper(bb, size)
        out += [(cls, rbox), (BUMPER_CLS, bb)]
    scores = [s for _, s, _ in bumpers]
    unc = float(np.mean([1 - s for s in scores])) if scores else 1.0
    return FrameLabels(out, unc + 0.5 * len(uncertain))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _nms(dets: list[tuple[str, float, np.ndarray]], iou: float = 0.5) -> list[tuple[str, float, np.ndarray]]:
    keep: list[tuple[str, float, np.ndarray]] = []
    for d in sorted(dets, key=lambda d: -d[1]):
        if all(k[0] != d[0] or _iou(k[2], d[2]) < iou for k in keep):
            keep.append(d)
    return keep


def suppress_static(per_frame: list[list[tuple[str, float, np.ndarray]]], max_frac: float = 0.25,
                    iou: float = 0.6) -> list[list[tuple[str, float, np.ndarray]]]:
    """Drop detections that recur at the same pixel location in more than `max_frac` of a match's
    frames: with a mostly fixed broadcast camera these are field structures, not robots."""
    n = len(per_frame)
    if n < 8:
        return per_frame
    out = []
    for i, dets in enumerate(per_frame):
        kept = []
        for d in dets:
            hits = sum(any(o[0] == d[0] and _iou(o[2], d[2]) > iou for o in per_frame[j]) for j in range(n) if j != i)
            if hits / (n - 1) <= max_frac:
                kept.append(d)
        out.append(kept)
    return out


class GroundingDino:
    """Zero-shot detector, run on overlapping 2x-upscaled tiles so small robots are found."""

    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(GDINO_MODEL)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_MODEL).to(device).eval()
        self.device = device

    def _detect(self, image_bgr: np.ndarray, prompt: str, threshold: float):
        from PIL import Image

        img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        inp = self.proc(images=img, text=prompt, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inp)
        res = self.proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=threshold, text_threshold=threshold, target_sizes=[img.size[::-1]])[0]
        labels = res.get("text_labels", res.get("labels"))
        return [(str(l), float(s), b.float().cpu().numpy()) for l, s, b in zip(labels, res["scores"], res["boxes"])]

    def __call__(self, image_bgr: np.ndarray, prompt: str = "red bumper. blue bumper. robot.",
                 threshold: float = 0.3) -> list[tuple[str, float, np.ndarray]]:
        h, w = image_bgr.shape[:2]
        th, tw = h // 2, w // 2
        dets = []
        for ty in range(0, h - th + 1, th // 2):
            for tx in range(0, w - tw + 1, tw // 2):
                tile = cv2.resize(image_bgr[ty:ty + th, tx:tx + tw], (tw * 2, th * 2), interpolation=cv2.INTER_CUBIC)
                for label, score, box in self._detect(tile, prompt, threshold):
                    b = box / 2 + np.array([tx, ty, tx, ty])
                    # Boxes cut by an interior tile edge are partial; the overlapping tile has them whole.
                    edge = 2
                    cut = ((b[0] <= tx + edge and tx > 0) or (b[1] <= ty + edge and ty > 0) or
                           (b[2] >= tx + tw - edge and tx + tw < w) or (b[3] >= ty + th - edge and ty + th < h))
                    if not cut:
                        dets.append(("bumper" if "bumper" in label else "robot", score, b))
        return _nms(dets)


def to_yolo(boxes: list[tuple[int, np.ndarray]], size: tuple[int, int]):
    w, h = size
    return [(c, (b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h) for c, b in boxes]


def run_round(data: Path, frames: list[tuple[str, int, Path]], round_name: str, masks,
              detector=None) -> list[tuple[str, int, float]]:
    """Label `frames` [(match_key, frame_idx, path)] into `labels/detect/<round_name>/`.
    detector=None -> Grounding DINO bootstrap; else a `Detector`. Returns (match_key, idx, uncertainty)
    sorted most-uncertain first."""
    gd = GroundingDino() if detector is None else None
    out_dir = label_dir(data, round_name)
    by_match: dict[str, list[tuple[int, Path]]] = {}
    for mk, idx, path in frames:
        by_match.setdefault(mk, []).append((idx, path))
    scores = []
    bar = tqdm(total=len(frames), desc=f"autolabel {round_name}", unit="frame")
    for mk, items in by_match.items():
        images = [(idx, cv2.imread(str(p))) for idx, p in items]
        images = [(i, im) for i, im in images if im is not None]
        if gd is not None:
            raw = []
            for _, im in images:
                raw.append(gd(im))
                bar.update(1)
            raw = suppress_static(raw)
            labels = [bootstrap_labels(im, r, masks) for (_, im), r in zip(images, raw)]
        else:
            labels = []
            for _, im in images:
                labels.append(detector_labels(im, detector, masks))
                bar.update(1)
        for (idx, im), fl in zip(images, labels):
            write_labels(out_dir / mk / f"{idx:06d}.txt", to_yolo(fl.boxes, (im.shape[1], im.shape[0])))
            scores.append((mk, idx, fl.uncertainty))
    bar.close()
    scores.sort(key=lambda t: -t[2])
    return scores


def detector_labels(image: np.ndarray, detector, masks, keep_conf: float = 0.4) -> FrameLabels:
    size = (image.shape[1], image.shape[0])
    r = detector.raw([image])[0].boxes
    boxes, confs = [], []
    for c, s, b in zip(r.cls.cpu().numpy().astype(int), r.conf.cpu().numpy(), r.xyxy.cpu().numpy()):
        if in_masks(b, size, masks):
            continue
        confs.append(float(s))
        if s >= keep_conf:
            boxes.append((int(c), b))
    # Uncertainty: mass of detections near the decision threshold.
    unc = float(sum(1 - abs(2 * s - 1) for s in confs if 0.1 <= s <= 0.9))
    return FrameLabels(boxes, unc)
