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

from frctrack.detection.dataset import BUMPER_CLS, label_dir, read_labels, write_labels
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

    def _detect(self, tiles_bgr: list[np.ndarray], prompt: str, threshold: float):
        from PIL import Image

        imgs = [Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGR2RGB)) for t in tiles_bgr]
        inp = self.proc(images=imgs, text=[prompt] * len(imgs), return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inp)
        res = self.proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=threshold, text_threshold=threshold,
            target_sizes=[im.size[::-1] for im in imgs])
        return [[(str(l), float(s), b.float().cpu().numpy())
                 for l, s, b in zip(r.get("text_labels", r.get("labels")), r["scores"], r["boxes"])] for r in res]

    def __call__(self, image_bgr: np.ndarray, prompt: str = "red bumper. blue bumper. robot.",
                 threshold: float = 0.3) -> list[tuple[str, float, np.ndarray]]:
        h, w = image_bgr.shape[:2]
        th, tw = h // 2, w // 2
        origins = [(tx, ty) for ty in range(0, h - th + 1, th // 2) for tx in range(0, w - tw + 1, tw // 2)]
        tiles = [cv2.resize(image_bgr[ty:ty + th, tx:tx + tw], (tw * 2, th * 2), interpolation=cv2.INTER_CUBIC)
                 for tx, ty in origins]
        dets = []
        for (tx, ty), found in zip(origins, self._detect(tiles, prompt, threshold)):
            for label, score, box in found:
                b = box / 2 + np.array([tx, ty, tx, ty])
                # Boxes cut by an interior tile edge are partial; the overlapping tile has them whole.
                edge = 2
                cut = ((b[0] <= tx + edge and tx > 0) or (b[1] <= ty + edge and ty > 0) or
                       (b[2] >= tx + tw - edge and tx + tw < w) or (b[3] >= ty + th - edge and ty + th < h))
                if not cut:
                    dets.append(("bumper" if "bumper" in label else "robot", score, b))
        return _nms(dets)


def clean_round(data: Path, src: str, dst: str, max_frac: float = 0.3, iou: float = 0.5,
                min_frames: int = 20) -> tuple[int, int]:
    """Copy label round `src` to `dst` without boxes that recur at the same pixel location (same class,
    IoU > iou) in more than `max_frac` of a match's labelled frames: with a fixed broadcast camera
    these are field structures (alliance-coloured ramps look like robots/bumpers), not robots.
    Returns (boxes kept, boxes removed)."""
    kept = removed = 0
    out = label_dir(data, dst)
    for md in sorted(p for p in label_dir(data, src).iterdir() if p.is_dir()):
        files = sorted(md.glob("*.txt"))
        frames = [read_labels(f) for f in files]
        boxes = [[(c, np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])) for c, x, y, w, h in fr] for fr in frames]
        n = len(files)
        for i, f in enumerate(files):
            keep = []
            for (c, b), raw in zip(boxes[i], frames[i]):
                hits = sum(any(c2 == c and _iou(b, b2) > iou for c2, b2 in boxes[j]) for j in range(n) if j != i)
                if n >= min_frames and hits / (n - 1) > max_frac:
                    removed += 1
                else:
                    keep.append(raw)
                    kept += 1
            write_labels(out / md.name / f.name, keep)
    return kept, removed


def to_yolo(boxes: list[tuple[int, np.ndarray]], size: tuple[int, int]):
    w, h = size
    return [(c, (b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h) for c, b in boxes]


def run_round(data: Path, frames: list[tuple[str, int, Path]], round_name: str, masks,
              detector=None, base_round: str | None = None, keep_conf: float = 0.5) -> list[tuple[str, int, float]]:
    """Label `frames` [(match_key, frame_idx, path)] into `labels/detect/<round_name>/`.
    detector=None -> Grounding DINO bootstrap; else a `Detector`, whose confident boxes are added to
    `base_round`'s labels where they do not overlap them (self-training). Resumable: matches already in
    `uncertainty.csv` are skipped. Returns (match_key, idx, uncertainty), most uncertain first."""
    out_dir = label_dir(data, round_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    unc_file = out_dir / "uncertainty.csv"
    done: dict[tuple[str, int], float] = {}
    if unc_file.exists():
        for line in unc_file.read_text().splitlines():
            mk, idx, u = line.split(",")
            done[(mk, int(idx))] = float(u)
    by_match: dict[str, list[tuple[int, Path]]] = {}
    for mk, idx, path in frames:
        if (mk, idx) not in done:
            by_match.setdefault(mk, []).append((idx, path))
    gd = GroundingDino() if detector is None and by_match else None
    bar = tqdm(total=sum(map(len, by_match.values())), desc=f"autolabel {round_name}", unit="frame")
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
            for idx, im in images:
                fl = detector_labels(im, detector, masks, keep_conf)
                base = label_dir(data, base_round) / mk / f"{idx:06d}.txt" if base_round else None
                if base is not None and base.exists():
                    fl = FrameLabels(merge_boxes(from_yolo(read_labels(base), (im.shape[1], im.shape[0])), fl.boxes),
                                     fl.uncertainty)
                labels.append(fl)
                bar.update(1)
        lines = []
        if gd is None and len(labels) >= 20:
            # Field structures detected in the same place frame after frame are not robots.
            static = suppress_static([[("b" if c == BUMPER_CLS else "r", 1.0, b) for c, b in fl.boxes] for fl in labels],
                                     max_frac=0.3, iou=0.5)
            for fl, kept in zip(labels, static):
                keep_ids = {id(b) for _, _, b in kept}
                fl.boxes = [(c, b) for c, b in fl.boxes if id(b) in keep_ids]
        for (idx, im), fl in zip(images, labels):
            write_labels(out_dir / mk / f"{idx:06d}.txt", to_yolo(fl.boxes, (im.shape[1], im.shape[0])))
            done[(mk, idx)] = fl.uncertainty
            lines.append(f"{mk},{idx},{fl.uncertainty:.4f}\n")
        with unc_file.open("a") as f:
            f.writelines(lines)
    bar.close()
    return sorted(((mk, idx, u) for (mk, idx), u in done.items()), key=lambda t: -t[2])


def from_yolo(boxes, size: tuple[int, int]) -> list[tuple[int, np.ndarray]]:
    w, h = size
    return [(c, np.array([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
            for c, x, y, bw, bh in boxes]


def merge_boxes(base: list[tuple[int, np.ndarray]], extra: list[tuple[int, np.ndarray]],
                iou: float = 0.4) -> list[tuple[int, np.ndarray]]:
    """Base labels plus extra boxes that overlap no base box of the same kind (robot vs bumper)."""
    kind = lambda c: c == BUMPER_CLS  # noqa: E731
    out = list(base)
    for c, b in extra:
        if all(kind(c) != kind(c2) or _iou(b, b2) < iou for c2, b2 in out):
            out.append((c, b))
    return out


def detector_labels(image: np.ndarray, detector, masks, keep_conf: float = 0.5) -> FrameLabels:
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
