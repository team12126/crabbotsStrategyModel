"""Temporal pseudo-labels from full videos.

The detector runs at low confidence (with test-time augmentation) on every `step`-th frame of the
calibrated main view. Detections are linked into tubes by IoU; tubes that are long and confident
enough are robots: their boxes (including ones interpolated across short gaps where the detector
missed) become labels, while isolated or never-confident detections are dropped. Frames are
sampled from the tubes at `out_fps` and written as a video-frame label round.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from frctrack.detection.dataset import BUMPER_CLS, image_dir, label_dir, write_labels
from frctrack.detection.infer import _iou


@dataclass
class Tube:
    cls: int
    frames: list[int] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)
    confs: list[float] = field(default_factory=list)
    classes: list[int] = field(default_factory=list)

    @property
    def label(self) -> int:
        """Majority class (robot tubes may flicker between red and blue)."""
        return int(np.bincount(self.classes).argmax()) if self.classes else self.cls

    def box_at(self, f: int) -> np.ndarray | None:
        """Box at frame f: observed, or linearly interpolated inside the tube."""
        if f < self.frames[0] or f > self.frames[-1]:
            return None
        i = int(np.searchsorted(self.frames, f))
        if self.frames[i] == f:
            return self.boxes[i]
        f0, f1 = self.frames[i - 1], self.frames[i]
        w = (f - f0) / (f1 - f0)
        return (1 - w) * self.boxes[i - 1] + w * self.boxes[i]


def link(dets_by_frame: list[tuple[int, list[tuple[int, float, np.ndarray]]]], max_gap: int,
         iou_min: float = 0.3) -> list[Tube]:
    """Greedy IoU linking of (frame, [(cls, conf, box)]) into tubes; robots of either alliance and
    bumpers are linked separately (class-agnostic within robots)."""
    tubes: list[Tube] = []
    active: list[Tube] = []
    for f, dets in dets_by_frame:
        active = [t for t in active if f - t.frames[-1] <= max_gap]
        used = set()
        for t in sorted(active, key=lambda t: -np.mean(t.confs)):
            best, bi = iou_min, None
            for j, (c, s, b) in enumerate(dets):
                if j in used or (c == BUMPER_CLS) != (t.cls == BUMPER_CLS):
                    continue
                v = _iou(t.boxes[-1], b)
                if v > best:
                    best, bi = v, j
            if bi is not None:
                c, s, b = dets[bi]
                t.frames.append(f), t.boxes.append(b), t.confs.append(s), t.classes.append(c)
                used.add(bi)
        for j, (c, s, b) in enumerate(dets):
            if j not in used:
                t = Tube(c, [f], [b], [s], [c])
                tubes.append(t)
                active.append(t)
    return tubes


def good_tubes(tubes: list[Tube], fps: float, min_s: float = 1.0, mean_conf: float = 0.3,
               max_conf: float = 0.5) -> list[Tube]:
    out = []
    for t in tubes:
        dur = (t.frames[-1] - t.frames[0]) / fps
        if dur >= min_s and np.mean(t.confs) >= mean_conf and max(t.confs) >= max_conf:
            out.append(t)
    return out


def mine_video(video: Path, detector, usable, out_round: str, data: Path, match_key: str, t_from: float,
               t_to: float, step: int = 3, out_fps: float = 1.0, conf: float = 0.15, masks=()) -> int:
    """Run the miner on [t_from, t_to] of `video`; `usable(frame_idx, image, boxes)` returns a mask of
    boxes in the calibrated main view. Writes labels + images for frames sampled at `out_fps`."""
    from frctrack.detection.autolabel import in_masks

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    f0, f1 = int(t_from * fps), int(t_to * fps)
    dets_by_frame, images = [], {}
    sample_every = max(step, int(round(fps / out_fps)) // step * step)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for f in range(f0, f1):
        ok = cap.grab()
        if not ok:
            break
        if (f - f0) % step:
            continue
        ok, im = cap.retrieve()
        r = detector.raw([im])[0].boxes
        size = (im.shape[1], im.shape[0])
        dets = [(int(c), float(s), b) for c, s, b in zip(r.cls.cpu().numpy(), r.conf.cpu().numpy(), r.xyxy.cpu().numpy())
                if s >= conf and not in_masks(b, size, masks)]
        keep = usable(f, im, [d[2] for d in dets]) if dets else []
        dets = [d for d, k in zip(dets, keep) if k]
        dets_by_frame.append((f, dets))
        if (f - f0) % sample_every == 0:
            images[f] = im
    tubes = good_tubes(link(dets_by_frame, max_gap=int(round(fps))), fps)
    n = 0
    for f, im in images.items():
        boxes = []
        for t in tubes:
            b = t.box_at(f)
            if b is not None:
                boxes.append((t.label, b))
        h, w = im.shape[:2]
        yolo = [(c, (b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h) for c, b in boxes]
        write_labels(label_dir(data, out_round) / match_key / f"{f:06d}.txt", yolo)
        img = image_dir(data, out_round) / match_key / f"{f:06d}.jpg"
        img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        n += 1
    return n


def mine_confirmed(run_dir: Path, video: Path, regions: dict[str, np.ndarray], out_round: str, data: Path,
                   per_match: int = 40, min_gap_s: float = 1.0, fill: int = 114, min_conf: float = 0.3,
                   max_overlap: float = 0.5, max_interp_s: float = 0.4, max_interp: int = 3,
                   avoid: frozenset[int] = frozenset()) -> int:
    """Training frames from a finished run: frames where all six robots are matched to detections
    (so the label set is complete). Each matched detection - including low-confidence ones the
    tracker confirmed by physics and identity - becomes a robot box of its track's alliance, with its
    bumper box when present. Pixels outside the calibrated main view (insets, crowd) are filled grey,
    so robots there are neither labelled nor negatives. A robot the detector missed for at most
    `max_interp_s`, detected before and after within the same tracklet (same robot, no re-acquisition),
    gets the box interpolated between those detections - these are the hard examples - with at most
    `max_interp` such boxes per frame. Frames are skipped when a detected box is below `min_conf` or two
    robot boxes overlap (IoU > `max_overlap`: likely a duplicate on one robot, which means another robot
    went unlabelled). `regions`: reference name -> view polygon."""
    import json

    import pandas as pd

    from frctrack.calibration.homography import apply

    t = pd.read_parquet(run_dir / "tracks.parquet")
    regs = json.loads((run_dir / "homography.json").read_text())["registrations"]
    if not regs:
        return 0
    reg_frames = np.array([r["frame"] for r in regs])
    fps = json.loads((run_dir / "run_meta.json").read_text())["fps"]
    cols = ["box_x1", "box_y1", "box_x2", "box_y2"]
    bcols = ["bumper_x1", "bumper_y1", "bumper_x2", "bumper_y2"]
    t = t.sort_values(["track_id", "frame"]).reset_index(drop=True)
    t["interp"] = False
    gap_max = int(round(max_interp_s * fps))
    for _, g in t.groupby("track_id"):
        det = g.index[g["box_x1"].notna()].to_numpy()
        for a, b in zip(det[:-1], det[1:]):
            n_gap = b - a - 1
            if n_gap < 1 or n_gap > gap_max or t.at[a, "tracklet"] != t.at[b, "tracklet"] or t.loc[a + 1:b, "reacquired"].any():
                continue
            w = np.arange(1, n_gap + 1)[:, None] / (n_gap + 1)
            t.loc[a + 1:b - 1, cols] = (1 - w) * t.loc[a, cols].to_numpy(float) + w * t.loc[b, cols].to_numpy(float)
            t.loc[a + 1:b - 1, "interp"] = True
            if bcols[0] in t and np.isfinite(t.loc[[a, b], bcols].to_numpy(float)).all():
                t.loc[a + 1:b - 1, bcols] = (1 - w) * t.loc[a, bcols].to_numpy(float) + w * t.loc[b, bcols].to_numpy(float)
    m = t[t["box_x1"].notna()]
    ok = []
    for f, g in m.groupby("frame"):
        if len(g) != 6 or g["interp"].sum() > max_interp:
            continue
        det_conf = g.loc[~g["interp"], "box_conf"] if "box_conf" in g else pd.Series(dtype=float)
        if len(det_conf) and det_conf.min() < min_conf:
            continue
        B = g[cols].to_numpy()
        if all(_iou(B[i], B[j]) <= max_overlap for i in range(6) for j in range(i + 1, 6)):
            ok.append(f)
    complete = np.array(ok, int)
    if avoid:                                        # frames of this match already labelled in an earlier round
        av = np.array(sorted(avoid))
        complete = np.array([f for f in complete if np.abs(av - f).min() >= min_gap_s * fps], int)
    picked, last = [], -1e9
    for f in complete:                               # spread in time
        if f - last >= min_gap_s * fps:
            picked.append(int(f))
            last = f
    if len(picked) > per_match:
        picked = [picked[i] for i in np.linspace(0, len(picked) - 1, per_match).round().astype(int)]
    cap = cv2.VideoCapture(str(video))
    n = 0
    for f in picked:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            continue
        reg = regs[int(np.abs(reg_frames - f).argmin())]
        poly = apply(np.linalg.inv(np.array(reg["M"])), regions[reg["ref"]]).astype(np.int32)
        mask = np.zeros(im.shape[:2], np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        im[mask == 0] = fill
        h, w = im.shape[:2]
        rows = t[(t["frame"] == f) & t["box_x1"].notna()]
        yolo = []
        for r in rows.itertuples():
            boxes = [(0 if r.alliance == "red" else 1, (r.box_x1, r.box_y1, r.box_x2, r.box_y2))]
            if "bumper_x1" in rows.columns and np.isfinite(r.bumper_x1):
                boxes.append((BUMPER_CLS, (r.bumper_x1, r.bumper_y1, r.bumper_x2, r.bumper_y2)))
            yolo += [(c, (b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h)
                     for c, b in boxes]
        write_labels(label_dir(data, out_round) / run_dir.name / f"{f:06d}.txt", yolo)
        img = image_dir(data, out_round) / run_dir.name / f"{f:06d}.jpg"
        img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        n += 1
    return n
