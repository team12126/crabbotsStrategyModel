"""Field keypoints for automatic calibration.

A YOLO detector finds named field points (AprilTag centres and the field config's landmarks, of both
supported seasons): every point is its own class, labelled as a small box centred on it (a pose head with
82 keypoints spread over the frame did not learn to localise them). A camera is then fitted to the
predicted points as to hand-marked ones. Training labels come for free from events that are already calibrated: every frame of their videos
that registers to the event's reference gets all keypoints projected (tags only when they face the camera),
inside the reference's view region.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import yaml

from frctrack.calibration.camera import fit_camera_robust, plausible
from frctrack.calibration.field import Field
from frctrack.calibration.reference import FrameCalibration, ReferenceCalibrator, load_references
from frctrack.ingest.video import VideoReader

log = logging.getLogger(__name__)


def season_points(field: Field) -> dict[str, np.ndarray]:
    """Named 3D points of a season: landmarks (floor) and AprilTag centres."""
    pts = {k: np.array([v[0], v[1], 0.0]) for k, v in field.landmarks.items()}
    pts.update({f"tag{i}": np.array(p[:3], float) for i, p in field.apriltags.items()})
    return pts


def keypoint_names(fields: dict[int, Field]) -> list[str]:
    """Union over seasons, as "<year>:<name>" (the model's keypoint order)."""
    return [f"{y}:{n}" for y in sorted(fields) for n in sorted(season_points(fields[y]))]


def _tag_normal(pose) -> np.ndarray:
    w, x, y, z = pose[3:7]
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])   # R @ [1, 0, 0]


def frame_keypoints(calib: FrameCalibration, field: Field, size: tuple[int, int]) -> dict[str, tuple[float, float]]:
    """Visible keypoints of one registered frame: name -> pixel."""
    pts = season_points(field)
    names = list(pts)
    px = calib.floor.point_to_pixel(np.array([pts[n] for n in names]))
    ok = calib.usable(px) & (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] < size[0]) & (px[:, 1] < size[1])
    cam = calib.ref.camera.position()
    out = {}
    for n, p, k in zip(names, px, ok):
        if not k:
            continue
        if n.startswith("tag"):
            pose = field.apriltags[int(n[3:])]
            if float(_tag_normal(pose) @ (cam - np.array(pose[:3]))) <= 0.2 * np.linalg.norm(cam - np.array(pose[:3])):
                continue                                  # faces away or nearly edge-on
        out[n] = (float(p[0]), float(p[1]))
    return out


BOX = 0.02          # keypoint box side, fraction of the image width


def build_dataset(data: Path, out: Path, events: dict[str, tuple[Path, Field, list]], names: list[str],
                  val_events: set[str], every_s: float = 2.0, cal_cfg=None) -> Path:
    """YOLO detection dataset: one class per keypoint name, a BOX-sized box centred on each visible point."""
    index = {n: i for i, n in enumerate(names)}
    n_img = {"train": 0, "val": 0}
    for ev, (video, field, masks) in events.items():
        refs = load_references(data, ev)
        if not refs:
            continue
        split = "val" if ev in val_events else "train"
        cal = ReferenceCalibrator(refs, cal_cfg, masks)
        for f in VideoReader(video, process_fps=1.0 / every_s):
            c = cal.update(f.image, True)
            if not c.valid:
                continue
            h, w = f.image.shape[:2]
            kp = frame_keypoints(c, field, (w, h))
            if len(kp) < 6:
                continue
            bw, bh = BOX, BOX * w / h
            stem = f"{ev}_{int(f.t_s * 10):06d}"
            img = out / "images" / split / f"{stem}.jpg"
            img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img), f.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            lab = out / "labels" / split / f"{stem}.txt"
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text("".join(f"{index[f'{field.year}:{n}']} {u / w:.6f} {v / h:.6f} {bw:.6f} {bh:.6f}\n"
                                   for n, (u, v) in kp.items()))
            n_img[split] += 1
        log.info("%s: %s", ev, n_img)
    yml = out / "data.yaml"
    yml.write_text(yaml.safe_dump({"path": str(out), "train": "images/train", "val": "images/val",
                                   "names": dict(enumerate(names))}))
    return yml


def predict(model, images: list[np.ndarray], names: list[str], year: int, min_conf: float = 0.5) -> dict[str, np.ndarray]:
    """Median pixel of each of `year`'s keypoints over images (the most confident box per keypoint class).
    Class names come from the model itself when it has them (seasons may have been added since training)."""
    if getattr(model, "names", None):
        names = [model.names[i] for i in range(len(model.names))]
    acc: dict[str, list] = {}
    for r in model.predict(images, verbose=False, conf=min_conf, imgsz=1280):
        best: dict[int, tuple[float, np.ndarray]] = {}
        for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
            if c not in best or s > best[c][0]:
                best[c] = (float(s), (b[:2] + b[2:]) / 2)
        for c, (_, p) in best.items():
            y, _, name = names[c].partition(":")
            if int(y) == year:
                acc.setdefault(name, []).append(p)
    return {n: np.median(np.array(v), axis=0) for n, v in acc.items() if len(v) >= max(1, len(images) // 3)}


def main_view_bottom(image: np.ndarray, lowest_point: float, min_frac: float = 0.55) -> float | None:
    """Row where the main camera view ends in a composite broadcast frame, read from the panel seam below it
    (a step across most of the width) between the lowest field point and 70% of the height. None without one."""
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
    h = g.shape[0]
    step = np.r_[0.0, 0.0, (np.abs(g[2:] - g[:-2]) > 18).mean(axis=1)]   # share of columns stepping at each row
    lo, hi = int(max(lowest_point + 4, 0.58 * h)), int(0.70 * h)
    if hi <= lo:
        return None
    y = lo + int(np.argmax(step[lo:hi + 1]))
    if step[y] < min_frac:
        return None
    first = max(lo, y - 30)                          # panels split by a border strip: the view ends at its top
    above = step[first:max(first, y - 17)]
    if len(above) and above.max() >= 0.8 * step[y]:
        y = first + int(np.argmax(above))
    return float(y)


def fit_from_keypoints(points: dict[str, np.ndarray], field: Field, size: tuple[int, int],
                       image: np.ndarray | None = None):
    """Camera from predicted keypoints. Returns (camera, rms px, region polygon) or None. `image` (a frame of
    the broadcast) lets the main view's bottom edge be read from its panel seam."""
    if len(points) < 6:
        return None
    w, h = size
    # The principal point is the view's centre: the whole frame, unless no keypoint reaches the lower 30%
    # of it (composite layouts with inset views below the main camera view). There the view ends at the
    # panel seam; without a visible seam, just below the lowest keypoint (which can cut off the near field).
    ys = np.array([p[1] for p in points.values()])
    seam = main_view_bottom(image, float(ys.max())) if image is not None else None
    bottom = seam or (float(h) if ys.max() > 0.7 * h else float(min(h, ys.max() + 0.05 * h)))
    region = [[0, 0], [w, 0], [w, bottom], [0, bottom]]
    try:
        cam, rms, _ = fit_camera_robust({k: v.tolist() for k, v in points.items()}, season_points(field), {},
                                        (w / 2, bottom / 2), width_px=float(w))
    except ValueError:
        return None
    return (cam, rms, region) if plausible(cam) else None
