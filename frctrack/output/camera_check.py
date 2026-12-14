"""One picture to judge a run's camera set-up by: a frame of the match with the field drawn over it where the
run believes it is. Where the lines miss the real field, the positions of that run are wrong by as much."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from frctrack.calibration.camera import Camera, FloorMap, apply

WHITE, RED, BLUE, DARK = (255, 255, 255), (60, 60, 255), (255, 150, 40), (0, 0, 0)


def _segment(a, b, step_m: float = 0.25) -> np.ndarray:
    """Points every `step_m` from a to b: straight lines bend in a wide lens."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / step_m)))
    return a + (b - a) * np.arange(n + 1)[:, None] / n


def _line(image: np.ndarray, floor: FloorMap, xy: np.ndarray, colour, width: int) -> None:
    px = floor.to_pixel(xy)
    reach = 4 * max(image.shape[:2])                      # far outside the picture the lens model means nothing
    ok = np.isfinite(px).all(axis=1) & (np.abs(px) < reach).all(axis=1)
    runs, run = [], []
    for point, good in zip(px, ok):
        if good:
            run.append(point)
        else:
            runs.append(run)
            run = []
    runs = [np.round(r).astype(np.int32) for r in [*runs, run] if len(r) > 1]
    cv2.polylines(image, runs, False, DARK, width + 3, cv2.LINE_AA)
    cv2.polylines(image, runs, False, colour, width, cv2.LINE_AA)


def draw(image: np.ndarray, floor: FloorMap, field) -> np.ndarray:
    """`field`: the season's Field. Its edge in white (red and blue alliance walls in their colours), the
    structures on it in white."""
    out = image.copy()
    L, W = field.length, field.width
    for poly in field.obstacles.values():
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            _line(out, floor, _segment(a, b), WHITE, 1)
    for a, b, colour in (((0, 0), (L, 0), WHITE), ((0, W), (L, W), WHITE), ((0, 0), (0, W), BLUE), ((L, 0), (L, W), RED)):
        _line(out, floor, _segment(a, b), colour, 2)
    return out


def inside(drawn: np.ndarray, image: np.ndarray, region: np.ndarray | None) -> np.ndarray:
    """`drawn` within the calibrated view (a polygon of frame pixels), `image` elsewhere: a broadcast often shows
    other cameras beside the main one, where these lines would mean nothing."""
    if region is None:
        return drawn
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(region).astype(np.int32)], 1)
    return np.where(mask[..., None] > 0, drawn, image)


def jpeg(run_dir: Path, field, regions: dict[str, np.ndarray] | None = None) -> bytes:
    """The picture for a finished run, from the middle of the part of the video the camera was placed in.
    `regions`: per reference view, the polygon of the calibrated picture, in that reference's pixels."""
    run_dir = Path(run_dir)
    hom = json.loads((run_dir / "homography.json").read_text())
    if hom.get("space") != "field" or not hom.get("registrations"):
        raise ValueError("This match was not placed on the field.")
    cams = {r["name"]: Camera.from_json(r["camera"]) for r in hom["references"]}
    regs = sorted(hom["registrations"], key=lambda r: r["frame"])
    reg = regs[len(regs) // 2]
    video = json.loads((run_dir / "run_meta.json").read_text())["video"]
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(reg["frame"]))
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise ValueError("The match's video is no longer where it was.")
    M = np.array(reg["M"], float)
    region = (regions or {}).get(reg["ref"])
    if region is not None:
        region = apply(np.linalg.inv(M), region)
    shown = inside(draw(image, FloorMap(cams[reg["ref"]], M), field), image, region)
    return cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
