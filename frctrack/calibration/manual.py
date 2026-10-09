"""Manual calibration: mark 4+ known field landmarks on a frame to make a reference view.
Points sampled along known field lines (centre line, sidelines, alliance walls) can be given
in the JSON form and are usually more accurate than single landmarks.

Interactive: an OpenCV window shows the frame; press a digit/letter to choose the landmark
listed in the console, click its location, `r` then clicks to outline the calibrated view's
region (Enter to finish), `u` undo, `s` save, `q` quit. Non-interactive: pass a JSON file
{"points": {landmark: [x, y]}, "region": [[x, y], ...]}.
"""
from __future__ import annotations

import json
import string
from pathlib import Path

import cv2
import numpy as np

from frctrack.calibration.field import Field
from frctrack.calibration.reference import Reference, save_reference

KEYS = string.digits + string.ascii_lowercase.replace("q", "").replace("r", "").replace("s", "").replace("u", "")


def snap_line(image: np.ndarray, approx: list[list[float]], mode: str, band_px: int = 6,
              samples: int = 24) -> list[list[float]]:
    """Refine a roughly clicked polyline onto the image feature it follows: the brightest ridge
    across it ("peak", for tape lines) or the strongest intensity step ("edge", for carpet
    boundaries). Returns points sampled along the snapped line."""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    pts = np.asarray(approx, float)
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        d = (b - a) / max(1e-6, np.linalg.norm(b - a))
        n = np.array([-d[1], d[0]])
        offs = np.arange(-band_px, band_px + 1, 0.5)
        for t in np.linspace(0, 1, samples, endpoint=False):
            c = a + t * (b - a)
            prof = np.array([cv2.getRectSubPix(gray, (1, 1), tuple((c + o * n).astype(np.float32)))[0, 0] for o in offs])
            score = prof if mode == "peak" else np.abs(np.gradient(prof))
            k = int(np.argmax(score))
            if 0 < k < len(offs) - 1 and score[k] > np.median(score) + 4:
                out.append((c + offs[k] * n).tolist())
    if len(out) < 4:
        return [list(map(float, p)) for p in approx]
    # Drop outliers relative to a straight line through the snapped samples.
    arr = np.array(out)
    cen = arr.mean(axis=0)
    _, _, vt = np.linalg.svd(arr - cen)
    dist = np.abs((arr - cen) @ np.array([-vt[0, 1], vt[0, 0]]))
    keep = dist <= max(1.0, 2.5 * np.median(dist))
    return arr[keep].tolist()


def overlay(image: np.ndarray, floor, field: Field, color=(0, 255, 255)) -> np.ndarray:
    """Project the field model (boundary, centre line, obstacles, landmarks) onto the image
    through a `FloorMap`."""
    out = image.copy()

    def poly(pts_m, c, closed=True):
        pts_m = np.asarray(pts_m, float)
        segs = zip(pts_m, np.roll(pts_m, -1, axis=0)) if closed else zip(pts_m[:-1], pts_m[1:])
        dense = np.array([a + t * (b - a) for a, b in segs for t in np.linspace(0, 1, 40)])
        cv2.polylines(out, [floor.to_pixel(dense).astype(np.int32)], False, c, 1, cv2.LINE_AA)

    L, W = field.length, field.width
    poly([[0, 0], [L, 0], [L, W], [0, W]], color)
    poly([[L / 2, 0], [L / 2, W]], color, closed=False)
    for name, p in field.obstacles.items():
        poly(p, (0, 0, 255) if "red" in name else (255, 120, 0))
    for u, v in floor.to_pixel(np.array(list(field.landmarks.values()))):
        cv2.circle(out, (int(u), int(v)), 3, (0, 255, 0), -1)
    return out


def from_file(data: Path, event_key: str, name: str, image: np.ndarray, field: Field, points_file: Path | None,
              auto_points: dict[str, list[float]] | None = None, region=None, max_rms_px: float = 8.0) -> Reference:
    """{"points": {landmark: [u, v]}, "lines": {"x=8.27": {"pts": [[u, v], ...], "snap": "peak"|"edge"|null}},
    "region": [[u, v], ...]}. Line points are snapped to the image feature unless snap is null.
    `auto_points` (detected tag corners) take precedence over hand-marked points of the same tag."""
    spec = json.loads(Path(points_file).read_text()) if points_file else {}
    auto_points = auto_points or {}
    auto_tags = {k.split("_")[0] for k in auto_points}
    points = {k: v for k, v in spec.get("points", {}).items() if k.split("_")[0] not in auto_tags}
    points.update(auto_points)
    lines = {}
    for key, ln in (spec.get("lines") or {}).items():
        if isinstance(ln, dict):
            lines[key] = snap_line(image, ln["pts"], ln["snap"]) if ln.get("snap") else ln["pts"]
        else:
            lines[key] = ln
    return save_reference(data, event_key, name, image, points, field.points3d,
                          spec.get("region", region), lines, max_rms_px)


def interactive(data: Path, event_key: str, name: str, image: np.ndarray, field: Field) -> Reference | None:
    names = list(field.landmarks)
    for k, n in zip(KEYS, names):
        print(f"  [{k}] {n} {field.landmarks[n].tolist()}")
    state = {"current": None, "points": {}, "region": [], "region_mode": False}

    def on_mouse(event, x, y, *_):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if state["region_mode"]:
            state["region"].append([float(x), float(y)])
        elif state["current"] is not None:
            state["points"][state["current"]] = [float(x), float(y)]
            print(f"{state['current']} -> ({x}, {y})")

    win = "calibrate"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = image.copy()
        for n, (x, y) in state["points"].items():
            cv2.circle(vis, (int(x), int(y)), 4, (0, 255, 255), -1)
            cv2.putText(vis, n, (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        if state["region"]:
            cv2.polylines(vis, [np.array(state["region"], np.int32)], True, (0, 255, 0), 1)
        cv2.putText(vis, f"landmark: {state['current']}  region mode: {state['region_mode']}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF
        ch = chr(key) if key < 255 else ""
        if ch == "q":
            cv2.destroyWindow(win)
            return None
        if ch == "s" and len(state["points"]) >= 4:
            cv2.destroyWindow(win)
            ref = save_reference(data, event_key, name, image, state["points"], field.points3d,
                                 state["region"] or None)
            print(f"saved {name}: rms {ref.rms_px:.2f}px")
            return ref
        if ch == "u" and state["points"]:
            state["points"].pop(list(state["points"])[-1])
        elif ch == "r":
            state["region_mode"], state["region"] = True, []
        elif key == 13:
            state["region_mode"] = False
        elif ch in KEYS[:len(names)]:
            state["current"] = names[KEYS.index(ch)]
