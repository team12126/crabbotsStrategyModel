"""Find field tags that are too small to decode, by their expected appearance.

With a camera that is roughly right, a tag facing it should look like its printed pattern warped into a
known quad. Searching the median view (robots removed) around that spot places tags at the ends of the
field, which pin down the lens distortion and which the decoder cannot read at broadcast resolution.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frctrack.calibration.camera import Camera, _quat_to_R, fit_camera_robust, tag_points

_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
_UP = 3                                      # search on a 3x enlarged image
_SRC = np.array([[0, 0], [199, 0], [199, 199], [0, 199]], np.float32)   # template corners: TL TR BR BL
_ORDER = [1, 0, 3, 2]                        # ... are the tag's br, bl, tl, tr (tag_points order bl br tr tl)


@dataclass
class TagMatch:
    tag_id: int
    centre: np.ndarray       # pixel
    score: float             # normalised correlation with the expected appearance
    margin: float            # score minus the best score elsewhere in the search window
    side_px: float


def median_view(frames: list[np.ndarray], reference: np.ndarray, register) -> np.ndarray:
    """The reference's view without the robots: frames registered to it, then the per-pixel median."""
    h, w = reference.shape[:2]
    warped = []
    for f in frames:
        r = register(f)
        if r is not None:
            warped.append(cv2.warpPerspective(f, r.M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0))
    if len(warped) < 8:
        return reference
    return np.median(np.stack(warped), axis=0).astype(np.uint8)


def _template(tag_id: int) -> np.ndarray:
    m = cv2.aruco.generateImageMarker(_DICT, tag_id, 160)                      # 8 cells of 20 px
    m = cv2.copyMakeBorder(m, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)  # and its white surround
    return cv2.GaussianBlur(m, (0, 0), 3)


def _match(gray_up: np.ndarray, quad: np.ndarray, tag_id: int, search_px: int):
    """Best (score, margin, centre) of the tag expected at `quad` (padded square, bl br tr tl)."""
    template = _template(tag_id)
    best = None
    for scale in (0.75, 0.87, 1.0, 1.15, 1.32):
        dst = ((quad - quad.mean(0)) * scale + quad.mean(0))[_ORDER] * _UP
        lo = np.floor(dst.min(0))
        size = (np.ceil(dst.max(0)) - lo + 1).astype(int)
        if size.min() < 12:
            continue
        H = cv2.getPerspectiveTransform(_SRC, (dst - lo).astype(np.float32))
        patch = cv2.warpPerspective(template, H, tuple(map(int, size)), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.full_like(template, 255), H, tuple(map(int, size)), flags=cv2.INTER_NEAREST)
        x0, y0 = np.maximum((lo - search_px * _UP).astype(int), 0)
        x1, y1 = (lo + size + search_px * _UP).astype(int)
        win = gray_up[y0:y1, x0:x1]
        if win.shape[0] <= size[1] or win.shape[1] <= size[0]:
            continue
        res = cv2.matchTemplate(win, patch, cv2.TM_CCOEFF_NORMED, mask=mask)
        res[~np.isfinite(res) | (res > 1.001)] = -1.0                      # flat windows divide by zero
        _, score, _, loc = cv2.minMaxLoc(res)
        if best is None or score > best[0]:
            cv2.circle(res, loc, int(max(size) * 0.6), -1.0, -1)
            centre = (np.array([x0 + loc[0], y0 + loc[1]]) + (dst - lo).mean(0)) / _UP
            best = (float(score), float(score - res.max()), centre)
    return best


def search_tags(image: np.ndarray, camera: Camera, tags: dict[int, list[float]], region: np.ndarray,
                search_px: int = 70, min_side_px: float = 5.0, min_score: float = 0.6,
                min_margin: float = 0.08) -> list[TagMatch]:
    """The tags found near where `camera` expects them, inside `region` (polygon of the calibrated view)."""
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=_UP, fy=_UP, interpolation=cv2.INTER_CUBIC)
    points, position = tag_points(tags), camera.position()
    poly = np.asarray(region, np.float32)
    lo, hi = poly.min(0), poly.max(0)
    found = []
    for tag_id, pose in sorted(tags.items()):
        centre = np.array(pose[:3], float)
        normal = _quat_to_R(*pose[3:]) @ np.array([1.0, 0.0, 0.0])
        view = position - centre
        if normal @ view / np.linalg.norm(view) < 0.2:           # faces away, or seen edge-on
            continue
        corners = np.stack([points[f"tag{tag_id}_{k}"] for k in ("bl", "br", "tr", "tl")])
        quad = camera.project(centre + (corners - centre) * 1.25)
        side = float(np.linalg.norm(quad[0] - quad[1]))
        expected = np.clip(quad.mean(0), lo + 1, hi - 1)          # a wrong camera may put an edge tag outside
        if side < min_side_px or np.abs(expected - quad.mean(0)).max() > search_px / 2 \
                or cv2.pointPolygonTest(poly, (float(expected[0]), float(expected[1])), False) < 0:
            continue
        best = _match(gray, quad, tag_id, search_px)
        if best and best[0] >= min_score and best[1] >= min_margin:
            found.append(TagMatch(tag_id, best[2], best[0], best[1], side))
    # two tags cannot be at one spot: a faint one latching onto its neighbour loses
    kept: list[TagMatch] = []
    for m in sorted(found, key=lambda m: -m.score):
        if all(np.linalg.norm(m.centre - k.centre) > 0.8 * max(m.side_px, k.side_px) for k in kept):
            kept.append(m)
    return sorted(kept, key=lambda m: m.tag_id)


def refine(image: np.ndarray, camera: Camera, tags: dict[int, list[float]], known3d: dict[str, np.ndarray],
           region: np.ndarray, rounds: int = 3, min_tags: int = 8, min_spread: float = 0.6,
           max_rms_px: float = 3.0) -> tuple[Camera, float, dict[str, list[float]]] | None:
    """Search for the tags and refit the camera to them, a few times over (a better camera expects them
    more exactly). None unless enough tags, spread over the view, agree on one camera."""
    poly = np.asarray(region, float)
    centre = tuple(((poly.min(0) + poly.max(0)) / 2).tolist())
    width = float(np.ptp(poly[:, 0]))
    best = None
    for _ in range(rounds):
        found = {f"tag{m.tag_id}": m.centre.tolist() for m in search_tags(image, camera, tags, region)}
        if len(found) < min_tags:
            break
        camera, rms, dropped = fit_camera_robust(found, known3d, {}, centre, width_px=width, max_iter=6, fit_centre=True)
        used = {k: v for k, v in found.items() if k not in dropped}
        if len(used) >= min_tags and np.ptp([v[0] for v in used.values()]) >= min_spread * width and rms <= max_rms_px:
            best = (camera, rms, used)
    return best
