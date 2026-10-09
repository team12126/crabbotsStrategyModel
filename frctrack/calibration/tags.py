"""Automatic AprilTag observations for calibration.

Field AprilTags (36h11, poses in the WPILib layout) are detected on upscaled frames sampled across
a video. With a static broadcast camera each tag's corners are stable, so per-tag medians over many
frames give sub-pixel observations; tags whose corners move (camera pan, occlusion) are dropped.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CORNERS = ("bl", "br", "tr", "tl")     # pupil_apriltags order: counter-clockwise from bottom-left


@dataclass
class TagObservation:
    tag_id: int
    corners: np.ndarray       # (4, 2) median pixel corners, CORNERS order
    n_frames: int
    spread_px: float          # median absolute deviation of the corners across frames


ARUCO_TO_PUPIL = [1, 0, 3, 2]          # OpenCV's AprilTag corner order -> CORNERS order


class TagDetector:
    """pupil_apriltags plus OpenCV's ArUco AprilTag decoder (they find different small tags)."""

    def __init__(self, scales=(2, 3), threads: int = 8):
        from pupil_apriltags import Detector

        self.scales = scales
        self._det = Detector(families="tag36h11", nthreads=threads, quad_decimate=1.0, refine_edges=1,
                             decode_sharpening=0.5)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._aruco = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)

    def __call__(self, image: np.ndarray, valid_ids: set[int] | None = None,
                 min_margin: float = 30.0) -> dict[int, list[np.ndarray]]:
        """tag id -> list of (4, 2) corner estimates in original pixels (one per detector/scale)."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found: dict[int, list[np.ndarray]] = {}
        for s in self.scales:
            g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s != 1 else gray
            for r in self._det.detect(g):
                if r.hamming == 0 and r.decision_margin >= min_margin and (valid_ids is None or r.tag_id in valid_ids):
                    found.setdefault(r.tag_id, []).append(np.asarray(r.corners, float) / s)
            corners, ids, _ = self._aruco.detectMarkers(g)
            for c, tid in zip(corners if ids is not None else [], ids.ravel() if ids is not None else []):
                if valid_ids is None or int(tid) in valid_ids:
                    found.setdefault(int(tid), []).append(c[0][ARUCO_TO_PUPIL].astype(float) / s)
        return found


def observe(frames: list[np.ndarray], detector: TagDetector, valid_ids: set[int], region=None,
            min_frames: int = 3, max_spread_px: float = 1.5) -> list[TagObservation]:
    """Median tag corners over `frames`; keeps tags seen in >= min_frames with stable corners."""
    seen: dict[int, list[np.ndarray]] = {}
    poly = None if region is None else np.asarray(region, np.float32)
    for img in frames:
        for tid, cs in detector(img, valid_ids).items():
            for c in cs:
                if poly is None or cv2.pointPolygonTest(poly, tuple(map(float, c.mean(axis=0))), False) >= 0:
                    seen.setdefault(tid, []).append(c)
    out = []
    for tid, cs in seen.items():
        if len(cs) < min_frames:
            continue
        arr = np.stack(cs)
        med = np.median(arr, axis=0)
        dev = np.linalg.norm(arr - med, axis=2)
        keep = (dev.max(axis=1) <= 3 * max_spread_px)
        if keep.sum() < min_frames:
            continue
        med = np.median(arr[keep], axis=0)
        spread = float(np.median(np.linalg.norm(arr[keep] - med, axis=2)))
        if spread <= max_spread_px:
            out.append(TagObservation(tid, med, int(keep.sum()), spread))
    return sorted(out, key=lambda o: o.tag_id)


def as_points(obs: list[TagObservation]) -> dict[str, list[float]]:
    """Calibration point dict: tag<id>_<corner> -> pixel."""
    return {f"tag{o.tag_id}_{name}": o.corners[i].tolist() for o in obs for i, name in enumerate(CORNERS)}
