"""Image-to-image registration against a calibrated reference view.

Broadcast cameras pan/zoom about a fixed centre and composite layouts scale the main view into a
panel; both are image homographies, so a frame's pixel->field map is H_ref @ M where M maps the
frame onto the reference image. M is estimated from SIFT matches on static scenery (stands,
field structures) with RANSAC; frames from other cameras simply fail to register.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frctrack.calibration.homography import apply

WORK_W = 640   # features are computed at this width for speed


def _mask(size: tuple[int, int], masks) -> np.ndarray:
    w, h = size
    m = np.full((h, w), 255, np.uint8)
    for x, y, mw, mh in masks:
        m[int(y * h):int((y + mh) * h), int(x * w):int((x + mw) * w)] = 0
    return m


@dataclass
class Registration:
    M: np.ndarray        # frame pixels -> reference pixels
    inliers: int
    inlier_ratio: float


class Registrar:
    def __init__(self, ref_image: np.ndarray, masks=(), n_features: int = 3000, min_inliers: int = 40):
        self.size = (ref_image.shape[1], ref_image.shape[0])
        self.scale = WORK_W / self.size[0]
        self.masks = masks
        self.min_inliers = min_inliers
        self.sift = cv2.SIFT_create(nfeatures=n_features)
        self.matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 50})
        self.ref_kp, self.ref_desc = self._features(ref_image)

    def _features(self, image: np.ndarray):
        small = cv2.resize(image, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mask = _mask((small.shape[1], small.shape[0]), self.masks)
        kp, desc = self.sift.detectAndCompute(gray, mask)
        pts = np.array([k.pt for k in kp], dtype=np.float32) / self.scale if kp else np.zeros((0, 2), np.float32)
        return pts, desc

    def __call__(self, image: np.ndarray) -> Registration | None:
        pts, desc = self._features(image)
        if desc is None or self.ref_desc is None or len(pts) < self.min_inliers:
            return None
        pairs = self.matcher.knnMatch(desc, self.ref_desc, k=2)
        good = [m for m, *rest in pairs if rest and m.distance < 0.75 * rest[0].distance]
        if len(good) < self.min_inliers:
            return None
        src = pts[[m.queryIdx for m in good]]
        dst = self.ref_kp[[m.trainIdx for m in good]]
        M, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0, maxIters=4000, confidence=0.999)
        if M is None:
            return None
        n = int(inl.sum())
        if n < self.min_inliers or not _plausible(M, self.size):
            return None
        return Registration(M, n, n / len(good))


def _plausible(M: np.ndarray, size: tuple[int, int]) -> bool:
    """Reject degenerate warps: the frame corners must map to a convex quad of sane area."""
    w, h = size
    quad = apply(M, np.array([[0, 0], [w, 0], [w, h], [0, h]], float)).astype(np.float32)
    if not cv2.isContourConvex(quad):
        return False
    area = cv2.contourArea(quad) / (w * h)
    return 0.05 < area < 20


def in_reference(M: np.ndarray, pts_px: np.ndarray, size: tuple[int, int], masks=()) -> np.ndarray:
    """Which frame points land inside the reference image (and outside its overlay masks)."""
    q = apply(M, pts_px)
    w, h = size
    ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    for x, y, mw, mh in masks:
        ok &= ~((q[:, 0] >= x * w) & (q[:, 0] < (x + mw) * w) & (q[:, 1] >= y * h) & (q[:, 1] < (y + mh) * h))
    return ok
