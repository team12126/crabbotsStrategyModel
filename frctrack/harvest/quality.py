"""Automatic quality tiering of harvested footage."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from frctrack.config import QualityConfig

_SHARP_H = 360


def sharpness(path: Path) -> float:
    """Variance of the Laplacian at a fixed 360p height, so values are comparable across resolutions."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    h, w = img.shape
    img = cv2.resize(img, (max(1, round(w * _SHARP_H / h)), _SHARP_H), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def tier_from_resolution(height: int | None, median_sharpness: float, q: QualityConfig) -> str:
    if not height or height < q.tier_b_min_h or median_sharpness < q.min_sharpness:
        return "tier_c"
    return "tier_a" if height >= q.tier_a_min_h else "tier_b"


def median(values: list[float]) -> float:
    return float(np.median(values)) if values else 0.0
