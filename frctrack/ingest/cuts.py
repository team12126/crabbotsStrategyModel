"""Scene-cut detection by HSV histogram distance between consecutive frames."""
from __future__ import annotations

import cv2
import numpy as np


def hsv_hist(image: np.ndarray) -> np.ndarray:
    small = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


class CutDetector:
    def __init__(self, threshold: float = 0.45):
        self.threshold = threshold
        self._prev: np.ndarray | None = None

    def __call__(self, image: np.ndarray) -> bool:
        h = hsv_hist(image)
        cut = self._prev is not None and cv2.compareHist(self._prev, h, cv2.HISTCMP_BHATTACHARYYA) > self.threshold
        self._prev = h
        return bool(cut)
