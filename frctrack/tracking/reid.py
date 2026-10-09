"""Appearance embeddings for association (v1: HSV colour histogram of the robot body)."""
from __future__ import annotations

import cv2
import numpy as np


def hsv_embedding(image: np.ndarray, robot_xyxy: np.ndarray, bumper_xyxy: np.ndarray | None) -> np.ndarray | None:
    """L2-normalised 8x4x4 HSV histogram of the robot crop with the bumper band masked out
    (bumpers are alliance-coloured and identical within an alliance)."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = np.clip(np.round(robot_xyxy).astype(int), 0, [w, h, w, h])
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = image[y1:y2, x1:x2]
    mask = np.full(crop.shape[:2], 255, np.uint8)
    if bumper_xyxy is not None:
        by1 = int(max(0, bumper_xyxy[1] - y1))
        mask[by1:, :] = 0
    if mask.sum() == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    n = np.linalg.norm(hist)
    return hist / n if n > 0 else None


def cosine_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """0 = identical, 1 = orthogonal; 0.5 (neutral) when either is unknown."""
    if a is None or b is None:
        return 0.5
    return float(1.0 - np.clip(a @ b, -1.0, 1.0))
