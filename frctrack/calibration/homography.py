"""Projective helpers shared by calibration code."""
from __future__ import annotations

import numpy as np


def apply(H: np.ndarray, pts) -> np.ndarray:
    """Apply a 3x3 projective transform to (N, 2) points."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def parse_line(key: str) -> tuple[int, float]:
    """Field line key 'x=8.27' / 'y=0' -> (axis, value)."""
    axis, _, value = key.partition("=")
    if axis not in ("x", "y"):
        raise ValueError(f"bad line key {key!r}")
    return (0 if axis == "x" else 1), float(value)
