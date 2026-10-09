"""Video decoding with timestamps."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    idx: int          # index in the source video
    t_s: float        # seconds from video start
    image: np.ndarray  # BGR


class VideoReader:
    """Iterates frames, optionally subsampled to `process_fps`, within [t_from, t_to)."""

    def __init__(self, path: Path, process_fps: float | None = None,
                 t_from: float = 0.0, t_to: float | None = None):
        self.path = Path(path)
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise IOError(f"cannot open video {self.path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        self.duration_s = self.n_frames / self.fps
        self.step = max(1, round(self.fps / process_fps)) if process_fps else 1
        self.t_from, self.t_to = t_from, t_to

    @property
    def out_fps(self) -> float:
        return self.fps / self.step

    def __iter__(self) -> Iterator[Frame]:
        cap = cv2.VideoCapture(str(self.path))
        start = int(round(self.t_from * self.fps))
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        end = int(self.t_to * self.fps) if self.t_to is not None else None
        idx = start
        try:
            while end is None or idx < end:
                if (idx - start) % self.step:
                    if not cap.grab():
                        break
                else:
                    ok, img = cap.read()
                    if not ok:
                        break
                    yield Frame(idx, idx / self.fps, img)
                idx += 1
        finally:
            cap.release()

    def frame_at(self, t_s: float) -> Frame:
        cap = cv2.VideoCapture(str(self.path))
        idx = int(round(t_s * self.fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        cap.release()
        if not ok:
            raise IOError(f"cannot read frame at {t_s:.2f}s from {self.path}")
        return Frame(idx, idx / self.fps, img)
