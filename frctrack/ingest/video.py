"""Video decoding with timestamps."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


GPU_DECODE = os.environ.get("FRCTRACK_GPU_DECODE", "1") != "0"


class _NvdecUnavailable(RuntimeError):
    pass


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
        # Sparse passes (clock, live score, sampling) decode on the GPU; for every-frame passes copying all
        # frames back is slower than CPU decoding (measured: 2 Hz full match 6.3 s vs 10.7 s; 30 Hz 1.7 vs 1.0 s).
        if GPU_DECODE and self.step >= 4 and shutil.which("ffmpeg"):
            try:
                yield from self._iter_nvdec()
                return
            except _NvdecUnavailable:
                pass                                   # no NVDEC (or no NVIDIA GPU): CPU decoding below
        yield from self._iter_cpu()

    def _iter_nvdec(self) -> Iterator[Frame]:
        """Decode on the GPU's video engine (ffmpeg -hwaccel cuda); only the frames we keep are copied to
        system memory and converted, so subsampled passes (clock, live score) cost almost no CPU."""
        start = int(round(self.t_from * self.fps))
        end = int(self.t_to * self.fps) if self.t_to is not None else self.n_frames
        w, h = self.size
        vf = (f"select='not(mod(n\,{self.step}))'," if self.step > 1 else "") + "hwdownload,format=nv12"
        cmd = ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
        if start:
            cmd += ["-ss", f"{start / self.fps:.6f}"]
        cmd += ["-i", str(self.path), "-frames:v", str(max(0, (end - start + self.step - 1) // self.step)),
                "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=w * h * 3 * 4)
        n = w * h * 3
        k = 0
        try:
            while True:
                buf = proc.stdout.read(n)
                if len(buf) < n:
                    break
                idx = start + k * self.step
                yield Frame(idx, idx / self.fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy())
                k += 1
        finally:
            proc.stdout.close()
            proc.kill()
            err = proc.stderr.read().decode(errors="replace")
            proc.wait()
        if k == 0 and err:
            raise _NvdecUnavailable(err[-300:])

    def _iter_cpu(self) -> Iterator[Frame]:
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
