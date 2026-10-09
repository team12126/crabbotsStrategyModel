"""Match clock from the on-screen FMS overlay countdown.

The overlay shows remaining time: auto counts down from `auto_s`, then (after a short pause)
teleop counts down from `teleop_s`. Reads strictly above `auto_s` are unambiguously teleop and
anchor the teleop start; reads in (0, auto_s] before that anchor the auto start.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from frctrack.config import ClockConfig, SeasonConfig
from frctrack.ingest.video import VideoReader

DEFAULT_PAUSE_S = 3.0


class ClockError(RuntimeError):
    pass


@dataclass(frozen=True)
class MatchClock:
    auto_start_s: float     # video time of match start
    teleop_start_s: float   # video time teleop countdown starts
    auto_s: float
    teleop_s: float

    @property
    def match_start_s(self) -> float:
        return self.auto_start_s

    @property
    def end_s(self) -> float:
        return self.teleop_start_s + self.teleop_s

    def match_time(self, t: float) -> float:
        """Seconds of game clock elapsed: auto maps to [0, auto_s], teleop to [auto_s, auto_s+teleop_s]."""
        if t < self.teleop_start_s:
            return min(t - self.auto_start_s, self.auto_s)
        return self.auto_s + (t - self.teleop_start_s)

    def period(self, t: float) -> str:
        if t < self.auto_start_s:
            return "pre"
        if t < self.auto_start_s + self.auto_s:
            return "auto"
        if t < self.teleop_start_s:
            return "pause"
        return "teleop" if t < self.end_s else "post"

    @classmethod
    def from_start(cls, start_s: float, season: SeasonConfig) -> "MatchClock":
        return cls(start_s, start_s + season.auto_s + DEFAULT_PAUSE_S, season.auto_s, season.teleop_s)


_TIME_RE = re.compile(r"^(\d{1,2}):?(\d{2})$")


def parse_display(text: str) -> float | None:
    m = _TIME_RE.match(text.strip())
    if not m:
        return None
    mins, secs = int(m.group(1)), int(m.group(2))
    return None if secs >= 60 else float(mins * 60 + secs)


class TimerReader:
    """Reads the overlay countdown with EasyOCR restricted to digits. `roi` is a search band:
    overlay layouts differ between events, so the clock is the largest m:ss text found in it.
    The clock's box is cached; the band is only rescanned when reading the cached box fails."""

    def __init__(self, model_dir: Path, gpu: bool = True):
        import easyocr

        model_dir.mkdir(parents=True, exist_ok=True)
        self._reader = easyocr.Reader(["en"], gpu=gpu, model_storage_directory=str(model_dir), verbose=False)
        self._box: tuple[int, int, int, int] | None = None   # x1, y1, x2, y2 in frame pixels

    def _recognize(self, crop: np.ndarray) -> float | None:
        res = self._reader.recognize(crop, allowlist="0123456789:", detail=1)
        if not res:
            return None
        _, text, conf = max(res, key=lambda r: r[2])
        return parse_display(text.replace(" ", "")) if conf > 0.5 and ":" in text else None

    def read(self, image: np.ndarray, rois) -> float | None:
        """`rois`: search bands (normalized x, y, w, h); the first band with a clock wins."""
        import cv2

        if self._box is not None:
            x1, y1, x2, y2 = self._box
            d = self._recognize(cv2.resize(image[y1:y2, x1:x2], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
            if d is not None:
                return d
        h, w = image.shape[:2]
        for x, y, rw, rh in rois:
            ox, oy = int(x * w), int(y * h)
            crop = image[oy:int((y + rh) * h), ox:int((x + rw) * w)]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            best = None
            for box, text, conf in self._reader.readtext(crop, allowlist="0123456789:", detail=1):
                d = parse_display(text.replace(" ", ""))
                height = box[2][1] - box[0][1]
                if d is not None and conf > 0.5 and ":" in text and (best is None or height > best[0]):
                    best = (height, d, box)
            if best is None:
                continue
            (bx1, by1), (bx2, by2) = best[2][0], best[2][2]
            pad = 0.15 * (by2 - by1)
            self._box = (max(0, int(ox + (bx1 - pad) / 2)), max(0, int(oy + (by1 - pad) / 2)),
                         min(w, int(ox + (bx2 + pad) / 2)), min(h, int(oy + (by2 + pad) / 2)))
            return best[1]
        return None

    def reset(self) -> None:
        self._box = None


def estimate_clock(reads: list[tuple[float, float]], season: SeasonConfig, cfg: ClockConfig) -> MatchClock:
    """`reads` = [(video_t_s, displayed_remaining_s)]. The display sits frozen at `auto_s` before the
    match and at `teleop_s` during the auto->teleop pause, so those exact values carry no timing."""
    reads = [(t, d) for t, d in reads if d not in (season.auto_s, season.teleop_s)]
    # The display rounds remaining time up (it never shows 0 before the auto->teleop pause), so a
    # read of d at time t means the period started in (t+d-L-1, t+d-L]: centre it with -0.5.
    tele = np.array([t - (season.teleop_s - d) - 0.5 for t, d in reads if season.auto_s < d < season.teleop_s])
    if len(tele) < cfg.min_reads:
        raise ClockError(f"only {len(tele)} teleop timer reads")
    T = float(np.median(tele))
    tele = tele[np.abs(tele - T) <= cfg.max_residual_s]
    if len(tele) < cfg.min_reads:
        raise ClockError("teleop timer reads are inconsistent")
    T = float(np.median(tele))
    auto = np.array([t - (season.auto_s - d) - 0.5 for t, d in reads if 0 < d < season.auto_s and t < T - 0.5])
    if len(auto):
        A = float(np.median(auto))
        auto = auto[np.abs(auto - A) <= cfg.max_residual_s]
    A = float(np.median(auto)) if len(auto) >= 3 else T - season.auto_s - DEFAULT_PAUSE_S
    if not 0 <= T - (A + season.auto_s) <= 10:
        A = T - season.auto_s - DEFAULT_PAUSE_S
    return MatchClock(A, T, season.auto_s, season.teleop_s)


def read_clock(video: Path, season: SeasonConfig, cfg: ClockConfig, reader: TimerReader) -> MatchClock:
    if not season.overlay_timer_rois:
        raise ClockError("no overlay timer search bands configured for this season")
    vr = VideoReader(video, process_fps=1.0 / cfg.read_every_s)
    reader.reset()
    reads = [(f.t_s, d) for f in vr if (d := reader.read(f.image, season.overlay_timer_rois)) is not None]
    return estimate_clock(reads, season, cfg)
