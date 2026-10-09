"""Frame sampling for labeling: from kept videos, or from already-harvested frames, restricted to
the in-match period when the match clock can be read."""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from frctrack.config import ClockConfig, SeasonConfig
from frctrack.harvest.download import extract_frames
from frctrack.ingest.match_clock import ClockError, MatchClock, TimerReader, estimate_clock

log = logging.getLogger(__name__)


def export(video: Path, out_dir: Path, fps: float, clock: MatchClock | None = None, jpeg_q: int = 3) -> list[Path]:
    """Export frames at `fps` (whole video, or only auto start..teleop end if a clock is given)."""
    if clock is None:
        return extract_frames(video, out_dir, fps, jpeg_q)
    return extract_frames(video, out_dir, fps, jpeg_q, t_from=clock.auto_start_s, t_to=clock.end_s)


def clock_from_frames(data: Path, frame_rows, season: SeasonConfig, cfg: ClockConfig,
                      reader: TimerReader) -> MatchClock | None:
    """Match clock from harvested frames (rows with video_t_s, path). None if unreadable."""
    if season.overlay_timer_roi is None:
        return None
    reads = []
    for r in frame_rows:
        img = cv2.imread(str(data / r["path"]))
        if img is not None and (d := reader.read(img, season.overlay_timer_roi)) is not None:
            reads.append((r["video_t_s"], d))
    try:
        return estimate_clock(reads, season, cfg)
    except ClockError as e:
        log.info("no clock: %s", e)
        return None


def pick_for_labeling(frame_rows, n: int, clock: MatchClock | None, seed: int = 0) -> list:
    """`n` frames spread over the match (in-match only if a clock is known)."""
    rows = [r for r in frame_rows if clock is None or clock.period(r["video_t_s"]) in ("auto", "teleop")]
    if len(rows) <= n:
        return rows
    idx = np.linspace(0, len(rows) - 1, n).round().astype(int)
    jitter = np.random.default_rng(seed).integers(-1, 2, size=n)
    return [rows[int(np.clip(i + j, 0, len(rows) - 1))] for i, j in zip(idx, jitter)]
