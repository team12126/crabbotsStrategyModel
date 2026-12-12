"""Live alliance scores from the broadcast overlay.

The FMS overlay shows each alliance's score as large digits right beside the match clock. With the clock
found as it is shown during the match (match_clock.TimerReader), a band around it is read with EasyOCR (digits
only): on each side the nearest number at least ~70% of the clock's text height is that side's score (team
numbers and piece counts are smaller or further out), and the side's alliance comes from the background colour
around the digits. Reading is slow, so while the places beside the clock look as they did at the last reading
it is not repeated (for up to 2 s). Reads are cleaned per alliance (a read must agree with the median of its
neighbours; scores never decrease) and stored as change points.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from frctrack.ingest.match_clock import MatchClock, TimerReader
from frctrack.ingest.video import VideoReader


def _alliance(image: np.ndarray, box: tuple[float, float, float, float]) -> str | None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    patch = image[int(max(0, y1 - 0.3 * h)):int(y2 + 0.3 * h), int(max(0, x1 - 0.3 * w)):int(x2 + 0.3 * w)]
    if patch.size == 0:
        return None
    b, _, r = patch.reshape(-1, 3).mean(axis=0)
    return "blue" if b > r + 15 else "red" if r > b + 15 else None


def read_frame(timer: TimerReader, image: np.ndarray) -> dict[str, int]:
    """{alliance: score} for the scores found beside the clock in one frame (needs timer._box)."""
    if timer._box is None:
        return {}
    x1, y1, x2, y2 = timer._box
    w, h = x2 - x1, y2 - y1
    text_h = h / 1.3                                   # the clock box carries 15% padding on each side
    H, W = image.shape[:2]
    bx1, by1 = int(max(0, x1 - 3.5 * w)), int(max(0, y1 - 0.3 * h))
    bx2, by2 = int(min(W, x2 + 3.5 * w)), int(min(H, y2 + 0.3 * h))
    band = cv2.resize(image[by1:by2, bx1:bx2], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    left = right = None
    for box, text, conf in timer._reader.readtext(band, allowlist="0123456789", detail=1):
        if conf < 0.4 or not text.isdigit() or len(text) > 3:
            continue
        cx = bx1 + (box[0][0] + box[2][0]) / 4
        hh = (box[2][1] - box[0][1]) / 2
        if hh < 0.7 * text_h:
            continue
        orig = (bx1 + box[0][0] / 2, by1 + box[0][1] / 2, bx1 + box[2][0] / 2, by1 + box[2][1] / 2)
        if cx < x1 and (left is None or cx > left[0]):
            left = (cx, int(text), orig)
        elif cx > x2 and (right is None or cx < right[0]):
            right = (cx, int(text), orig)
    out = {}
    for side, default in ((left, "blue"), (right, "red")):
        if side is not None:
            out[_alliance(image, side[2]) or default] = side[1]
    return out


def _slots(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """The places beside the clock where the two scores are shown."""
    x1, y1, x2, y2 = box
    reach = int(1.5 * (x2 - x1))
    return np.hstack([image[y1:y2, max(0, x1 - reach):x1], image[y1:y2, x2:x2 + reach]])


def _same(slots: np.ndarray, before: np.ndarray | None) -> bool:
    return before is not None and slots.shape == before.shape and \
        int((cv2.absdiff(slots, before).max(axis=2) > 60).sum()) < 8


def _on_the_stream(box, height: int) -> bool:
    """Whether a clock at `box` can be the stream's own: large, and in the top or bottom fifth of the picture.
    A scoreboard hanging in the arena is smaller and sits in the middle (some streams show no counter of their
    own, and the arena's is not to be read)."""
    middle = (box[1] + box[3]) / 2
    return box[3] - box[1] >= 0.035 * height and (middle < 0.2 * height or middle > 0.8 * height)


def find_clock(video: Path, clock: MatchClock, timer: TimerReader, rois) -> bool:
    """Put the timer's box on the stream's clock as it is shown during the match. The box left from reading the match
    clock can be on something that once looked like a time, after the overlay had gone."""
    frames = VideoReader(video, 1.0)
    boxes = []
    for t in (clock.auto_start_s + 5, clock.teleop_start_s + 10, clock.teleop_start_s + 45,
              clock.teleop_start_s + 90, clock.auto_start_s + 12, clock.teleop_start_s + 120):
        timer.reset()
        try:
            image = frames.frame_at(t).image
            shown = timer.read(image, rois)
        except IOError:
            continue
        left = clock.auto_s - (t - clock.auto_start_s) if t < clock.teleop_start_s else clock.end_s - t
        if shown is not None and abs(shown - left) <= 3 and _on_the_stream(timer._box, image.shape[0]):
            boxes.append(timer._box)
        if len(boxes) == 3:
            break
    timer.reset()
    if boxes:
        timer._box = tuple(int(v) for v in np.median(boxes, axis=0))
    return bool(boxes)


def clean(reads: pd.DataFrame, window: int = 5, tol: int = 3) -> pd.DataFrame:
    """Per alliance: drop reads off their rolling median by more than `tol`, enforce non-decreasing,
    keep change points. In: video_t_s, match_time_s, alliance, score; out: match_time_s, red, blue."""
    series = {}
    for a in ("red", "blue"):
        s = reads[reads["alliance"] == a].sort_values("match_time_s")
        if s.empty:
            continue
        med = s["score"].rolling(window, center=True, min_periods=1).median()
        s = s[(s["score"] - med).abs() <= tol]
        v = np.maximum.accumulate(s["score"].to_numpy())
        series[a] = pd.Series(v, index=s["match_time_s"].to_numpy())
    if len(series) < 2:
        return pd.DataFrame(columns=["match_time_s", "red", "blue"])
    t = np.union1d(series["red"].index, series["blue"].index)
    df = pd.DataFrame({a: series[a].groupby(level=0).max().reindex(t).ffill().fillna(0).astype(int)
                       for a in ("red", "blue")}, index=t)
    df = df[(df.diff().fillna(1) != 0).any(axis=1)]
    return df.rename_axis("match_time_s").reset_index()


def read_scores(video: Path, clock: MatchClock, timer: TimerReader, rois, every_s: float = 0.5) -> pd.DataFrame:
    """Scores over the match: a pass over [match start - 1 s, end + 3 s] at 1/every_s reads per second.
    Empty if the stream shows no clock and counter of its own."""
    if not find_clock(video, clock, timer, rois):
        return clean(pd.DataFrame(columns=["video_t_s", "match_time_s", "alliance", "score"]))
    rows, read_from, scores, kept = [], None, {}, 0
    vr = VideoReader(video, process_fps=1.0 / every_s, t_from=max(0.0, clock.auto_start_s - 1.0))
    for f in vr:
        if f.t_s > clock.end_s + 3.0:
            break
        slots = _slots(f.image, timer._box)
        if kept >= 3 or not _same(slots, read_from):
            scores, read_from, kept = read_frame(timer, f.image), slots, 0
        else:
            kept += 1
        for a, v in scores.items():
            rows.append({"video_t_s": f.t_s, "match_time_s": round(clock.match_time(f.t_s), 2), "alliance": a, "score": v})
    return clean(pd.DataFrame(rows, columns=["video_t_s", "match_time_s", "alliance", "score"]))
