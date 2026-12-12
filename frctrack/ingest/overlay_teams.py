"""The six teams of a match, read from the broadcast overlay.

The FMS overlay shows each alliance's three team numbers in small digits beside the score and the clock. With the
clock found as it is shown during the match (overlay_score.find_clock), a strip around it is read with EasyOCR
(digits only) at a number of moments of the match. Per side of the clock the numbers that are smaller than the score
(which is as large as the clock) and keep showing up are that alliance's teams; which alliance it is comes from the
colour behind the digits. A number read in a few frames only (a robot icon, a flash of something else) is ignored.
When fewer than three teams are found on a side the answer is "unknown", never a guess.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from frctrack.ingest.match_clock import MatchClock, TimerReader
from frctrack.ingest.overlay_score import _alliance, find_clock
from frctrack.ingest.video import VideoReader

REACH = 8.0                  # how far beside the clock to look, in clock widths
CHUNK, STRIDE = 4.5, 2.25    # the strip is read in overlapping pieces this wide, moved on by this much (clock widths)
SCALES = (2, 3)              # ... each piece at these magnifications: a logo next to a number can throw a wide strip off
SMALL = (0.25, 0.75)         # a team number's height as a share of the clock's: the score is as large as the clock
MIN_CONF = 0.6               # weaker readings are junk (a logo, a sliver of a digit)
SUSPECT = {1, 8, 100, 360}   # numbers the overlay itself shows (counters, icons) and the reader takes for teams
SEEN_SHARE = 0.35            # a team number must be read in this share of the frames that show any
SURE_SHARE = 0.7             # ... and an unknown number (no team has it yet) in this share


def resolve(text: str, known: set[int] | None) -> int | None:
    """The team number in what was read. A logo beside a number is often read as a few digits in front of it: when
    the whole is no team's number, the longest ending of it that is one is. Without a list of teams, only a plain
    number of up to five digits."""
    if not text.isdigit() or text.startswith("0"):
        return None
    if known:
        for k in range(min(len(text), 5), 0, -1):
            tail = text[-k:]
            if not tail.startswith("0") and int(tail) in known:
                return int(tail)
        return int(text) if len(text) <= 5 and text == text[-5:] and len(text) >= 4 else None
    return int(text) if len(text) <= 5 else None


def read_frame(timer: TimerReader, image: np.ndarray, known: set[int] | None = None) -> dict[str, list[tuple[float, int, str | None]]]:
    """{"left"|"right": [(x, number, alliance colour or None)]} for the small numbers each side of the clock.
    Every number is read several times (pieces of the strip that overlap, at two magnifications) and takes the
    reading most of them agree on."""
    out: dict[str, list] = {"left": [], "right": []}
    if timer._box is None:
        return out
    x1, y1, x2, y2 = timer._box
    w, h = x2 - x1, y2 - y1
    out["w"] = float(w)                                     # the size of the overlay: places are told apart by it
    text_h = h / 1.3                                       # the clock box carries 15% padding on each side
    H, W = image.shape[:2]
    by1, by2 = int(max(0, y1 - 0.5 * h)), int(min(H, y2 + 0.5 * h))
    lo, hi = max(0.0, x1 - REACH * w), min(float(W), x2 + REACH * w)
    reads = []                                             # (x, number, confidence, box in the picture)
    start = lo
    while start < hi:
        end = min(hi, start + CHUNK * w)
        piece = image[by1:by2, int(start):int(end)]
        for scale in SCALES:
            big = cv2.resize(piece, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            for box, text, conf in timer._reader.readtext(big, allowlist="0123456789", detail=1):
                left, right = box[0][0], box[2][0]
                if left < 4 or right > big.shape[1] - 4:     # cut by the edge of this piece: another piece has it whole
                    continue
                number = resolve(text, known) if conf >= MIN_CONF else None
                if number is None:
                    continue
                height = (box[2][1] - box[0][1]) / scale
                if not SMALL[0] * text_h <= height <= SMALL[1] * text_h:
                    continue
                orig = (start + left / scale, by1 + box[0][1] / scale, start + right / scale, by1 + box[2][1] / scale)
                reads.append(((orig[0] + orig[2]) / 2, number, float(conf), orig))
        if end >= hi:
            break
        start += STRIDE * w
    reads.sort(key=lambda r: r[0])
    group: list = []

    def close() -> None:
        weight: Counter = Counter()
        for _, n, c, _ in group:
            weight[n] += c
        number = weight.most_common(1)[0][0]
        mine = [r for r in group if r[1] == number]
        cx = float(np.mean([r[0] for r in mine]))
        side = "left" if cx < x1 else "right" if cx > x2 else None
        if side:
            out[side].append((cx, number, _alliance(image, mine[0][3])))

    for r in reads:
        if group and r[0] - group[0][0] > 0.3 * w:
            close()
            group = []
        group.append(r)
    if group:
        close()
    return out


def vote(frames: list[dict], known: set[int] | None = None) -> dict[str, list[int]] | None:
    """{"red": [3 teams], "blue": [3 teams]} from the reads of several frames, or None when not sure of all six.
    Per side a team is a number read in a good share of the frames; the overlay's own constants (SUSPECT) are read
    beside the real numbers, even in every frame, and are never taken for a team (a video of those four teams
    stops and asks), and a number no team has needs to be read nearly every time (`known`: the numbers that exist). With a fourth number as good as the third, or fewer than three, it
    is not sure: never a guess."""
    frames = [f for f in frames if f["left"] or f["right"]]
    if len(frames) < 3:
        return None
    need = max(2, int(np.ceil(SEEN_SHARE * len(frames))))
    sure = int(np.ceil(SURE_SHARE * len(frames)))
    teams, colours = {}, {}
    for side in ("left", "right"):
        counts, xs, tint = Counter(), {}, Counter()
        for f in frames:
            for number in {n for _, n, _ in f[side]}:
                counts[number] += 1
            for x, n, colour in f[side]:
                xs.setdefault(n, []).append(x)
                if colour:
                    tint[colour] += 1
        ranked = [(n, c) for n, c in counts.items()
                  if n not in SUSPECT and c >= (sure if known is not None and n not in known else need)]
        ranked.sort(key=lambda nc: (-nc[1], -len(str(nc[0]))))
        if len(ranked) < 3:
            return None
        if len(ranked) > 3 and ranked[3][1] >= 0.8 * ranked[2][1] and len(str(ranked[3][0])) >= len(str(ranked[2][0])):
            return None                                # a fourth number as good as the third: not sure which three
        teams[side] = [n for n, _ in sorted(ranked[:3], key=lambda nc: float(np.mean(xs[nc[0]])))]
        colours[side] = tint.most_common(1)[0][0] if tint else None
    if set(teams["left"]) & set(teams["right"]):
        return None
    left, right = colours["left"], colours["right"]
    if left is None or right is None or left == right:           # colour unclear: blue on the left as the FMS overlay has it
        left, right = "blue", "red"
    return {left: teams["left"], right: teams["right"]}


def moments(clock: MatchClock) -> list[float]:
    """Video times through the match at which the overlay is up and the teams are shown."""
    at = [clock.auto_start_s + s for s in (4, 9, 14)]
    at += [clock.teleop_start_s + s for s in (5, 15, 30, 45, 60, 75, 90, 105, 120)]
    return [t for t in at if t < clock.end_s - 3]


def read_teams(video: Path, clock: MatchClock, timer: TimerReader, rois, known: set[int] | None = None) -> dict[str, list[int]] | None:
    """The teams of the match as the overlay shows them, or None when the video has no overlay of the kind."""
    if not find_clock(video, clock, timer, rois):
        return None
    reader, frames = VideoReader(video, 1.0), []
    for t in moments(clock):
        try:
            frames.append(read_frame(timer, reader.frame_at(t).image, known))
        except IOError:
            continue
    return vote(frames, known)
