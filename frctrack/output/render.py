"""Annotated video: a ring on the carpet under each tracked robot, its team number and its recent path."""
from __future__ import annotations

import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

COLORS = {"red": (40, 40, 230), "blue": (230, 120, 30)}
HOLD_DRAW_S = 2.0                   # how long a robot held at its last detection is still drawn
RING_M = 0.6                        # radius of the ring on the carpet around a robot
RING_PX = (30.0, 12.0)              # ... and its half-axes when positions are pixels (no field calibration)
TRAIL_S = 1.5                       # how much of its recent path is drawn behind a robot
SEEN_GRACE_S = 0.5                  # the ring turns dashed only once the robot has gone unseen this long
JUMP = {"field": 0.8, "pixel": 80.0}      # a step this large between frames is not driving: no trail across it


class VideoWriter:
    """H.264 MP4 through an ffmpeg pipe (browser-playable, unlike OpenCV's mp4v)."""

    def __init__(self, path: Path, size: tuple[int, int], fps: float, crf: int = 23):
        path.parent.mkdir(parents=True, exist_ok=True)
        w, h = size
        self._size = (w - w % 2, h - h % 2)           # yuv420p needs even dimensions
        w, h = self._size
        self._p = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-r", f"{fps:.4f}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)

    def write(self, image: np.ndarray) -> None:
        w, h = self._size
        self._p.stdin.write(np.ascontiguousarray(image[:h, :w]).tobytes())

    def close(self) -> None:
        self._p.stdin.close()
        if self._p.wait() != 0:
            raise RuntimeError("ffmpeg failed while writing video")


@dataclass
class TrackDraw:
    alliance: str
    ring: np.ndarray               # (N, 2) pixels around the tracked position
    trail: np.ndarray              # (M, 2) pixels of its recent positions, oldest first
    label: str                     # team number, "?" while unnamed
    estimated: bool                # not seen for a while: the position is filled in


class Painter:
    """Turns the per-frame table into what to draw, remembering each track's recent path.
    `project(frame, xy)` maps field positions to pixels; leave it out when positions are pixels already."""

    def __init__(self, project=None):
        self.project = project
        angles = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
        circle = np.c_[np.cos(angles), np.sin(angles)]
        self.circle = circle * (RING_M if project else np.array(RING_PX))
        self.jump = JUMP["field" if project else "pixel"]
        self.paths: dict[int, deque] = {}
        self.seen_at: dict[int, float] = {}
        self.held_since: dict[int, float] = {}

    def items(self, frame_idx: int, rows: pd.DataFrame) -> list[TrackDraw]:
        out = []
        for r in rows.itertuples():
            tid, t = r.track_id, r.match_time_s
            if r.x_m != r.x_m:          # NaN: not seen yet, or lost
                self.paths.pop(tid, None)
                continue
            # Held at the last detection (not seen, no later detection to interpolate to): drawn for
            # HOLD_DRAW_S, then not at all - a marker on empty carpet is worse than none.
            if getattr(r, "pos_source", 0) == 2:
                if t - self.held_since.setdefault(tid, t) > HOLD_DRAW_S:
                    continue
            else:
                self.held_since.pop(tid, None)
            xy = np.array([r.x_m, r.y_m], float)
            path = self.paths.setdefault(tid, deque())
            if path and (getattr(r, "reacquired", False) or np.linalg.norm(xy - path[-1][1]) > self.jump):
                path.clear()
                self.seen_at.pop(tid, None)
            path.append((t, xy))
            while t - path[0][0] > TRAIL_S:
                path.popleft()
            if not r.is_coasting:
                self.seen_at[tid] = t
            ring, trail = xy + self.circle, np.array([p for _, p in path])
            if self.project:
                ring, trail = self.project(frame_idx, ring), self.project(frame_idx, trail)
            if not np.isfinite(ring).all():
                continue
            out.append(TrackDraw(r.alliance, ring, trail[np.isfinite(trail).all(axis=1)],
                                 "?" if pd.isna(r.team) else str(int(r.team)),
                                 t - self.seen_at.get(tid, -np.inf) > SEEN_GRACE_S))
        return out


def draw(image: np.ndarray, items: list[TrackDraw], header: str = "") -> np.ndarray:
    out = image.copy()
    for it in items:
        c = COLORS[it.alliance]
        ring = np.round(it.ring).astype(np.int32)
        if len(it.trail) > 1:
            cv2.polylines(out, [np.round(it.trail).astype(np.int32)], False, c, 2, cv2.LINE_AA)
        if it.estimated:                                    # dashes: the position is filled in, not seen
            pieces = [ring[i:i + 3] for i in range(0, len(ring), 4)]
            cv2.polylines(out, pieces, False, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.polylines(out, pieces, False, c, 2, cv2.LINE_AA)
        else:
            cv2.polylines(out, [ring], True, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.polylines(out, [ring], True, c, 3, cv2.LINE_AA)
        (w, h), _ = cv2.getTextSize(it.label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        x, y = int(ring[:, 0].mean()) - w // 2, int(ring[:, 1].max()) + h + 6      # under the ring, off the robot
        cv2.rectangle(out, (x - 4, y - h - 4), (x + w + 4, y + 5), c, -1)
        cv2.putText(out, it.label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if header:
        cv2.putText(out, header, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, header, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def render_video(video: Path, tracks, out_path: Path, fps: float, title: str = "", project=None) -> None:
    """Second pass over the video drawing the final (offline) identities. `tracks` is the per-frame
    table; `project(frame, xy)` maps its field positions to pixels (none: they are pixels)."""
    from frctrack.ingest.video import VideoReader

    by_frame = {f: g for f, g in tracks.groupby("frame")}
    frames = sorted(by_frame)
    reader = VideoReader(video)
    if frames:                  # `frame` counts source frames, so the source's rate gives its time, not `fps`
        reader.t_from = max(0.0, frames[0] / reader.fps - 0.01)
    writer = None
    wanted = set(frames)
    painter = Painter(project)
    for frame in reader:
        if frame.idx > frames[-1]:
            break
        if frame.idx not in wanted:
            continue
        g = by_frame[frame.idx]
        first = g.iloc[0]
        header = f"{title}  {first.period}  t={first.match_time_s:6.1f}s"
        if writer is None:
            writer = VideoWriter(out_path, (frame.image.shape[1], frame.image.shape[0]), fps)
        writer.write(draw(frame.image, painter.items(frame.idx, g), header))
    if writer is not None:
        writer.close()
