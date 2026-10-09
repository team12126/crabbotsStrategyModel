"""Annotated video: robot boxes, team numbers, lock and coasting state."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

COLORS = {"red": (40, 40, 230), "blue": (230, 120, 30)}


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
    track_id: int
    alliance: str
    box: np.ndarray | None         # matched detection box (pixels), None while coasting
    point_px: np.ndarray | None    # track position in pixels (prediction while coasting)
    label: str                     # team number or "T<id>"
    locked: bool
    coasting: bool


def draw(image: np.ndarray, items: list[TrackDraw], header: str = "") -> np.ndarray:
    out = image.copy()
    for it in items:
        c = COLORS[it.alliance]
        text = it.label + (" *" if it.locked else "")
        if it.box is not None:
            x1, y1, x2, y2 = it.box.astype(int)
            cv2.rectangle(out, (x1, y1), (x2, y2), c, 3 if it.locked else 1)
            anchor = (x1, max(14, y1 - 4))
        elif it.point_px is not None and np.isfinite(it.point_px).all():
            p = tuple(int(v) for v in it.point_px)
            cv2.circle(out, p, 7, c, 1, cv2.LINE_AA)
            cv2.drawMarker(out, p, c, cv2.MARKER_CROSS, 10, 1)
            anchor = (p[0] + 8, p[1] - 8)
            text += " (c)"
        else:
            continue
        cv2.putText(out, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if header:
        cv2.putText(out, header, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, header, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def render_video(video: Path, tracks, out_path: Path, fps: float, title: str = "", project=None) -> None:
    """Second pass over the video drawing the final (offline) identities. `tracks` is the per-frame
    table; `project(frame, xy)` maps field positions to pixels for coasting tracks (optional)."""
    from frctrack.ingest.video import VideoReader

    by_frame = {f: g for f, g in tracks.groupby("frame")}
    frames = sorted(by_frame)
    reader = VideoReader(video, t_from=frames[0] / fps - 0.01 if frames else 0.0)
    writer = None
    wanted = set(frames)
    for frame in reader:
        if frame.idx > frames[-1]:
            break
        if frame.idx not in wanted:
            continue
        g = by_frame[frame.idx]
        items = []
        for r in g.itertuples():
            if r.x_m != r.x_m:          # NaN: unborn
                continue
            box = None if r.box_x1 != r.box_x1 else np.array([r.box_x1, r.box_y1, r.box_x2, r.box_y2])
            pt = project(frame.idx, np.array([[r.x_m, r.y_m]]))[0] if box is None and project else None
            label = f"T{r.track_id}" if pd.isna(r.team) else str(int(r.team))
            items.append(TrackDraw(r.track_id, r.alliance, box, pt, label, bool(r.is_locked), bool(r.is_coasting)))
        first = g.iloc[0]
        header = f"{title}  {first.period}  t={first.match_time_s:6.1f}s"
        if writer is None:
            writer = VideoWriter(out_path, (frame.image.shape[1], frame.image.shape[0]), fps)
        writer.write(draw(frame.image, items, header))
    if writer is not None:
        writer.close()
