"""Top-down 2D field map: drawing helpers and a replay MP4 (the interactive viewer is output/viewer.py)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from frctrack.analytics.interactions import Timeline
from frctrack.calibration.field import Field
from frctrack.output.render import VideoWriter

RED, BLUE = (60, 60, 225), (220, 120, 40)          # BGR
PX_PER_M = 60
PAD = 40


def draw_field(ax, field: Field) -> None:
    """Field outline, centre line, zones and obstacles on a matplotlib axis (metres)."""
    from matplotlib.patches import Polygon, Rectangle

    ax.add_patch(Rectangle((0, 0), field.length, field.width, fill=True, fc="#3b3f45", ec="white", lw=1.5, zorder=0))
    ax.plot([field.length / 2] * 2, [0, field.width], color="white", lw=1, alpha=0.6)
    for alliance, kinds in field.zones.items():
        col = "#e5484d" if alliance == "red" else "#3e8ed0"
        for kind, polys in kinds.items():
            for p in polys:
                ax.add_patch(Polygon(p, closed=True, fill=kind == "scoring", fc=col, alpha=0.12 if kind == "scoring" else 1,
                                     ec=col, lw=0.8, ls="--" if kind == "source" else "-"))
    for name, p in field.obstacles.items():
        ax.add_patch(Polygon(p, closed=True, fc="#e5484d" if "red" in name else "#3e8ed0", ec="white", lw=0.8))
    ax.set_xlim(-0.3, field.length + 0.3)
    ax.set_ylim(-0.3, field.width + 0.3)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def _to_px(xy: np.ndarray, field: Field) -> np.ndarray:
    """Field metres -> image pixels (y up on screen = +y field)."""
    xy = np.asarray(xy, float)
    return np.stack([PAD + xy[..., 0] * PX_PER_M, PAD + (field.width - xy[..., 1]) * PX_PER_M], axis=-1)


def field_canvas(field: Field) -> np.ndarray:
    w = int(field.length * PX_PER_M + 2 * PAD)
    h = int(field.width * PX_PER_M + 2 * PAD)
    img = np.full((h, w, 3), (38, 34, 32), np.uint8)
    corners = _to_px(np.array([[0, 0], [field.length, 0], [field.length, field.width], [0, field.width]]), field)
    cv2.fillPoly(img, [corners.astype(np.int32)], (70, 64, 59))
    cv2.polylines(img, [corners.astype(np.int32)], True, (230, 230, 230), 2)
    cl = _to_px(np.array([[field.length / 2, 0], [field.length / 2, field.width]]), field).astype(int)
    cv2.line(img, tuple(cl[0]), tuple(cl[1]), (160, 160, 160), 1)
    for alliance, kinds in field.zones.items():
        col = RED if alliance == "red" else BLUE
        for kind, polys in kinds.items():
            for p in polys:
                pts = _to_px(p, field).astype(np.int32)
                if kind == "scoring":
                    over = img.copy()
                    cv2.fillPoly(over, [pts], col)
                    img = cv2.addWeighted(over, 0.15, img, 0.85, 0)
                cv2.polylines(img, [pts], True, col, 1, cv2.LINE_AA)
    for name, p in field.obstacles.items():
        pts = _to_px(p, field).astype(np.int32)
        cv2.fillPoly(img, [pts], RED if "red" in name else BLUE)
        cv2.polylines(img, [pts], True, (240, 240, 240), 1, cv2.LINE_AA)
    return img


def replay_mp4(tl: Timeline, field: Field, out: Path, trail_s: float, title: str = "") -> None:
    base = field_canvas(field)
    hz = 1.0 / (tl.t[1] - tl.t[0]) if len(tl.t) > 1 else 10.0
    trail = int(trail_s * hz)
    writer = VideoWriter(out, (base.shape[1], base.shape[0]), hz)
    for i in range(len(tl.t)):
        img = base.copy()
        for k, (team, alliance) in enumerate(zip(tl.teams, tl.alliances)):
            col = RED if alliance == "red" else BLUE
            seg = tl.pos[max(0, i - trail):i + 1, k]
            for j in range(1, len(seg)):
                if np.isfinite(seg[j - 1]).all() and np.isfinite(seg[j]).all():
                    a = j / len(seg)
                    c = tuple(int(v * a + 70 * (1 - a)) for v in col)
                    p0, p1 = _to_px(seg[j - 1], field).astype(int), _to_px(seg[j], field).astype(int)
                    cv2.line(img, tuple(p0), tuple(p1), c, 2, cv2.LINE_AA)
            if np.isfinite(tl.pos[i, k]).all():
                p = tuple(_to_px(tl.pos[i, k], field).astype(int))
                cv2.circle(img, p, 13, col, -1, cv2.LINE_AA)
                cv2.circle(img, p, 13, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(img, str(team), (p[0] - 16, p[1] - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                            cv2.LINE_AA)
        cv2.putText(img, f"{title}  t={tl.t[i]:6.1f}s", (PAD, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 1,
                    cv2.LINE_AA)
        writer.write(img)
    writer.close()
