"""Visual following between detections.

When the detector misses a robot for a few frames (motion blur, partial occlusion, a parked robot
dropped by the static filter), its track would coast on the Kalman prediction and drift. Instead,
the robot's appearance at its last detection is kept as a template and found again in each new
frame near its previous box (normalised cross-correlation). The template is only ever taken from
real detections, so following cannot drift onto its own errors; it stops after `max_s` or when the
match is weak, and never takes a spot that another robot's detection occupies.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from frctrack.detection.infer import Detection, _iou


@dataclass
class _State:
    template: np.ndarray          # BGR patch of the last detected robot box (at `scale`)
    box: np.ndarray               # current box estimate (pixels)
    bumper_offset: np.ndarray | None   # bumper box relative to the robot box's top-left
    t_seen: float                 # time of the last real detection
    scale: float


class Follower:
    def __init__(self, max_s: float = 3.0, min_score: float = 0.6, search: float = 0.5, work_px: float = 48.0):
        self.max_s, self.min_score, self.search, self.work_px = max_s, min_score, search, work_px
        self.state: dict[int, _State] = {}

    def reset(self) -> None:
        self.state.clear()

    def remember(self, track_id: int, image: np.ndarray, det: Detection, t: float) -> None:
        x1, y1, x2, y2 = np.round(det.xyxy).astype(int)
        h, w = image.shape[:2]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 6 or y2 - y1 < 6:
            return
        scale = min(1.0, self.work_px / max(x2 - x1, y2 - y1))
        patch = cv2.resize(image[y1:y2, x1:x2], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        off = None if det.bumper_xyxy is None else det.bumper_xyxy - np.array([x1, y1, x1, y1], float)
        self.state[track_id] = _State(patch, np.array([x1, y1, x2, y2], float), off, t, scale)

    def follow(self, track_id: int, image: np.ndarray, t: float, taken: list[np.ndarray],
               alliance: str) -> Detection | None:
        st = self.state.get(track_id)
        if st is None or t - st.t_seen > self.max_s:
            return None
        x1, y1, x2, y2 = st.box
        bw, bh = x2 - x1, y2 - y1
        m = self.search * max(bw, bh)
        h, w = image.shape[:2]
        sx1, sy1 = int(max(0, x1 - m)), int(max(0, y1 - m))
        sx2, sy2 = int(min(w, x2 + m)), int(min(h, y2 + m))
        region = image[sy1:sy2, sx1:sx2]
        if region.size == 0:
            return None
        region = cv2.resize(region, None, fx=st.scale, fy=st.scale, interpolation=cv2.INTER_AREA)
        th, tw = st.template.shape[:2]
        if region.shape[0] < th or region.shape[1] < tw:
            return None
        res = cv2.matchTemplate(region, st.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < self.min_score:
            return None
        nx1, ny1 = sx1 + loc[0] / st.scale, sy1 + loc[1] / st.scale
        box = np.array([nx1, ny1, nx1 + bw, ny1 + bh])
        if any(_iou(box, b) > 0.3 for b in taken):
            return None
        st.box = box
        bumper = None if st.bumper_offset is None else st.bumper_offset + np.array([nx1, ny1, nx1, ny1])
        return Detection(box, 0.0, alliance, 1.0, bumper, followed=True)
