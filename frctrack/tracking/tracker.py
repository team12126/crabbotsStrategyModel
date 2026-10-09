"""Fixed-cardinality ByteTrack-style tracker: exactly 3 red + 3 blue tracks per match.

A track slot is unborn until its first confident detection, and never dies afterwards: when
unmatched it coasts on its Kalman prediction. The same code runs in pixel space (no
calibration) or field space (metres); `measure` turns a detection into (z, R) in that space.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from frctrack.config import SpaceConfig, TrackingConfig
from frctrack.detection.infer import Detection
from frctrack.tracking import kalman
from frctrack.tracking.reid import cosine_distance

ALLIANCES = ("red", "blue")
INF = 1e9

Measure = Callable[[Detection], "tuple[np.ndarray, np.ndarray] | None"]


@dataclass
class Track:
    track_id: int
    alliance: str
    born: bool = False
    x: np.ndarray = field(default_factory=lambda: np.zeros(4))
    P: np.ndarray = field(default_factory=lambda: np.eye(4))
    is_coasting: bool = True
    last_matched_t: float = -math.inf
    last_matched_z: np.ndarray | None = None
    embedding: np.ndarray | None = None
    det: Detection | None = None          # detection matched this step
    hits: int = 0

    @property
    def pos(self) -> np.ndarray:
        return self.x[:2]

    @property
    def vel(self) -> np.ndarray:
        return self.x[2:]


class Tracker:
    def __init__(self, cfg: TrackingConfig, space: str):
        if space not in ("pixel", "field"):
            raise ValueError(space)
        self.cfg = cfg
        self.sc: SpaceConfig = cfg.field if space == "field" else cfg.pixel
        self.tracks = [Track(i, ALLIANCES[i // 3]) for i in range(6)]
        self.t: float | None = None

    def gate_radius(self, tr: Track, t: float) -> float:
        return self.sc.max_speed * max(0.0, t - tr.last_matched_t) + self.sc.gate_margin

    def _cost(self, tr: Track, det: Detection, z: np.ndarray, R: np.ndarray, t: float) -> float:
        if kalman.mahalanobis2(tr.x, tr.P, z, R) > self.cfg.mahalanobis_gate and \
                np.linalg.norm(z - tr.pos) > self.sc.gate_margin:
            return INF
        r = self.gate_radius(tr, t)
        if tr.last_matched_z is not None and np.linalg.norm(z - tr.last_matched_z) > r:
            return INF
        d = float(np.linalg.norm(z - tr.pos)) / r
        return self.cfg.w_dist * d + self.cfg.w_app * cosine_distance(tr.embedding, det.embedding)

    def _associate(self, tracks: list[Track], cand: list[int], dets, meas, t) -> list[tuple[Track, int]]:
        if not tracks or not cand:
            return []
        C = np.array([[self._cost(tr, dets[j], *meas[j], t) for j in cand] for tr in tracks])
        rows, cols = linear_sum_assignment(C)
        return [(tracks[r], cand[c]) for r, c in zip(rows, cols) if C[r, c] < INF]

    def step(self, t: float, dets: list[Detection], measure: Measure | None) -> list[Track]:
        dt = 0.0 if self.t is None else t - self.t
        self.t = t
        for tr in self.tracks:
            tr.det = None
            if tr.born:
                decay = math.exp(-dt / self.cfg.coast_velocity_tau_s) if tr.is_coasting else 1.0
                tr.x, tr.P = kalman.predict(tr.x, tr.P, dt, self.sc.q_accel, decay)
                tr.is_coasting = True
        if measure is None:                       # no valid projection this frame: everyone coasts
            return self.tracks
        meas = [measure(d) for d in dets]
        for alliance in ALLIANCES:
            idx = [i for i, d in enumerate(dets) if d.alliance == alliance and meas[i] is not None]
            high = [i for i in idx if dets[i].conf >= self.cfg.conf_high]
            low = [i for i in idx if dets[i].conf < self.cfg.conf_high]
            born = [tr for tr in self.tracks if tr.alliance == alliance and tr.born]
            matches = self._associate(born, high, dets, meas, t)
            taken = {tr.track_id for tr, _ in matches}
            used = {j for _, j in matches}
            matches += self._associate([tr for tr in born if tr.track_id not in taken], low, dets, meas, t)
            used |= {j for _, j in matches}
            for tr, j in matches:
                self._update(tr, dets[j], *meas[j], t, ambiguous=self._ambiguous(tr, j, idx, meas, t))
            self._births(alliance, [j for j in high if j not in used], dets, meas, t)
        return self.tracks

    def _ambiguous(self, tr: Track, j: int, idx: list[int], meas, t: float) -> bool:
        """Another same-alliance detection or track is near: don't trust appearance updates."""
        r = self.sc.ambiguity_radius
        z = meas[j][0]
        near_dets = sum(np.linalg.norm(meas[k][0] - z) < r for k in idx if k != j)
        near_tracks = sum(np.linalg.norm(o.pos - z) < r for o in self.tracks
                          if o is not tr and o.born and o.alliance == tr.alliance)
        return bool(near_dets or near_tracks)

    def _update(self, tr: Track, det: Detection, z: np.ndarray, R: np.ndarray, t: float, ambiguous: bool) -> None:
        tr.x, tr.P = kalman.update(tr.x, tr.P, z, R, self.sc.max_speed)
        tr.is_coasting = False
        tr.last_matched_t = t
        tr.last_matched_z = z.copy()
        tr.det = det
        tr.hits += 1
        if det.embedding is not None and not ambiguous:
            a = self.cfg.embed_ema
            e = det.embedding if tr.embedding is None else a * tr.embedding + (1 - a) * det.embedding
            tr.embedding = e / max(1e-9, np.linalg.norm(e))

    def _births(self, alliance: str, cand: list[int], dets, meas, t: float) -> None:
        for j in sorted(cand, key=lambda k: -dets[k].conf):
            if dets[j].conf < self.cfg.init_conf:
                continue
            slot = next((tr for tr in self.tracks if tr.alliance == alliance and not tr.born), None)
            if slot is None:
                return
            z, R = meas[j]
            if any(np.linalg.norm(o.pos - z) < self.sc.birth_min_sep
                   for o in self.tracks if o.born and o.alliance == alliance):
                continue
            slot.x, slot.P = kalman.init_state(z, R, self.sc.max_speed / 2)
            slot.born = True
            self._update(slot, dets[j], z, R, t, ambiguous=False)
