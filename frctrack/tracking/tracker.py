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
    reacquired_t: float = -math.inf       # last time the track was moved onto an unclaimed robot
    released: bool = False                # duplicate of another track: coasts until re-acquired
    jumped: bool = False                  # this step's measurement was far from the prediction
    origin: np.ndarray | None = None      # first matched position
    max_disp: float = 0.0                 # furthest it has been from `origin`: > 0 for a robot that has driven
    last_box: np.ndarray | None = None    # image box of its last matched detection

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
        self._orphan_since = {a: None for a in ALLIANCES}
        self._dup_since: dict[tuple[int, int], float] = {}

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
            tr.jumped = False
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
            born = [tr for tr in self.tracks if tr.alliance == alliance and tr.born and not tr.released]
            # Matching cascade: tracks seen in the last moment pick first, so a long-coasting track
            # cannot take the detection of a robot that is being tracked fine.
            recent = [tr for tr in born if t - tr.last_matched_t <= self.cfg.recent_s]
            matches = self._associate(recent, high, dets, meas, t)
            for stage_tracks, cand in ((born, high), (born, low)):
                taken = {tr.track_id for tr, _ in matches}
                used = {j for _, j in matches}
                matches += self._associate([tr for tr in stage_tracks if tr.track_id not in taken],
                                           [j for j in cand if j not in used], dets, meas, t)
            used = {j for _, j in matches}
            for tr, j in matches:
                self._update(tr, dets[j], *meas[j], t, ambiguous=self._ambiguous(tr, j, idx, meas, t))
            orphans = [j for j in high if j not in used and dets[j].conf >= self.cfg.init_conf]
            self._births(alliance, orphans, dets, meas, t)
            self._reacquire(alliance, [j for j in orphans if all(tr.det is not dets[j] for tr in self.tracks)],
                            dets, meas, t)
            self._release_duplicates(alliance, t)
        return self.tracks

    def moved_boxes(self, t: float, horizon_s: float, min_move: float) -> list[np.ndarray]:
        """Image boxes where tracks that have driven at least `min_move` were last matched within `horizon_s`:
        robots, not field structures (those never move), so the static filter must not drop detections there."""
        return [tr.last_box for tr in self.tracks if tr.born and tr.last_box is not None
                and tr.max_disp >= min_move and t - tr.last_matched_t <= horizon_s]

    def _release_duplicates(self, alliance: str, t: float) -> None:
        """Two tracks following one robot (after an occlusion or contact) take turns on its detections.
        After `dup_s` of overlap the one matched less recently is released: it coasts, is skipped by
        association, and is the first choice when an unclaimed robot needs a track."""
        tracks = [tr for tr in self.tracks if tr.alliance == alliance and tr.born and not tr.released]
        for i, a in enumerate(tracks):
            for b in tracks[i + 1:]:
                key = (a.track_id, b.track_id)
                if np.linalg.norm(a.pos - b.pos) < self.sc.birth_min_sep:
                    since = self._dup_since.setdefault(key, t)
                    if t - since >= self.cfg.dup_s and not (a.released or b.released):
                        stale = min((a, b), key=lambda tr: (tr.det is not None, tr.last_matched_t, tr.hits))
                        stale.released = True
                        stale.is_coasting = True
                        stale.det = None
                        del self._dup_since[key]
                else:
                    self._dup_since.pop(key, None)

    def _reacquire(self, alliance: str, orphans: list[int], dets, meas, t: float) -> None:
        """A confident detection nobody claims for `orphan_s`, while two tracks of its alliance sit on
        top of each other, means one track followed the wrong robot: move the staler duplicate onto
        the orphan (the identity locker then corrects its team from the reads)."""
        if not orphans:
            self._orphan_since[alliance] = None
            return
        if self._orphan_since[alliance] is None:
            self._orphan_since[alliance] = t
            return
        if t - self._orphan_since[alliance] < self.cfg.orphan_s:
            return
        j = max(orphans, key=lambda k: dets[k].conf)
        z, R = meas[j]
        released = [tr for tr in self.tracks if tr.alliance == alliance and tr.released]
        tracks = [tr for tr in self.tracks if tr.alliance == alliance and tr.born and not tr.released]
        # With exactly 3 robots per alliance, a track that lost its robot and an unclaimed robot of the
        # same alliance are almost surely the same robot: take the nearest long-coasting track.
        lost = [tr for tr in tracks if tr.det is None and t - tr.last_matched_t >= self.cfg.lost_s]
        dup = [(a, b) for i, a in enumerate(tracks) for b in tracks[i + 1:]
               if np.linalg.norm(a.pos - b.pos) < self.sc.ambiguity_radius]
        if released:
            stale = min(released, key=lambda tr: np.linalg.norm(tr.pos - z))
        elif lost:
            stale = min(lost, key=lambda tr: np.linalg.norm(tr.pos - z))
        elif dup:
            stale = min((tr for pair in dup for tr in pair), key=lambda tr: (tr.det is not None, tr.last_matched_t))
        else:
            return
        stale.x, stale.P = kalman.init_state(z, R, self.sc.max_speed / 2)
        stale.embedding = None
        stale.last_matched_z = None
        stale.released = False
        self._update(stale, dets[j], z, R, t, ambiguous=False)
        stale.reacquired_t = t
        self._orphan_since[alliance] = None

    def _ambiguous(self, tr: Track, j: int, idx: list[int], meas, t: float) -> bool:
        """Another same-alliance detection or track is near: don't trust appearance updates."""
        r = self.sc.ambiguity_radius
        z = meas[j][0]
        near_dets = sum(np.linalg.norm(meas[k][0] - z) < r for k in idx if k != j)
        near_tracks = sum(np.linalg.norm(o.pos - z) < r for o in self.tracks
                          if o is not tr and o.born and o.alliance == tr.alliance)
        return bool(near_dets or near_tracks)

    def update_followed(self, tr: Track, det: Detection, z: np.ndarray, R: np.ndarray, t: float) -> bool:
        """Apply a visually followed box to a track the detector missed this step, if it passes the gate."""
        if tr.det is not None or not tr.born or tr.released or self._cost(tr, det, z, R, t) >= INF:
            return False
        self._update(tr, det, z, R, t, ambiguous=True)
        return True

    def _update(self, tr: Track, det: Detection, z: np.ndarray, R: np.ndarray, t: float, ambiguous: bool) -> None:
        tr.jumped = tr.hits > 0 and float(np.linalg.norm(z - tr.pos)) > self.sc.jump
        tr.x, tr.P = kalman.update(tr.x, tr.P, z, R, self.sc.max_speed)
        tr.is_coasting = False
        tr.last_matched_t = t
        tr.last_matched_z = z.copy()
        tr.origin = z.copy() if tr.origin is None else tr.origin
        tr.max_disp = max(tr.max_disp, float(np.linalg.norm(z - tr.origin)))
        tr.last_box = det.xyxy.copy()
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
