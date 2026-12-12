"""Whole-match association: choose each alliance's three robot paths with the whole match in view.

The frame-by-frame tracker has to decide at once which detection continues which track, and one wrong decision
(a referee's head, a scenery box, two robots touching) can hold a track for a long time. Offline there is no hurry:

1. Detections are joined into short *pieces* only where there is no doubt; where two choices are equally good the
   piece ends.
2. The three paths through those pieces that explain the most detections are found as a min-cost flow (a linear
   programme whose solution is whole numbers). A link between two pieces costs more the longer the gap, the further
   the robot would have had to drive, and the less the two look alike. So a choice at any moment can use what
   happens later.

Works in field metres. `PlannedTracker` then plays the chosen paths back through the same loop the online tracker
uses, so reading, naming and smoothing are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import csr_matrix

from frctrack.config import OfflineConfig, TrackingConfig
from frctrack.detection.infer import Detection
from frctrack.tracking.tracker import ALLIANCES, Tracker


@dataclass
class Obs:
    """One detection placed on the field."""
    r: int                              # processed frame
    t: float
    z: np.ndarray                       # field position, m
    det: Detection
    look: np.ndarray | None = None      # appearance vector, when one was taken


@dataclass
class Piece:
    obs: list = field(default_factory=list)
    v: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def add(self, o: Obs) -> None:
        if self.obs:
            step = (o.z - self.obs[-1].z) / max(1e-3, o.t - self.obs[-1].t)
            self.v = 0.8 * self.v + 0.2 * np.clip(step, -5.0, 5.0)
        self.obs.append(o)


def _box_overlap(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(intersection over union, share of the smaller box inside the other)."""
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    sa, sb = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return inter / (sa + sb - inter + 1e-9), inter / (min(sa, sb) + 1e-9)


def distinct(obs: list[Obs], p: OfflineConfig) -> list[Obs]:
    """Drop second boxes on the same robot (the surer one stays)."""
    out: list[Obs] = []
    for o in sorted(obs, key=lambda o: -o.det.conf):
        for k in out:
            iou, inside = _box_overlap(o.det.xyxy, k.det.xyxy)
            if iou > p.dup_iou or (inside > p.dup_inside and np.linalg.norm(o.z - k.z) < p.dup_m):
                break
        else:
            out.append(o)
    return out


def make_pieces(frames: list[list[Obs]], p: OfflineConfig) -> list[Piece]:
    """`frames`: per processed frame, one alliance's detections."""
    done: list[Piece] = []
    live: list[Piece] = []
    for obs in frames:
        obs = distinct(obs, p)
        if not obs:
            continue
        t = obs[0].t
        done += [q for q in live if t - q.obs[-1].t > p.piece_gap_s]
        live = [q for q in live if t - q.obs[-1].t <= p.piece_gap_s]
        taken: set[int] = set()
        ended: set[int] = set()
        if live:
            last = np.array([q.obs[-1].z for q in live])
            ahead = np.array([q.obs[-1].z + q.v * (t - q.obs[-1].t) for q in live])
            gate = np.minimum([p.piece_gate_m + p.piece_speed * (t - q.obs[-1].t) for q in live], 1.5)
            z = np.array([o.z for o in obs])
            d = np.minimum(np.linalg.norm(ahead[:, None] - z[None], axis=2), np.linalg.norm(last[:, None] - z[None], axis=2))
            ok = d <= gate[:, None]
            # Stop, rather than guess, where two nearly equal choices are close by.
            close = ok & (d <= p.crowd_m)
            for i in np.flatnonzero(close.sum(1) > 1):
                best = np.sort(d[i][close[i]])[:2]
                if best[1] - best[0] <= p.ambiguous_m:
                    ended.add(int(i))
            for j in np.flatnonzero(close.sum(0) > 1):
                who = np.flatnonzero(close[:, j])
                best = np.sort(d[who, j])[:2]
                if best[1] - best[0] <= p.ambiguous_m:
                    ended.update(int(i) for i in who)
            for i, j in zip(*linear_sum_assignment(np.where(ok, d, 1e6))):
                if ok[i, j] and int(i) not in ended:
                    live[i].add(obs[j])
                    taken.add(int(j))
        done += [live[i] for i in ended]
        live = [q for i, q in enumerate(live) if i not in ended]
        for j, o in enumerate(obs):
            if j not in taken:
                q = Piece()
                q.add(o)
                live.append(q)
    return done + live


def reward(q: Piece, frame_s: float, p: OfflineConfig) -> float:
    """Seconds of detection, weighted by how sure the detector was. Something weakly detected that never moves
    counts for little: scenery."""
    conf = np.array([o.det.conf for o in q.obs])
    r = float(np.clip(np.minimum(conf, p.conf_cap) - p.conf_floor, 0.0, None).sum()) * frame_s
    z = np.array([o.z for o in q.obs])
    if (q.obs[-1].t - q.obs[0].t >= p.still_s and np.median(conf) < p.still_conf
            and np.linalg.norm(z - np.median(z, axis=0), axis=1).max() < p.still_m):
        r *= p.still_weight
    return r


def _look(obs: list[Obs]) -> np.ndarray | None:
    v = [o.look for o in obs if o.look is not None]
    if not v:
        return None
    m = np.mean(v, axis=0)
    return m / max(1e-9, float(np.linalg.norm(m)))


def best_paths(pieces: list[Piece], t0: float, t1: float, frame_s: float, p: OfflineConfig,
               k: int = 3) -> list[list[Piece]]:
    """Up to `k` chains of pieces, no piece used twice, with the most reward after paying for the links."""
    pieces = sorted((q for q in pieces if len(q.obs) > 1 or q.obs[0].det.conf >= p.single_conf), key=lambda q: q.obs[0].t)
    n = len(pieces)
    if not n:
        return []
    start = np.array([q.obs[0].t for q in pieces])
    end = np.array([q.obs[-1].t for q in pieces])
    first = np.array([np.median([o.z for o in q.obs[:3]], axis=0) for q in pieces])
    last = np.array([np.median([o.z for o in q.obs[-3:]], axis=0) for q in pieces])
    head = [_look(q.obs[:90]) for q in pieces]
    tail = [_look(q.obs[-90:]) for q in pieces]
    rew = np.array([reward(q, frame_s, p) for q in pieces])
    src: list[int] = []
    dst: list[int] = []
    cost: list[float] = []
    for i in range(n):
        lo = int(np.searchsorted(start, end[i], side="right"))
        hi = int(np.searchsorted(start, end[i] + p.max_gap_s, side="right"))
        if hi <= lo:
            continue
        gap = start[lo:hi] - end[i]
        reach = p.v_max * gap + p.link_margin_m
        dist = np.linalg.norm(first[lo:hi] - last[i], axis=1)
        unlike = np.array([0.3 if tail[i] is None or head[j] is None else 1.0 - float(tail[i] @ head[j])
                           for j in range(lo, hi)])
        c = p.link_cost + p.gap_cost * gap + p.dist_cost * dist / reach + p.look_cost * unlike
        good = np.flatnonzero(dist <= reach)
        good = good[np.argsort(c[good] - np.minimum(rew[lo + good], 1.0))][:p.successors]      # the links worth most
        src += [i] * len(good)
        dst += (lo + good).tolist()
        cost += c[good].tolist()
    src_a, dst_a = np.array(src, int), np.array(dst, int)
    m = len(src_a)
    # Variables: s (a path starts at piece i), y (link i -> j), e (a path ends at i).
    gain = np.r_[rew - p.end_cost * (start - t0), rew[dst_a] - np.array(cost), -p.end_cost * (t1 - end)]
    S, Y, E = np.arange(n), n + np.arange(m), n + m + np.arange(n)
    A_eq = csr_matrix((np.r_[np.ones(n), np.ones(m), -np.ones(n), -np.ones(m)],                # what goes in goes out
                       (np.r_[S, dst_a, S, src_a], np.r_[S, Y, E, Y])), shape=(n, 2 * n + m))
    A_ub = csr_matrix((np.ones(n + m + n), (np.r_[S, dst_a, np.full(n, n)], np.r_[S, Y, S])),  # a piece once; k paths
                      shape=(n + 1, 2 * n + m))
    res = linprog(-gain, A_ub=A_ub, b_ub=np.r_[np.ones(n), k], A_eq=A_eq, b_eq=np.zeros(n), bounds=(0, 1),
                  method="highs-ds")
    if not res.success:
        raise RuntimeError(f"path search failed: {res.message}")
    follows = {int(i): int(j) for i, j, v in zip(src_a, dst_a, res.x[n:n + m]) if v > 0.5}
    out = []
    for i in np.flatnonzero(res.x[:n] > 0.5):
        chain, j = [], int(i)
        while j is not None:
            chain.append(pieces[j])
            j = follows.get(j)
        out.append(chain)
    return sorted(out, key=lambda chain: chain[0].obs[0].t)


def plan_match(seen: dict[str, list[list[Obs]]], times: list[float], fps: float,
               p: OfflineConfig) -> list[dict[int, tuple[Obs, bool]]]:
    """`seen[alliance][r]`: that alliance's detections on processed frame r. Returns, per frame,
    {track slot: (detection, broke)}; slots 0-2 are red, 3-5 blue. `broke` marks the first detection after a link
    worth doubting (a long gap or a large step), where smoothing restarts and the team is decided afresh."""
    plan: list[dict[int, tuple[Obs, bool]]] = [{} for _ in times]
    for a, alliance in enumerate(ALLIANCES):
        sure = seen[alliance]
        if p.plan_conf > p.min_conf:
            sure = [[o for o in obs if o.det.conf >= p.plan_conf] for obs in sure]
        chains = best_paths(make_pieces(sure, p), times[0], times[-1], 1.0 / fps, p)
        for k, chain in enumerate(chains):
            prev: Obs | None = None
            for q in chain:
                broke = prev is not None and (q.obs[0].t - prev.t > p.break_gap_s
                                              or np.linalg.norm(q.obs[0].z - prev.z) > p.break_dist_m)
                for o in q.obs:
                    plan[o.r][3 * a + k] = (o, broke)
                    broke = False
                prev = q.obs[-1]
        if p.plan_conf > p.min_conf:
            follow_faint(plan, range(3 * a, 3 * a + 3), seen[alliance], times, p)
    return plan


def follow_faint(plan: list[dict[int, tuple[Obs, bool]]], slots, seen: list[list[Obs]], times: list[float],
                 p: OfflineConfig) -> None:
    """Weak detections do not choose the paths; they only carry a chosen path on. From each end of a stretch of
    sure detections, forwards and then backwards, take the weak detection that continues it, for as long as there
    is one at least every `faint_gap_s`."""
    faint, used = [], []
    for r, obs in enumerate(seen):
        mine = [plan[r][s][0] for s in slots if s in plan[r]]
        used.append({id(o) for o in mine})
        faint.append([o for o in distinct(obs, p) if o.det.conf < p.plan_conf
                      and all(_box_overlap(o.det.xyxy, m.det.xyxy)[0] <= p.dup_iou for m in mine)])
    anchors = [{s: plan[r][s] for s in slots if s in plan[r]} for r in range(len(plan))]
    for order in (range(len(plan)), range(len(plan) - 1, -1, -1)):
        backwards = order.step < 0
        last: dict[int, tuple[Obs, int]] = {}                  # slot -> (where it was last, in which frame)
        for r in order:
            for s, (o, _) in anchors[r].items():
                last[s] = (o, r)
            free = [o for o in faint[r] if id(o) not in used[r]]
            want = [s for s in last if s not in plan[r] and abs(times[r] - last[s][0].t) <= p.faint_gap_s]
            if not free or not want:
                continue
            d = np.array([[np.linalg.norm(o.z - last[s][0].z) for o in free] for s in want])
            gate = np.minimum([p.piece_gate_m + p.piece_speed * abs(times[r] - last[s][0].t) for s in want], 1.5)
            ok = d <= gate[:, None]
            for i, j in zip(*linear_sum_assignment(np.where(ok, d, 1e6))):
                if not ok[i, j]:
                    continue
                s, o, broke = want[i], free[j], False
                if backwards:                                  # a break belongs to the first detection after it
                    was, at = last[s]
                    broke = plan[at][s][1]
                    plan[at][s] = (was, False)
                plan[r][s] = (o, broke)
                used[r].add(id(o))
                last[s] = (o, r)


class PlannedTracker(Tracker):
    """The online tracker's interface, playing back a plan: `step` is called once per processed frame, with the
    same detection objects the plan was made from."""

    def __init__(self, cfg: TrackingConfig, plan: list[dict[int, tuple[Obs, bool]]]):
        super().__init__(cfg, "field")
        self.plan = plan
        self.r = -1

    def step(self, t, dets, measure):
        self.r += 1
        here = self.plan[self.r]
        for tr in self.tracks:
            tr.det, tr.jumped, tr.is_coasting = None, False, True
            if tr.track_id not in here:
                continue
            o, broke = here[tr.track_id]
            dt = t - tr.last_matched_t
            v = (o.z - tr.x[:2]) / max(1e-3, dt) if tr.born and dt < 0.5 else np.zeros(2)
            tr.x = np.r_[o.z, 0.5 * tr.x[2:] + 0.5 * np.clip(v, -5.0, 5.0)]
            tr.born, tr.is_coasting, tr.det, tr.last_matched_t = True, False, o.det, t
            tr.last_matched_z, tr.last_box = o.z.copy(), o.det.xyxy.copy()
            tr.hits += 1
            if broke:
                tr.reacquired_t = t
        return self.tracks
