"""Offline Rauch-Tung-Striebel smoothing of one track's positions (identity is not touched)."""
from __future__ import annotations

import math

import numpy as np

from frctrack.tracking import kalman


def rts_smooth(t: np.ndarray, z: np.ndarray, R: np.ndarray, q_accel: float, max_speed: float,
               coast_tau_s: float = 1.0, breaks: np.ndarray | None = None, v_sigma: float = 2.5) -> np.ndarray:
    """t (N,), z (N, 2) with NaN rows where unmatched, R (N, 2, 2). Velocity decays while coasting
    (as in the tracker); `breaks` (N,) bool marks rows where the track was moved to another robot,
    so the smoother restarts there instead of blending two robots. Returns (N, 4) [x, y, vx, vy];
    rows before the first measurement are NaN."""
    n = len(t)
    out = np.full((n, 4), np.nan)
    br = np.zeros(n, bool) if breaks is None else np.asarray(breaks, bool)
    starts = [0] + [i for i in range(1, n) if br[i]]
    for a, b in zip(starts, starts[1:] + [n]):
        out[a:b] = _segment(t[a:b], z[a:b], R[a:b], q_accel, max_speed, coast_tau_s, v_sigma)
    return out


def _segment(t, z, R, q_accel, max_speed, coast_tau_s, v_sigma) -> np.ndarray:
    n = len(t)
    out = np.full((n, 4), np.nan)
    have = np.where(np.isfinite(z[:, 0]))[0]
    if not len(have):
        return out
    i0 = int(have[0])
    xs, Ps, xp, Pp, Fs = [None] * n, [None] * n, [None] * n, [None] * n, [None] * n
    x, P = kalman.init_state(z[i0], R[i0], v_sigma)
    coasting = False
    for i in range(i0, n):
        if i > i0:
            dt = float(t[i] - t[i - 1])
            decay = math.exp(-dt / coast_tau_s) if coasting else 1.0
            F = np.eye(4)
            F[0, 2] = F[1, 3] = dt
            F[2, 2] = F[3, 3] = decay
            Fs[i] = F
            x, P = kalman.predict(x, P, dt, q_accel, decay)
        xp[i], Pp[i] = x.copy(), P.copy()
        measured = bool(np.isfinite(z[i, 0]))
        if measured and i > i0:
            x, P = kalman.update(x, P, z[i], R[i], max_speed)
        coasting = not measured
        xs[i], Ps[i] = x.copy(), P.copy()
    sm, Psm = xs[n - 1].copy(), Ps[n - 1]
    out[n - 1] = sm
    for i in range(n - 2, i0 - 1, -1):
        F = Fs[i + 1]
        C = Ps[i] @ F.T @ np.linalg.pinv(Pp[i + 1])
        sm = xs[i] + C @ (sm - xp[i + 1])
        Psm = Ps[i] + C @ (Psm - Pp[i + 1]) @ C.T
        speed = float(np.hypot(sm[2], sm[3]))
        if speed > max_speed:
            sm[2:] *= max_speed / speed
        out[i] = sm
    return out


def _name_near(team, t, rows, i: int, step: int, within_s: float) -> int:
    """The team of detection `i`; if it has none, the nearest named detection of the same track walking from it
    (`step` -1 back, +1 on) over detections at most 1 s apart and at most `within_s` from `i`. -1 if there is none."""
    k, here = int(rows.searchsorted(i)), i
    while 0 <= k < len(rows):
        row = rows[k]
        if team[row] >= 0:
            if row == i or (abs(t[row] - t[i]) <= within_s and abs(t[row] - t[here]) <= 1.0):
                return int(team[row])
            break
        if abs(t[row] - t[i]) > within_s or abs(t[row] - t[here]) > 1.0:
            break
        here, k = row, k + step
    return -1


def fill_gaps(tracks, max_speed: float, margin_m: float = 0.5, max_interp_s: float = 0.0, max_hold_s: float = 0.0,
              name_held_s: float = -1.0, name_near_s: float = 0.0):
    """Offline positions while a robot is not detected (in place, on the per-frame table): a gap between two
    detections of the same team, reachable at `max_speed`, is interpolated linearly; any other gap (team
    changes, too far, or no later detection) holds the last detected position instead of extrapolating.
    A position far from any detection is a guess: gaps longer than `max_interp_s` are not interpolated, and a held
    position is reported for at most `max_hold_s` (0 = no limit), after which the robot has no position.
    A held position may be where another robot now is, so it keeps its team only for `name_held_s` (-1 = no limit).
    A robot half out of sight often ends in a few detections that carry no name: where one track is one robot,
    `name_near_s` lets such an end count as the team its track had that shortly before (or after), and the gap is
    bridged and named like any other (0 = off).
    Sets `pos_source`: 0 detected, 1 interpolated, 2 held at the last detection or unknown; vx/vy follow."""
    import numpy as np
    import pandas as pd

    tracks["pos_source"] = np.where(tracks["is_coasting"].to_numpy(bool), 2, 0).astype(np.int8)
    for _, g in tracks.groupby("track_id"):
        g = g.sort_values("frame")
        idx = g.index.to_numpy()
        t = g["match_time_s"].to_numpy(float)
        xy = g[["x_m", "y_m"]].to_numpy(float).copy()
        seen = ~g["is_coasting"].to_numpy(bool) & np.isfinite(xy).all(axis=1)
        team = g["team"].astype("Int64").fillna(-1).to_numpy(int)
        src = np.where(seen, 0, 2).astype(np.int8)
        rows = np.where(seen)[0]
        for a, b in zip(rows, np.r_[rows[1:], len(xy)]):
            if b - a <= 1:
                continue
            gap = slice(a + 1, b)
            first, then = team[a], team[b] if b < len(xy) else -1
            if name_near_s and b < len(xy):
                first = _name_near(team, t, rows, a, -1, name_near_s)
                then = _name_near(team, t, rows, b, +1, name_near_s)
            if b < len(xy) and first >= 0 and first == then and \
                    (not max_interp_s or t[b] - t[a] <= max_interp_s) and \
                    np.linalg.norm(xy[b] - xy[a]) <= max_speed * (t[b] - t[a]) + margin_m:
                w = ((t[gap] - t[a]) / max(t[b] - t[a], 1e-9))[:, None]
                xy[gap] = (1 - w) * xy[a] + w * xy[b]
                src[gap] = 1
                if team[a] != first or team[b] != first:        # (named ends: the gap carries the name already)
                    tracks.loc[idx[gap], "team"] = int(first)
            else:
                xy[gap] = xy[a]
                if max_hold_s:
                    xy[a + 1:b][t[a + 1:b] - t[a] > max_hold_s + 1e-9] = np.nan
        born = np.zeros(len(xy), bool)                       # from the first detection on
        if len(rows):
            born[rows[0]:] = True
        if name_held_s >= 0 and len(rows):
            last = np.maximum.accumulate(np.where(seen, t, -np.inf))
            nameless = born & (src == 2) & ~seen & (t - last > name_held_s + 1e-9)
            tracks.loc[idx[nameless], "team"] = pd.NA
            for column, value in (("identity_confidence", 0.0), ("is_locked", False)):
                if column in tracks:
                    tracks.loc[idx[nameless], column] = value
        xy[~born] = np.nan                                   # not yet seen: stays unknown
        dt = np.gradient(t) if len(t) > 1 else np.ones_like(t)
        v = (np.gradient(xy, axis=0) if len(t) > 1 else np.zeros_like(xy)) / np.where(dt > 0, dt, np.inf)[:, None]
        tracks.loc[idx, ["x_m", "y_m"]] = xy
        tracks.loc[idx, ["vx", "vy"]] = np.where(seen[:, None], g[["vx", "vy"]].to_numpy(float), v)
        tracks.loc[idx, "pos_source"] = src
    return tracks
