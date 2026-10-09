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
