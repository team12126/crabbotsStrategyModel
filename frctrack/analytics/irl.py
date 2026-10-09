"""Maximum-entropy inverse RL on discretized field trajectories (optional Phase 10).

The field is a grid (cell_m metres); a robot moves between neighbouring cells (9 actions incl.
staying) every dt seconds. The reward is linear in per-cell features (zones from the season's field
config, own/opponent half, distance to each hub). For a trajectory segment, maximum-entropy IRL
(Ziebart et al. 2008: finite-horizon soft value iteration + forward state-visitation pass) finds the
reward weights that make the observed path most likely; the weights summarise what the robot was
"going for" (a reward map over the field). They are used as extra role features and the model is
kept only if that beats roles v2 on held-out windows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from frctrack.analytics.interactions import Timeline
from frctrack.calibration.field import Field

MOVES = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
FEATURE_NAMES = ["own_scoring", "opp_scoring", "own_source", "own_half", "near_own_hub", "near_opp_hub", "near_wall"]


class Grid:
    def __init__(self, field: Field, cell_m: float = 1.0):
        self.field = field
        self.cell = cell_m
        self.nx = int(np.ceil(field.length / cell_m))
        self.ny = int(np.ceil(field.width / cell_m))
        self.n = self.nx * self.ny
        nxt = np.zeros((self.n, len(MOVES)), int)
        for s in range(self.n):
            ix, iy = divmod(s, self.ny)
            for a, (dx, dy) in enumerate(MOVES):
                jx, jy = min(max(ix + dx, 0), self.nx - 1), min(max(iy + dy, 0), self.ny - 1)
                nxt[s, a] = jx * self.ny + jy
        self.next = nxt

    def centre(self, s: int) -> np.ndarray:
        ix, iy = divmod(s, self.ny)
        return np.array([(ix + 0.5) * self.cell, (iy + 0.5) * self.cell])

    def state(self, xy: np.ndarray) -> int:
        ix = int(np.clip(xy[0] // self.cell, 0, self.nx - 1))
        iy = int(np.clip(xy[1] // self.cell, 0, self.ny - 1))
        return ix * self.ny + iy

    def features(self, alliance: str) -> np.ndarray:
        """(n_states, k) per-cell features for a robot of `alliance`."""
        f = self.field
        opp = "blue" if alliance == "red" else "red"
        hubs = {name: np.mean(p, axis=0) for name, p in f.obstacles.items()}
        own_hub = next((c for k, c in hubs.items() if alliance in k), np.array([f.length / 2, f.width / 2]))
        opp_hub = next((c for k, c in hubs.items() if opp in k), np.array([f.length / 2, f.width / 2]))
        rows = []
        for s in range(self.n):
            c = self.centre(s)
            rows.append([f.in_zone(c, alliance, "scoring"), f.in_zone(c, opp, "scoring"), f.in_zone(c, alliance, "source"),
                         f.own_half(c[0], alliance),
                         np.exp(-np.linalg.norm(c - own_hub) / 2.0), np.exp(-np.linalg.norm(c - opp_hub) / 2.0),
                         float(min(c[0], f.length - c[0], c[1], f.width - c[1]) < 1.0)])
        return np.asarray(rows, float)


def maxent_irl(grid: Grid, phi: np.ndarray, trajs: list[np.ndarray], iters: int = 60, lr: float = 0.2,
               l2: float = 0.1) -> np.ndarray:
    """Reward weights theta (k,) for state-index trajectories `trajs` (each (T,))."""
    k = phi.shape[1]
    theta = np.zeros(k)
    T = max(len(t) for t in trajs)
    emp = np.mean([phi[t].sum(axis=0) for t in trajs], axis=0)
    p0 = np.bincount([t[0] for t in trajs], minlength=grid.n) / len(trajs)
    for _ in range(iters):
        r = phi @ theta
        # Backward pass: soft-max policy over a horizon of T steps.
        V = np.zeros(grid.n)
        policies = []
        for _t in range(T - 1):
            Q = r[:, None] + V[grid.next]
            m = Q.max(axis=1)
            e = np.exp(Q - m[:, None])
            z = e.sum(axis=1)
            V = m + np.log(z)                      # soft max over actions (logsumexp)
            policies.append(e / z[:, None])
        policies.reverse()
        # Forward pass: expected state visitation.
        d = p0.copy()
        exp_counts = d.copy()
        nxt = grid.next.ravel()
        for pol in policies:
            d = np.bincount(nxt, weights=(d[:, None] * pol).ravel(), minlength=grid.n)
            exp_counts += d
        grad = emp - phi.T @ exp_counts - l2 * theta
        theta += lr * grad / T
    return theta


def to_states(grid: Grid, pos: np.ndarray, hz: float, dt: float) -> np.ndarray:
    step = max(1, int(round(dt * hz)))
    p = pos[::step]
    p = p[np.isfinite(p).all(axis=1)]
    return np.array([grid.state(x) for x in p], int)


def window_rewards(tl: Timeline, field: Field, windows: pd.DataFrame, context_s: float = 10.0,
                   dt: float = 0.5, cell_m: float = 1.0) -> pd.DataFrame:
    """IRL reward weights for each (team, window) from the trajectory in [t0 - context, t1 + context]."""
    grid = Grid(field, cell_m)
    hz = 1.0 / (tl.t[1] - tl.t[0]) if len(tl.t) > 1 else 10.0
    phis = {a: grid.features(a) for a in ("red", "blue")}
    rows = []
    for w in windows.itertuples():
        k = tl.teams.index(int(w.team))
        sel = (tl.t >= w.t0 - context_s) & (tl.t <= w.t1 + context_s)
        states = to_states(grid, tl.pos[sel, k], hz, dt)
        theta = maxent_irl(grid, phis[tl.alliances[k]], [states]) if len(states) >= 4 else np.zeros(len(FEATURE_NAMES))
        rows.append({f"irl_{n}": float(v) for n, v in zip(FEATURE_NAMES, theta)})
    return pd.DataFrame(rows, index=windows.index)
