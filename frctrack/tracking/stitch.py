"""One track per robot, decided after the match.

The six paths a run works with are only paths: a path can hand over to another robot, and a robot lost and found
again can come back on another path. Once the teams are named, each robot's stretches are gathered into one track:
named stretches go to their team's track, unnamed ones to the track whose neighbouring stretches they continue best.
Track 0-2 is then red team 0-2 and track 3-5 blue team 0-2 (schedule order).

`sources` decides which path each track takes on each frame; `move` and `regroup` rearrange a run's per-frame
arrays and table accordingly, so that everything written afterwards agrees.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Stretch:
    slot: int
    rows: np.ndarray        # frames, ascending, all detected
    team: int               # index in the alliance, -1 unnamed


def _stretches(matched, team, tracklet, z, t, max_speed: float, margin_m: float, gap_s: float) -> list[Stretch]:
    """Runs of one path's detections that are surely one robot: no long gap or jump, same tracklet and name."""
    out = []
    for k in range(matched.shape[1]):
        idx = np.flatnonzero(matched[:, k])
        if not len(idx):
            continue
        dt = np.diff(t[idx])
        cut = ((dt > gap_s) | (np.linalg.norm(np.diff(z[idx, k], axis=0), axis=1) > max_speed * dt + margin_m)
               | (team[idx[1:], k] != team[idx[:-1], k]) | (tracklet[idx[1:], k] != tracklet[idx[:-1], k]))
        out += [Stretch(k, part, int(team[part[0], k])) for part in np.split(idx, np.flatnonzero(cut) + 1)]
    return out


def _fit(source: np.ndarray, s: Stretch, z, t, max_speed: float, margin_m: float) -> float | None:
    """How well stretch `s` continues a track (`source`: the path it takes per frame, -1 none): metres beyond what
    could be driven count heavily, plain distance a little. None when the track is busy during the stretch."""
    if (source[s.rows] >= 0).mean() > 0.2:
        return None
    before = np.flatnonzero(source[:s.rows[0]] >= 0)[-1:]
    after = s.rows[-1] + 1 + np.flatnonzero(source[s.rows[-1] + 1:] >= 0)[:1]
    costs = []
    for edge, side in ((s.rows[0], before), (s.rows[-1], after)):
        if len(side):
            j = int(side[0])
            dist = float(np.linalg.norm(z[edge, s.slot] - z[j, source[j]]))
            dt = abs(float(t[edge] - t[j]))
            costs.append(max(0.0, dist - max_speed * dt - margin_m) * 10.0 + dist / (1.0 + dt))
    return float(np.mean(costs)) if costs else 5.0


def sources(matched: np.ndarray, team: np.ndarray, tracklet: np.ndarray, z: np.ndarray, t: np.ndarray,
            max_speed: float, margin_m: float = 0.5, gap_s: float = 0.5) -> np.ndarray:
    """[F, 6]: the path each output track takes on each frame, -1 none. `matched` [F, 6] marks detections,
    `team` the alliance index named for them (-1 none), `z` [F, 6, 2] their field positions, `t` [F] seconds."""
    matched = matched & np.isfinite(z[:, :, 0])
    source = np.full(matched.shape, -1)
    every = _stretches(matched, team, tracklet, z, t, max_speed, margin_m, gap_s)
    for base in (0, 3):
        mine = sorted((s for s in every if base <= s.slot < base + 3), key=lambda s: -len(s.rows))
        for s in (s for s in mine if s.team >= 0):                 # a team's own stretches first, longest first
            k = base + s.team
            free = s.rows[source[s.rows, k] < 0]
            source[free, k] = s.slot
        for s in (s for s in mine if s.team < 0):
            fits = [(c, k) for k in range(base, base + 3)
                    if (c := _fit(source[:, k], s, z, t, max_speed, margin_m)) is not None]
            if fits:
                k = min(fits)[1]
                free = s.rows[source[s.rows, k] < 0]
                source[free, k] = s.slot
    return source


def move(values: np.ndarray, source: np.ndarray, empty) -> np.ndarray:
    """A [F, 6, ...] array rearranged by `source`; `empty` where a track takes nothing."""
    out = values[np.arange(len(source))[:, None], np.maximum(source, 0)].copy()
    out[source < 0] = empty
    return out


def carry(values: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Like `move`, but a track taking nothing keeps its last value (NaN before its first)."""
    out = move(values.astype(float), source, np.nan)
    flat = out.reshape(len(source), 6, -1)
    for k in range(6):
        flat[:, k] = pd.DataFrame(flat[:, k]).ffill().to_numpy()
    return out


def born(source: np.ndarray) -> np.ndarray:
    return np.maximum.accumulate(source >= 0, axis=0)


def switched(source: np.ndarray) -> np.ndarray:
    """Where a track starts taking another path than it last took."""
    out = np.zeros(source.shape, bool)
    for k in range(source.shape[1]):
        idx = np.flatnonzero(source[:, k] >= 0)
        out[idx[1:], k] = source[idx[1:], k] != source[idx[:-1], k]
    return out


def names_between(team: np.ndarray, source: np.ndarray) -> np.ndarray:
    """`team` (already moved) with each gap named too, when the track carries the same team on both sides."""
    out = team.copy()
    for k in range(source.shape[1]):
        idx = np.flatnonzero(source[:, k] >= 0)
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a > 1 and team[a, k] == team[b, k]:
                out[a + 1:b, k] = team[a, k]
    return out


def regroup(rows: pd.DataFrame, source: np.ndarray) -> pd.DataFrame:
    """The per-frame table (6 rows a frame, in slot order) with each track taking the rows `source` says."""
    F = len(source)
    here = np.arange(F * 6).reshape(F, 6)
    order = np.where(source >= 0, here - np.arange(6) + source, here).ravel()
    out = rows.iloc[order].reset_index(drop=True)
    out["track_id"] = rows["track_id"].to_numpy()
    out["alliance"] = rows["alliance"].to_numpy()
    empty = (source < 0).ravel()
    for column in ("box_x1", "box_y1", "box_x2", "box_y2", "box_conf", "bumper_x1", "bumper_y1", "bumper_x2", "bumper_y2"):
        out.loc[empty, column] = np.nan
    out.loc[empty, "is_coasting"] = True
    out["born"] = born(source).ravel()
    for column in ("x_f", "y_f", "vx_f", "vy_f"):
        values = rows[column].to_numpy(float).reshape(F, 6)
        out[column] = carry(values, source).ravel()
    return out
