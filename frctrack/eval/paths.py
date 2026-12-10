"""Scoring a run against hand-tracked robot paths (full-match ground truth in field metres).

Ground truth is one file per robot, <gt_dir>/<match_key>/<team>.json:
`{"team", "match_t0_frame", "video": {"fps"}, "keyframes": [{"frame", "state", "field_xy", "view"}]}`.
`frame` indexes the same source video as tracks.parquet; states "visible" and "estimated" carry a
position (field metres), any other state means the annotator could not place the robot.

Rules:
- each robot is scored on a regular time grid (`step_s`), at the placed keyframe nearest each grid
  point (within half a step);
- at that frame every robot with a known position (its keyframe, or interpolated across gaps up to
  `max_gap_s`) is assigned one-to-one to the run's robots by distance, within `radius_m`, so two
  real robots cannot both claim one track;
- a sample is tracked if assigned, then right / wrong / unnamed by the team shown on that track;
- samples outside the processed part of the video are left out and counted.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PLACED = ("visible", "estimated")


@dataclass
class RobotPath:
    team: int
    fps: float
    t0: float                    # source frame of the match start
    frames: np.ndarray           # (N,) keyframes, sorted
    xy: np.ndarray               # (N, 2), NaN where the robot was not placed
    state: np.ndarray            # (N,) str
    view: np.ndarray             # (N,) str: camera view the annotator used

    def at(self, frame: float, max_gap_s: float) -> np.ndarray:
        """Position at a source frame: the keyframe, or between two placed neighbours."""
        i = int(np.searchsorted(self.frames, frame))
        if i < len(self.frames) and self.frames[i] == frame:
            return self.xy[i]
        if i == 0 or i == len(self.frames) or (self.frames[i] - self.frames[i - 1]) / self.fps > max_gap_s:
            return np.full(2, np.nan)
        w = (frame - self.frames[i - 1]) / (self.frames[i] - self.frames[i - 1])
        return (1 - w) * self.xy[i - 1] + w * self.xy[i]            # NaN if either end is unplaced

    def samples(self, step_s: float) -> list[int]:
        """Indices of the placed keyframes to score: the nearest one to each grid point."""
        placed = np.flatnonzero(np.isfinite(self.xy[:, 0]))
        if not len(placed):
            return []
        f, step = self.frames[placed], step_s * self.fps
        grid = self.t0 + step * np.arange(np.floor((f[0] - self.t0) / step), np.ceil((f[-1] - self.t0) / step) + 1)
        hi = np.clip(np.searchsorted(f, grid), 0, len(f) - 1)
        lo = np.clip(hi - 1, 0, len(f) - 1)
        near = np.where(np.abs(grid - f[lo]) <= np.abs(f[hi] - grid), lo, hi)
        return sorted({int(placed[j]) for g, j in zip(grid, near) if abs(g - f[j]) <= step / 2})


def load_paths(match_dir: Path) -> list[RobotPath]:
    out = []
    for file in sorted(Path(match_dir).glob("*.json")):
        d = json.loads(file.read_text(encoding="utf-8"))
        kfs = sorted(d["keyframes"], key=lambda k: k["frame"])
        xy = [k["field_xy"] if k.get("state") in PLACED and k.get("field_xy") else (np.nan, np.nan) for k in kfs]
        out.append(RobotPath(int(d["team"]), float(d["video"]["fps"]), float(d["match_t0_frame"]),
                         np.array([k["frame"] for k in kfs], float), np.array(xy, float).reshape(-1, 2),
                         np.array([k.get("state") for k in kfs], object),
                         np.array([k.get("view") for k in kfs], object)))
    return out


class RunRobots:
    """The run's robots at any source frame (interpolated between processed frames)."""

    def __init__(self, tracks: pd.DataFrame):
        t = tracks.sort_values(["frame", "track_id"])
        self.frames = np.sort(t["frame"].unique()).astype(float)
        n = len(self.frames)
        k = int(t["track_id"].max()) + 1
        row = np.searchsorted(self.frames, t["frame"].to_numpy(float))
        col = t["track_id"].to_numpy(int)
        self.xy = np.full((n, k, 2), np.nan)
        self.xy[row, col] = t[["x_m", "y_m"]].to_numpy(float)
        self.team = np.full((n, k), -1)
        self.team[row, col] = t["team"].astype("Int64").fillna(-1).to_numpy(int)
        self.spacing = float(np.median(np.diff(self.frames))) if n > 1 else 1.0

    def covers(self, frame: float) -> bool:
        return self.frames[0] <= frame <= self.frames[-1]

    def at(self, frame: float) -> tuple[np.ndarray, np.ndarray]:
        hi = min(int(np.searchsorted(self.frames, frame)), len(self.frames) - 1)
        lo = max(hi - 1, 0)
        near = lo if frame - self.frames[lo] <= self.frames[hi] - frame else hi
        span = self.frames[hi] - self.frames[lo]
        if self.frames[hi] == frame or span == 0 or span > 2 * self.spacing:
            if abs(self.frames[near] - frame) > self.spacing / 2:
                return np.full(self.xy.shape[1:], np.nan), self.team[near]
            return self.xy[near], self.team[near]
        w = (frame - self.frames[lo]) / span
        xy = (1 - w) * self.xy[lo] + w * self.xy[hi]
        # A track present on one side only counts if that side is the nearer processed frame.
        only = ~np.isfinite(xy[:, 0]) & np.isfinite(self.xy[near][:, 0])
        xy[only] = self.xy[near][only]
        return xy, self.team[near]


def score_samples(paths: list[RobotPath], tracks: pd.DataFrame, radius_m: float = 1.0, step_s: float = 0.25,
                  max_gap_s: float = 1.0) -> pd.DataFrame:
    """One row per scored (robot, time): team, frame, state, view, processed, matched, shown (team on the
    assigned track, -1 unnamed), error_m."""
    run = RunRobots(tracks)
    rows = []
    for r, path in enumerate(paths):
        for i in path.samples(step_s):
            frame = path.frames[i]
            row = {"team": path.team, "frame": int(frame), "state": path.state[i], "view": path.view[i],
                   "processed": run.covers(frame), "matched": False, "shown": -1, "error_m": np.nan}
            rows.append(row)
            if not row["processed"]:
                continue
            truth = np.array([p.at(frame, max_gap_s) for p in paths])
            truth[r] = path.xy[i]
            gt_i = np.flatnonzero(np.isfinite(truth[:, 0]))
            xy, team = run.at(frame)
            hyp = np.flatnonzero(np.isfinite(xy[:, 0]))
            if not len(hyp):
                continue
            dist = np.linalg.norm(truth[gt_i][:, None] - xy[hyp][None], axis=2)
            a, b = linear_sum_assignment(np.where(dist <= radius_m, dist, 1e6))
            for i_gt, i_hyp in zip(a, b):
                if gt_i[i_gt] == r and dist[i_gt, i_hyp] <= radius_m:
                    row.update(matched=True, shown=int(team[hyp[i_hyp]]), error_m=float(dist[i_gt, i_hyp]))
    return pd.DataFrame(rows)


def reported_on_robot(paths: list[RobotPath], tracks: pd.DataFrame, radius_m: float = 1.0, step_s: float = 0.25,
                      max_gap_s: float = 1.0, slots: int = 6) -> tuple[int, int, int]:
    """The other side of "tracked": how many of the positions the run reports are on a real robot, at the grid
    times where every hand-tracked robot has a known position. A robot without a ground-truth file excuses one
    unmatched report. Returns (on a robot, reported, slot-times)."""
    run = RunRobots(tracks)
    on = reported = times = 0
    for frame in sorted({p.frames[i] for p in paths for i in p.samples(step_s)}):
        truth = np.array([p.at(frame, max_gap_s) for p in paths])
        if not run.covers(frame) or not np.isfinite(truth).all():
            continue
        xy = run.at(frame)[0]
        xy = xy[np.isfinite(xy[:, 0])]
        dist = np.linalg.norm(truth[:, None] - xy[None], axis=2)
        a, b = linear_sum_assignment(np.where(dist <= radius_m, dist, 1e6))
        hit = int((dist[a, b] <= radius_m).sum())
        on += hit + min(slots - len(paths), len(xy) - hit)
        reported += len(xy)
        times += 1
    return on, reported, times * slots


def summarise(samples: pd.DataFrame) -> dict:
    """Shares of robot time (tracked = right + wrong + unnamed) and position error of tracked samples.
    `tracked` is the mean over robots; the other shares are pooled over samples."""
    s = samples[samples["processed"]]
    if not len(s):
        return {"samples": 0}
    keys = [k for k in ("match", "team") if k in s]
    m = s[s["matched"]]
    return {"samples": int(len(s)),
            "tracked": float(s.groupby(keys)["matched"].mean().mean()),
            "right": float((s["matched"] & (s["shown"] == s["team"])).mean()),
            "wrong": float((s["matched"] & (s["shown"] >= 0) & (s["shown"] != s["team"])).mean()),
            "unnamed": float((s["matched"] & (s["shown"] < 0)).mean()),
            "median_m": float(m["error_m"].median()) if len(m) else None,
            "p90_m": float(m["error_m"].quantile(0.9)) if len(m) else None}


def report(samples: pd.DataFrame) -> dict:
    """The summary for visible samples (the headline), all placed samples, and the visible ones the
    annotator placed on the main camera view."""
    visible = samples[samples["state"] == "visible"]
    return {"visible": summarise(visible), "all_placed": summarise(samples),
            "visible_main_view": summarise(visible[visible["view"] == "main"]),
            "unprocessed_samples": int((~samples["processed"]).sum())}
