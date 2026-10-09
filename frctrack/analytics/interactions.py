"""Interaction hotspots: opposite-alliance robots in close proximity (and same-alliance traffic)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from frctrack.config import AnalyticsConfig

EVENT_COLUMNS = ["start_frame", "end_frame", "start_s", "end_s", "team_a", "team_b", "alliance_a", "alliance_b",
                 "mid_x", "mid_y", "duration_s", "min_distance_m", "likely_contact"]


@dataclass
class Timeline:
    """Tracks resampled on a uniform clock: t (T,), pos (T, N, 2), speed (T, N); NaN where unknown.
    coasting (T, N): the position is a prediction (robot not detected); None when not recorded."""
    t: np.ndarray
    frames: np.ndarray
    teams: list[int]
    alliances: list[str]
    pos: np.ndarray
    speed: np.ndarray
    coasting: np.ndarray | None = None


def resample(tracks: pd.DataFrame, hz: float) -> Timeline:
    """One series per identified team, sampled at `hz` on match time (nearest processed frame). The grid
    starts at match time 0 so that windows line up across runs of the same match."""
    df = tracks.dropna(subset=["team", "x_m"]).sort_values("match_time_s")
    t = np.round(np.arange(0.0, df["match_time_s"].max() + 1e-9, 1.0 / hz), 6)
    all_t = np.sort(tracks["match_time_s"].unique())
    frame_of = tracks.drop_duplicates("match_time_s").set_index("match_time_s")["frame"]
    idx = np.clip(np.searchsorted(all_t, t), 0, len(all_t) - 1)
    frames = frame_of.loc[all_t[idx]].to_numpy()
    teams = sorted(int(x) for x in df["team"].unique())
    alliances = [df.loc[df["team"] == tm, "alliance"].mode().iloc[0] for tm in teams]
    pos = np.full((len(t), len(teams), 2), np.nan)
    speed = np.full((len(t), len(teams)), np.nan)
    coasting = np.zeros((len(t), len(teams)), bool)
    for k, tm in enumerate(teams):
        g = df[df["team"] == tm].drop_duplicates("match_time_s")
        mt = g["match_time_s"].to_numpy()
        j = np.clip(np.searchsorted(mt, t), 0, len(mt) - 1)
        near = np.abs(mt[j] - t) <= 1.5 / hz
        pos[near, k] = g[["x_m", "y_m"]].to_numpy()[j[near]]
        speed[near, k] = np.hypot(g["vx"].to_numpy(), g["vy"].to_numpy())[j[near]]
        if "is_coasting" in g:
            coasting[near, k] = g["is_coasting"].to_numpy(bool)[j[near]]
    return Timeline(t, frames, teams, alliances, pos, speed, coasting)


def _runs(mask: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """[start, end] index runs of True, bridging gaps of up to `gap` samples."""
    runs, start, last = [], None, None
    for i, m in enumerate(mask):
        if m:
            if start is None:
                start = i
            elif i - last - 1 > gap:
                runs.append((start, last))
                start = i
            last = i
    if start is not None:
        runs.append((start, last))
    return runs


def proximity_events(tl: Timeline, cfg: AnalyticsConfig, same_alliance: bool) -> pd.DataFrame:
    hz = 1.0 / (tl.t[1] - tl.t[0]) if len(tl.t) > 1 else cfg.hz
    gap = int(round(cfg.interaction_gap_s * hz))
    min_len = cfg.interaction_min_s * hz
    dist_thr = cfg.traffic_distance_m if same_alliance else cfg.interaction_distance_m
    pre = int(round(hz))
    rows = []
    n = len(tl.teams)
    for a in range(n):
        for b in range(a + 1, n):
            if (tl.alliances[a] == tl.alliances[b]) != same_alliance:
                continue
            d = np.linalg.norm(tl.pos[:, a] - tl.pos[:, b], axis=1)
            for s, e in _runs(np.nan_to_num(d, nan=np.inf) <= dist_thr, gap):
                if e - s + 1 < min_len:
                    continue
                mid = np.nanmean((tl.pos[s:e + 1, a] + tl.pos[s:e + 1, b]) / 2, axis=0)
                contact = False
                for k in (a, b):
                    before = tl.speed[max(0, s - pre):s, k]
                    during = tl.speed[s:e + 1, k]
                    if np.isfinite(before).any() and np.isfinite(during).any():
                        ref = np.nanmean(before)
                        contact |= bool(ref > 0.3 and np.nanmin(during) < (1 - cfg.contact_speed_drop) * ref)
                rows.append({"start_frame": int(tl.frames[s]), "end_frame": int(tl.frames[e]),
                             "start_s": round(float(tl.t[s]), 2), "end_s": round(float(tl.t[e]), 2),
                             "team_a": tl.teams[a], "team_b": tl.teams[b],
                             "alliance_a": tl.alliances[a], "alliance_b": tl.alliances[b],
                             "mid_x": round(float(mid[0]), 3), "mid_y": round(float(mid[1]), 3),
                             "duration_s": round(float((e - s + 1) / hz), 2),
                             "min_distance_m": round(float(np.nanmin(d[s:e + 1])), 3), "likely_contact": contact})
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def pair_matrix(events: pd.DataFrame, teams_red: list[int], teams_blue: list[int]) -> pd.DataFrame:
    m = pd.DataFrame(0, index=teams_red, columns=teams_blue, dtype=int)
    for e in events.itertuples():
        r, b = (e.team_a, e.team_b) if e.alliance_a == "red" else (e.team_b, e.team_a)
        if r in m.index and b in m.columns:
            m.loc[r, b] += 1
    m.index.name = "red \\ blue"
    return m


def heatmap(events: pd.DataFrame, field, out: Path, bandwidth: float, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from frctrack.analytics.field_map import draw_field

    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=130)
    draw_field(ax, field)
    if len(events) >= 2:
        from scipy.stats import gaussian_kde

        xy = events[["mid_x", "mid_y"]].to_numpy().T
        w = events["duration_s"].to_numpy()
        try:
            kde = gaussian_kde(xy, weights=w, bw_method=bandwidth / max(1e-6, float(np.std(xy, axis=1).mean())))
            gx, gy = np.meshgrid(np.linspace(0, field.length, 220), np.linspace(0, field.width, 110))
            z = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
            ax.imshow(z, extent=(0, field.length, 0, field.width), origin="lower", cmap="inferno", alpha=0.65,
                      aspect="equal")
        except np.linalg.LinAlgError:
            pass
    if len(events):
        c = ["#ffd400" if lc else "#ffffff" for lc in events["likely_contact"]]
        ax.scatter(events["mid_x"], events["mid_y"], s=12 + 18 * events["duration_s"], c=c, edgecolors="black",
                   linewidths=0.6, zorder=5)
    ax.set_title(title or "Interaction hotspots (yellow = likely contact)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
