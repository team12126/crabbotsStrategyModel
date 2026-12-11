"""Scouting from tracked matches: scoring attribution and per-team profiles.

Attribution: every increase of an alliance's live score (scores.csv) is credited to that alliance's robots
that were inside its scoring zone during the `lead_s` before the increase (equal split); increases with no
robot there stay unattributed (also fouls by the opponent, which add to this score). An estimate: the
overlay score is per alliance, robots are not observed scoring.

Profiles (all runs): per team, matches, field occupancy (0.5 m cells, mirrored so the team's own alliance
wall is at x = 0), autonomous paths (mirrored) and routines (similar paths grouped), role shares, contacts, estimated points, and teleop scoring
cycles (scoring zone -> source zone -> scoring zone): count, median duration, and median duration with and
without an opponent close by (defense effect).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from frctrack.analytics.interactions import Timeline, resample
from frctrack.calibration.field import Field

CELL_M = 0.5


def mirror(xy: np.ndarray, alliance: str, field: Field, own_left: str = "blue") -> np.ndarray:
    """Point reflection (field rotated 180°) for the alliance whose wall is not at x = 0."""
    if alliance == own_left:
        return xy
    return np.stack([field.length - xy[..., 0], field.width - xy[..., 1]], axis=-1)


def own_left_alliance(field: Field) -> str:
    """The alliance whose scoring zone lies at small x (blue in 2025/2026)."""
    c = {a: np.mean([np.asarray(p).mean(axis=0)[0] for p in kinds.get("scoring", [])] or [field.length / 2])
         for a, kinds in field.zones.items()}
    return min(c, key=c.get) if c else "blue"


def attribute_scoring(tl: Timeline, scores: pd.DataFrame, field: Field, lead_s: float = 2.0) -> pd.DataFrame:
    """One row per score increase: t, alliance, points, credited teams (list)."""
    rows = []
    if scores is None or not len(scores):
        return pd.DataFrame(columns=["t", "alliance", "points", "teams"])
    in_zone = {k: np.array([np.isfinite(p).all() and field.in_zone(p, tl.alliances[k], "scoring") for p in tl.pos[:, k]])
               for k in range(len(tl.teams))}
    for a in ("red", "blue"):
        s = scores[["match_time_s", a]].to_numpy(float)
        for (t0, v0), (t1, v1) in zip(s[:-1], s[1:]):
            if v1 <= v0:
                continue
            win = (tl.t >= t1 - lead_s) & (tl.t <= t1)
            credited = [tl.teams[k] for k in range(len(tl.teams)) if tl.alliances[k] == a and in_zone[k][win].any()]
            rows.append({"t": round(float(t1), 2), "alliance": a, "points": int(v1 - v0), "teams": credited})
    return pd.DataFrame(rows, columns=["t", "alliance", "points", "teams"])


def points_per_team(attr: pd.DataFrame) -> dict[int, float]:
    out: dict[int, float] = {}
    for r in attr.itertuples():
        for tm in r.teams:
            out[int(tm)] = out.get(int(tm), 0.0) + r.points / len(r.teams)
    return out


def cycles(tl: Timeline, k: int, field: Field, min_s: float = 1.0, defend_m: float = 1.5,
           defend_s: float = 1.0) -> list[dict]:
    """Scoring cycles of robot k: from leaving its scoring zone, through its source zone, back into the
    scoring zone. Each: start, end, duration, defended (an opponent within `defend_m` for >= `defend_s`)."""
    a = tl.alliances[k]
    p = tl.pos[:, k]
    ok = np.isfinite(p).all(axis=1)
    lab = np.full(len(p), "", object)
    for i in np.where(ok)[0]:
        lab[i] = "S" if field.in_zone(p[i], a, "scoring") else "N" if field.in_zone(p[i], a, "source") else "-"
    opp = [j for j in range(len(tl.teams)) if tl.alliances[j] != a]
    near = np.zeros(len(p), bool)
    for j in opp:
        d = np.linalg.norm(tl.pos[:, j] - p, axis=1)
        near |= np.nan_to_num(d, nan=99.0) < defend_m
    out, left_s, seen_n = [], None, False
    for i in range(1, len(p)):
        if lab[i - 1] == "S" and lab[i] not in ("S", ""):
            left_s, seen_n = i, False
        elif lab[i] == "N" and left_s is not None:
            seen_n = True
        elif lab[i] == "S" and lab[i - 1] != "S" and left_s is not None and seen_n:
            dur = float(tl.t[i] - tl.t[left_s])
            if dur >= min_s:
                out.append({"t0": float(tl.t[left_s]), "t1": float(tl.t[i]), "duration": dur,
                            "defended": bool(near[left_s:i].sum() * (tl.t[1] - tl.t[0]) >= defend_s)})
            left_s, seen_n = None, False
    return out


def auto_routines(paths: list[list[list[float]]], radius_m: float = 1.0, n: int = 12) -> list[dict]:
    """Group autonomous paths into routines: paths resampled to `n` points along their length; a path joins
    the first routine whose representative is within `radius_m` (mean point distance). Largest first.
    `members` are the indices of the paths in each routine."""
    def resample(xy):
        xy = np.asarray(xy, float)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if d[-1] < 1e-6:
            return np.repeat(xy[:1], n, axis=0)
        s = np.linspace(0, d[-1], n)
        return np.stack([np.interp(s, d, xy[:, 0]), np.interp(s, d, xy[:, 1])], axis=1)
    groups: list[list[np.ndarray]] = []
    members: list[list[int]] = []
    for i, xy in enumerate(map(resample, paths)):
        for g, who in zip(groups, members):
            if np.linalg.norm(g[0] - xy, axis=1).mean() <= radius_m:
                g.append(xy)
                who.append(i)
                break
        else:
            groups.append([xy])
            members.append([i])
    order = sorted(range(len(groups)), key=lambda k: -len(groups[k]))
    return [{"count": len(groups[k]), "share": round(len(groups[k]) / len(paths), 2),
             "path": np.round(np.mean(groups[k], axis=0), 2).tolist(), "members": members[k]} for k in order]


def build_profiles(runs: list[Path], fields: dict[int, Field], hz: float = 10.0) -> dict:
    teams: dict[int, dict] = {}
    for run in runs:
        meta = json.loads((run / "run_meta.json").read_text())
        year = int(run.name[:4])
        if meta.get("space") != "field" or year not in fields:
            continue
        field = fields[year]
        tracks = pd.read_parquet(run / "tracks.parquet")
        if tracks.dropna(subset=["team", "x_m"]).empty:
            continue
        tl = resample(tracks, hz)
        left = own_left_alliance(field)
        scores = pd.read_csv(run / "scores.csv") if (run / "scores.csv").exists() else None
        pts = points_per_team(attribute_scoring(tl, scores, field)) if scores is not None else {}
        roles_f = run / "analytics" / "roles.csv"
        roles = pd.read_csv(roles_f) if roles_f.exists() else pd.DataFrame(columns=["team", "role"])
        inter_f = run / "analytics" / "interactions.csv"
        inter = pd.read_csv(inter_f) if inter_f.exists() else pd.DataFrame(columns=["team_a", "team_b", "likely_contact"])
        auto_s = float((meta.get("clock") or {}).get("auto_s", 15.0))
        nx, ny = int(np.ceil(field.length / CELL_M)), int(np.ceil(field.width / CELL_M))
        for k, (team, alliance) in enumerate(zip(tl.teams, tl.alliances)):
            p = tl.pos[:, k]
            ok = np.isfinite(p).all(axis=1)
            if ok.sum() < hz * 10:                       # fewer than 10 s identified: skip
                continue
            q = mirror(p[ok], alliance, field, left)
            pr = teams.setdefault(int(team), {"team": int(team), "season": year, "matches": [], "seconds": 0.0,
                                              "grid": np.zeros((nx, ny)), "auto_paths": [], "roles": {}, "contacts": 0,
                                              "points_est": 0.0, "points_matches": 0, "cycles": []})
            pr["matches"].append(run.name)
            pr["seconds"] += ok.sum() / hz
            ix = np.clip((q[:, 0] / CELL_M).astype(int), 0, nx - 1)
            iy = np.clip((q[:, 1] / CELL_M).astype(int), 0, ny - 1)
            np.add.at(pr["grid"], (ix, iy), 1.0 / hz)
            auto = (tl.t <= auto_s) & ok
            if auto.sum() >= hz * 3:
                a = mirror(p[auto], alliance, field, left)[:: int(hz // 2) or 1]
                pr["auto_paths"].append({"match": run.name, "xy": np.round(a, 2).tolist()})
            for role, n in roles[roles["team"] == team]["role"].value_counts().items():
                pr["roles"][role] = pr["roles"].get(role, 0) + int(n)
            pr["contacts"] += int(((inter["team_a"] == team) | (inter["team_b"] == team)).sum())
            pr["cycles"] += [(c["duration"], c["defended"]) for c in cycles(tl, k, field) if c["t0"] > auto_s]
            if scores is not None:
                pr["points_est"] += pts.get(int(team), 0.0)
                pr["points_matches"] += 1
    out = []
    for pr in teams.values():
        g = pr.pop("grid")
        tot = sum(pr["roles"].values())
        pr["roles"] = {k: round(v / tot, 3) for k, v in pr["roles"].items()} if tot else {}
        pr["occupancy"] = {"cell_m": CELL_M, "grid": np.round(g / max(1e-9, g.sum()), 4).tolist()}
        pr["points_est_per_match"] = round(pr["points_est"] / pr["points_matches"], 1) if pr["points_matches"] else None
        pr["contacts_per_match"] = round(pr["contacts"] / len(pr["matches"]), 2)
        cyc = pr.pop("cycles")
        free = [d for d, dfd in cyc if not dfd]
        held = [d for d, dfd in cyc if dfd]
        pr["auto_routines"] = auto_routines([a["xy"] for a in pr["auto_paths"]]) if pr["auto_paths"] else []
        pr["cycles_per_match"] = round(len(cyc) / len(pr["matches"]), 1)
        pr["cycle_s"] = round(float(np.median([d for d, _ in cyc])), 1) if cyc else None
        pr["cycle_s_free"] = round(float(np.median(free)), 1) if free else None
        pr["cycle_s_defended"] = round(float(np.median(held)), 1) if held else None
        pr["seconds"] = round(pr["seconds"], 1)
        pr["points_est"] = round(pr["points_est"], 1)
        out.append(pr)
    return {"format": "frctrack-profiles", "version": 1, "teams": sorted(out, key=lambda r: r["team"])}


def trajectories(runs: list[Path], fields: dict[int, Field], hz: float = 10.0) -> pd.DataFrame:
    """Every identified robot of every field-space run at `hz`: match_key, season, team, alliance, t (match s),
    x, y, vx, vy (m, m/s; WPILib field coordinates, blue alliance wall at x = 0), seen (detected, not
    predicted), role (the role window containing t) - e.g. demonstrations for a learned driver."""
    parts = []
    for run in runs:
        meta = json.loads((run / "run_meta.json").read_text())
        year = int(run.name[:4])
        if meta.get("space") != "field" or year not in fields:
            continue
        tracks = pd.read_parquet(run / "tracks.parquet")
        if tracks.dropna(subset=["team", "x_m"]).empty:
            continue
        tl = resample(tracks, hz)
        roles_f = run / "analytics" / "roles.csv"
        roles = pd.read_csv(roles_f) if roles_f.exists() else None
        for k, (team, alliance) in enumerate(zip(tl.teams, tl.alliances)):
            p = tl.pos[:, k]
            ok = np.isfinite(p).all(axis=1)
            if not ok.any():
                continue
            v = np.gradient(p, tl.t, axis=0)
            df = pd.DataFrame({"match_key": run.name, "season": year, "team": int(team), "alliance": alliance,
                               "t": tl.t, "x": p[:, 0], "y": p[:, 1], "vx": v[:, 0], "vy": v[:, 1],
                               "seen": ~tl.coasting[:, k] if tl.coasting is not None else True})[ok]
            if roles is not None:
                r = roles[roles["team"] == team].sort_values("t0")
                idx = np.searchsorted(r["t0"].to_numpy(), df["t"].to_numpy(), side="right") - 1
                df["role"] = np.where(idx >= 0, r["role"].to_numpy()[np.clip(idx, 0, None)] if len(r) else None, None)
            parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
