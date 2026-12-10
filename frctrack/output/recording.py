"""Match recordings: one JSON file per run that the visualizer (`frctrack serve` / `frctrack viewer`)
plays without any per-match build step.

Format "frctrack-recording", version 1 (all times in match seconds: auto is [0, auto_s], teleop is
[auto_s, auto_s + teleop_s]; positions in centimetres, field coordinates of the season):

    match   {key, year, event, teams: {red: [...], blue: [...]}, final: {red|blue: {total, auto, teleop,
             fouls, rp}} | null}
    field   {season, length, width}                  metres
    clock   {auto_s, teleop_s}
    hz, n   sample rate and number of samples (sample i is at i / hz)
    robots  [{slot, alliance, x: [cm], y: [cm], state: "0112..", teams: [[i, "254"], ...]}]
            state per sample: 0 not seen yet, 1 detected, 2 not detected (interpolated, or held < 2 s),
            3 not detected for > 2 s, shown at its last detection; `teams` lists label
            changes (sample index, team number or "?")
    score   {t: [s], red: [...], blue: [...]} | null  live score read from the broadcast overlay
    scoring [{t, alliance, points, teams}]            score increases credited to robots in the scoring zone
    events  [{t0, t1, kind, a, b, x, y}]               opposite-alliance contacts ("contact"/"close")
    roles   [{team, t0, t1, role}]
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FORMAT, VERSION = "frctrack-recording", 1


def final_scores(match: dict | None) -> dict | None:
    al = (match or {}).get("alliances") or {}
    if not al:
        return None
    sb = (match or {}).get("score_breakdown") or {}
    out = {}
    for a in ("red", "blue"):
        b = sb.get(a) or {}
        first = lambda *ks: next((b[k] for k in ks if k in b), None)  # noqa: E731  (keys differ by season)
        out[a] = {"total": al[a].get("score"), "auto": first("totalAutoPoints", "autoPoints"),
                  "teleop": first("totalTeleopPoints", "teleopPoints"), "fouls": b.get("foulPoints"), "rp": b.get("rp")}
    return out


def build(tracks: pd.DataFrame, meta: dict, length: float, width: float, hz: float = 10.0,
          match: dict | None = None, scores: pd.DataFrame | None = None, interactions: pd.DataFrame | None = None,
          roles: pd.DataFrame | None = None, scoring: pd.DataFrame | None = None) -> dict:
    key = meta["match_key"]
    t_end = float(np.nanmax(tracks["match_time_s"]))
    t = np.arange(0.0, t_end + 1e-9, 1.0 / hz)
    frames = np.sort(tracks["frame"].unique())
    ft = tracks.drop_duplicates("frame").set_index("frame")["match_time_s"].reindex(frames).to_numpy(float)
    pick = frames[np.clip(np.searchsorted(ft, t), 0, len(frames) - 1)]
    by = tracks.set_index(["frame", "track_id"])
    robots = []
    for k in sorted(tracks["track_id"].unique()):
        sub = by.xs(k, level="track_id").reindex(pick)
        xy = sub[["x_m", "y_m"]].to_numpy(float)
        seen = np.isfinite(xy).all(axis=1)
        state = np.where(seen, np.where(sub["is_coasting"].fillna(True).to_numpy(bool), 2, 1), 0)
        if "pos_source" in sub:                       # held at the last detection for > 2 s: state 3
            held = (sub["pos_source"].fillna(0).to_numpy(int) == 2) & seen
            run = np.zeros(len(held))
            for i in range(1, len(held)):
                run[i] = run[i - 1] + 1 if held[i] else 0
            state[held & (run > 2 * hz)] = 3
        state[~seen & np.logical_or.accumulate(seen)] = 3     # no position any more: lost, shown where last seen
        if seen.any():                      # hold the last known position; before the first, the first one
            idx = np.where(seen, np.arange(len(t)), -1)
            idx = np.maximum.accumulate(idx)
            idx[idx < 0] = int(np.argmax(seen))
            xy = xy[idx]
        else:
            xy = np.zeros_like(xy)
        labels, cur = [], None
        for i, (st, tm) in enumerate(zip(state, sub["team"])):
            lab = "" if st == 0 else (str(int(tm)) if pd.notna(tm) else "?")
            if lab != cur:
                labels.append([i, lab])
                cur = lab
        alliance = sub["alliance"].dropna()
        robots.append({"slot": int(k), "alliance": str(alliance.iloc[0]) if len(alliance) else ("red" if k < 3 else "blue"),
                       "x": np.round(xy[:, 0] * 100).astype(int).tolist(), "y": np.round(xy[:, 1] * 100).astype(int).tolist(),
                       "state": "".join(map(str, state.tolist())), "teams": labels})
    clk = meta.get("clock") or {}
    rec = {
        "format": FORMAT, "version": VERSION,
        "match": {"key": key, "year": int(key[:4]), "event": key.split("_")[0],
                  "teams": meta["schedule"], "final": final_scores(match)},
        "field": {"season": int(key[:4]), "length": length, "width": width},
        "clock": {"auto_s": float(clk.get("auto_s", 15.0)), "teleop_s": float(clk.get("teleop_s", 135.0))},
        "hz": hz, "n": len(t), "robots": robots, "score": None, "scoring": [], "events": [], "roles": [],
    }
    if scores is not None and len(scores):
        rec["score"] = {"t": scores["match_time_s"].round(2).tolist(), "red": scores["red"].astype(int).tolist(),
                        "blue": scores["blue"].astype(int).tolist()}
    if scoring is not None and len(scoring):
        rec["scoring"] = [{"t": float(r.t), "alliance": r.alliance, "points": int(r.points),
                           "teams": [int(x) for x in r.teams]} for r in scoring.itertuples()]
    if interactions is not None and len(interactions):
        rec["events"] = [{"t0": round(float(r.start_s), 2), "t1": round(float(r.end_s), 2),
                          "kind": "contact" if bool(r.likely_contact) else "close", "a": int(r.team_a), "b": int(r.team_b),
                          "x": round(float(r.mid_x), 2), "y": round(float(r.mid_y), 2)} for r in interactions.itertuples()]
    if roles is not None and len(roles):
        rec["roles"] = [{"team": int(r.team), "t0": float(r.t0), "t1": float(r.t1), "role": str(r.role)}
                        for r in roles.itertuples()]
    return rec


def write(rec: dict, path: Path) -> Path:
    path.write_text(json.dumps(rec, separators=(",", ":")))
    return path


def load(path: Path) -> dict:
    rec = json.loads(Path(path).read_text())
    if rec.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} file")
    return rec
