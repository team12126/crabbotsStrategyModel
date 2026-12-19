"""What the app shows: events and matches from the manifest, finished runs, and how each team moves."""
from __future__ import annotations

import contextlib
import json
import math
import re
import secrets
import shutil
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from frctrack.analytics.scouting import auto_routines, mirror, own_left_alliance
from frctrack.calibration.field import load_field
from frctrack.config import load_config, load_seasons
from frctrack.harvest.download import kept_video
from frctrack.identity.schedule import own_record
from frctrack.output import corrections

MATCH_KEY = re.compile(r"\d{4}[a-z0-9]+_(qm|ef|qf|sf|f)\d+(m\d+)?")
EVENT_KEY = re.compile(r"\d{4}[a-z0-9]+")
LEVELS = {"qm": 0, "ef": 1, "qf": 2, "sf": 3, "f": 4}
HZ = 5.0                      # positions are looked at this often
HEAT_CELL_M = 0.25
MOVING_MPS = 0.5              # slower than this (over a second) a robot counts as staying put
DATA_README = """Crabbots Scout: the data of {matches} match(es), as plain files for your own charts and scripts.

positions.csv   Where each robot was, 10 times a second, while it was seen (or between two sightings).
                match, time_s (seconds from the start of autonomous), team, alliance, x_m, y_m
teams.csv       One row per robot: share_of_match_followed (0 to 1), driven_while_followed_m, fast_driving_mps.
autonomous.csv  One row per robot: where its autonomous started (empty when it was first seen after 3 s) and ended,
                how far it drove (driven_m) and for how many seconds it was seen (seen_s).
score.csv       The score as the stream's counter showed it: match, time_s, red, blue (empty when it could not be read).

Positions are in metres in the field's own frame as the app draws it: the origin is the corner of the blue alliance
wall at the bottom of the maps, x runs toward the red wall and y across the field, so the blue wall is at x = 0
and the red wall at x = length. Field sizes:
{sizes}
Every file starts with a "match" column, so files of different matches can be put one under the other.
"""

START_BY_S = 3.0              # an autonomous first seen later than this has no known starting spot
MARK_EVERY_S = 5              # time marks along an autonomous path
STAYED_M = 1.0                # driving less than this in autonomous counts as staying put
COMPLETE = 0.8                # share of autonomous a path must cover to be compared with others


def label_of(match_key: str) -> str:
    """'2026cur_qm8' -> 'Qual 8', '2026arc_f1m2' -> 'Final 1-2'."""
    m = re.match(r".*_(qm|ef|qf|sf|f)(\d+)(?:m(\d+))?$", match_key)
    if not m:
        return match_key
    name = {"qm": "Qual", "ef": "Eighth", "qf": "Quarter", "sf": "Semi", "f": "Final"}[m[1]]
    return f"{name} {m[2]}" + (f"-{m[3]}" if m[3] else "")


def segments(t: np.ndarray, xy: np.ndarray, max_gap_s: float = 1.0, max_mps: float = 7.0) -> list[slice]:
    """Stretches of one robot's samples with no hole in time and no impossible jump."""
    if not len(t):
        return []
    dt = np.diff(t)
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cuts = np.flatnonzero((dt > max_gap_s) | (step > max_mps * np.maximum(dt, 1.0 / HZ))) + 1
    edges = [0, *cuts.tolist(), len(t)]
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1]


def moving(t: np.ndarray, xy: np.ndarray, window_s: float = 1.0) -> np.ndarray:
    """Per sample: has the robot covered ground over the second around it? (Single-sample jitter does not.)"""
    half = max(1, int(round(window_s * HZ / 2)))
    n = len(t)
    a = np.clip(np.arange(n) - half, 0, n - 1)
    b = np.clip(np.arange(n) + half, 0, n - 1)
    span = np.maximum(t[b] - t[a], 1.0 / HZ)
    return np.linalg.norm(xy[b] - xy[a], axis=1) / span > MOVING_MPS


def trips(xy: np.ndarray, is_moving: np.ndarray, min_m: float = 2.5) -> list[np.ndarray]:
    """The drives between two stops: each unbroken moving stretch that gets somewhere."""
    out, start = [], None
    for i, go in enumerate([*is_moving.tolist(), False]):
        if go and start is None:
            start = i
        elif not go and start is not None:
            part = xy[start:i]
            if len(part) > 2 and np.linalg.norm(np.diff(part, axis=0), axis=1).sum() >= min_m:
                out.append(part)
            start = None
    return out


def hotspots(points: np.ndarray, length: float, width: float, n: int = 5, radius_m: float = 1.0) -> list[dict]:
    """The places a robot stays at the most: peaks of time spent standing, each with the time within `radius_m`."""
    if not len(points):
        return []
    nx, ny = int(math.ceil(length / HEAT_CELL_M)), int(math.ceil(width / HEAT_CELL_M))
    grid = np.histogram2d(points[:, 0], points[:, 1], bins=(nx, ny), range=((0, nx * HEAT_CELL_M), (0, ny * HEAT_CELL_M)))[0]
    r = int(radius_m / HEAT_CELL_M)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx * xx + yy * yy <= r * r).astype(float)
    total = grid.sum() / HZ
    gx, gy = np.mgrid[0:nx, 0:ny]
    out = []
    for _ in range(n):
        near = ndimage.convolve(grid, disk, mode="constant")
        i, j = np.unravel_index(int(near.argmax()), near.shape)
        seconds = near[i, j] / HZ
        if seconds < max(2.0, 0.05 * total):
            break
        inside = (gx - i) ** 2 + (gy - j) ** 2 <= r * r
        w = grid * inside
        out.append({"x": float((w * (gx + 0.5)).sum() / w.sum() * HEAT_CELL_M),
                    "y": float((w * (gy + 0.5)).sum() / w.sum() * HEAT_CELL_M),
                    "seconds": round(float(seconds), 1), "share": round(float(seconds / total), 3)})
        grid[(gx - i) ** 2 + (gy - j) ** 2 <= (1.5 * r) ** 2] = 0.0
    return out


def auto_path(t: np.ndarray, xy: np.ndarray, auto_s: float) -> dict:
    """One robot's autonomous from its samples (match seconds, metres): the unbroken parts of its path, where it
    started, how far it drove and where it was every few seconds. Empty when it was hardly followed."""
    early = t <= auto_s
    t, xy = t[early], xy[early]
    if len(t) < 3 * HZ:
        return {"parts": [], "points": [], "start": None, "marks": [], "seen_s": 0.0, "distance_m": 0.0}
    parts = segments(t, xy)
    distance = 0.0
    for seg in parts:
        step = np.linalg.norm(np.diff(xy[seg], axis=0), axis=1)
        distance += float(step[moving(t[seg], xy[seg])[1:]].sum())
    marks = []
    for second in range(MARK_EVERY_S, int(auto_s) + 1, MARK_EVERY_S):
        i = int(np.abs(t - second).argmin())
        if abs(t[i] - second) <= 0.5:
            marks.append({"s": second, "x": round(float(xy[i, 0]), 2), "y": round(float(xy[i, 1]), 2)})
    return {"parts": [np.round(xy[seg], 2).tolist() for seg in parts], "points": np.round(xy, 2).tolist(),
            "start": np.round(xy[0], 2).tolist() if t[0] <= START_BY_S else None, "marks": marks,
            "seen_s": round(min(auto_s, len(t) / HZ), 1), "distance_m": round(distance, 1)}


def phases(season: int, auto_s: float) -> list[tuple[str, float, float]]:
    """The parts of a match a map can be limited to: (name, from, to) in match time, autonomous first."""
    if season == 2026:      # teleop is a 10 s transition, four 25 s hub shifts and 30 s of end game
        starts = [("Transition", 0), ("Shift 1", 10), ("Shift 2", 35), ("Shift 3", 60), ("Shift 4", 85), ("End game", 110)]
        ends = [at for _, at in starts[1:]] + [math.inf]
        return [("Auto", 0.0, auto_s)] + [(name, auto_s + at, auto_s + end) for (name, at), end in zip(starts, ends)]
    return [("Auto", 0.0, auto_s), ("Teleop", auto_s, math.inf)]


def match_order(key: str) -> tuple:
    """Sort key: event, then qualifications before playoffs, by number."""
    m = re.match(r"(.*)_(qm|ef|qf|sf|f)(\d+)(?:m(\d+))?$", key)
    return (m[1], LEVELS[m[2]], int(m[3]), int(m[4] or 0)) if m else (key, 9, 0, 0)


class Library:
    def __init__(self, config: Path):
        self.config = Path(config).resolve()
        self.root = self.config.parent
        self.cfg = load_config(self.config)
        self.data = Path(self.cfg.data)
        runs = Path(self.cfg.paths.runs)
        self.runs = runs if runs.is_absolute() else self.root / runs
        seasons = load_seasons(self.root / "config" / "seasons.yaml")
        self.fields = {y: load_field(self.root / "config", y, s.field) for y, s in seasons.items() if s.field}
        self.auto_s = {y: float(seasons[y].auto_s) for y in self.fields}
        self._cache: dict[str, tuple[float, pd.DataFrame, float]] = {}

    # ---- videos the user uploaded: a name they gave and, if they knew them, the six teams -----------------------------
    def own(self, key: str) -> dict | None:
        data = getattr(self, "data", None)
        return own_record(data, key) if data is not None else None

    def label(self, key: str) -> str:
        """The name the user gave an uploaded video, else 'Qual 8' and so on."""
        rec = self.own(key)
        return str(rec["name"]) if rec and rec.get("name") else label_of(key)

    def new_upload(self, year: int, name: str, red: list[int], blue: list[int]) -> str:
        """Make room for an uploaded video: its own made-up event (so its camera is its own) and a record of what the
        user said about it. Returns the match key the pipeline uses for it."""
        if year not in self.fields:
            raise ValueError(f"No such game: {year}.")
        name = " ".join((name or "").split())
        if not name:
            raise ValueError("Give the video a name.")
        if len(name) > 80:
            raise ValueError("That name is too long (80 letters at most).")
        if (red or blue) and not (len(red) == 3 and len(blue) == 3):
            raise ValueError("Give all six team numbers (three for red, three for blue), or none of them.")
        if len({*red, *blue}) != len(red) + len(blue) or any(not 1 <= t <= 99999 for t in (*red, *blue)):
            raise ValueError("The team numbers must be six different numbers.")
        folder = self.data / "app" / "own"
        folder.mkdir(parents=True, exist_ok=True)
        for _ in range(20):
            key = f"{year}u{secrets.token_hex(3)}_qm1"
            if not (folder / f"{key}.json").exists() and not self.run_dir(key).exists():
                break
        else:
            raise RuntimeError("could not find a free name for the video")
        (folder / f"{key}.json").write_text(json.dumps({"name": name, "year": year, "red": red, "blue": blue,
                                                       "created": time.time()}), encoding="utf-8")
        return key

    # ---- the manifest ------------------------------------------------------------------------------------------
    def _db(self, sql: str, args=()) -> list[dict]:
        uri = f"file:{(self.data / 'manifest.db').as_posix()}?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=10)) as con:
            con.row_factory = sqlite3.Row
            return [dict(r) for r in con.execute(sql, args)]

    def seasons(self) -> list[int]:
        return sorted(self.fields, reverse=True)

    def calibrated(self, event: str) -> bool:
        return any((self.data / "calib" / event).glob("*.json"))

    def events(self, year: int, every: bool = False) -> list[dict]:
        """Events with a stream video; `every` = all events that have matches (the Upload page picks from these)."""
        rows = self._db("SELECT e.event_key AS key, e.name, e.start_date AS date, COUNT(m.video_id) AS videos "
                        "FROM events e JOIN matches m ON m.event_key = e.event_key WHERE e.year = ? "
                        f"GROUP BY e.event_key {'' if every else 'HAVING COUNT(m.video_id) > 0'} ORDER BY e.start_date, e.name", (year,))
        for r in rows:
            r["camera_ready"] = self.calibrated(r["key"])
        return rows

    def matches(self, event: str) -> list[dict]:
        rows = self._db("SELECT match_key, comp_level, set_number, match_number, red_teams, blue_teams, video_id "
                        "FROM matches WHERE event_key = ?", (event,))
        rows.sort(key=lambda r: (LEVELS.get(r["comp_level"], 9), r["set_number"] or 0, r["match_number"] or 0))
        out, online = [], self.online_keys()
        for r in rows:
            key = r["match_key"]
            on_disk = kept_video(self.data, key) is not None
            out.append({"key": key, "label": label_of(key), "red": json.loads(r["red_teams"] or "[]"),
                        "blue": json.loads(r["blue_teams"] or "[]"), "on_disk": on_disk,
                        "available": on_disk or bool(r["video_id"]), "done": self.has_run(key), "pulled": self.pulled(key),
                        "online": key in online and not self.has_run(key),         # someone shared it: downloadable
                        "own": (self.data / "app" / "own" / f"{key}.txt").exists()})
        return out

    # ---- finished runs -----------------------------------------------------------------------------------------
    def run_dir(self, key: str) -> Path:
        if not MATCH_KEY.fullmatch(key):
            raise ValueError(f"not a match key: {key!r}")
        return self.runs / key

    def has_run(self, key: str) -> bool:
        d = self.run_dir(key)
        return (d / "tracks.parquet").exists() and (d / "run_meta.json").exists()

    def pulled(self, key: str) -> bool:
        """True when this run was downloaded from the network (it has no video, no camera check)."""
        try:
            return self.has_run(key) and self.meta(key).get("source") == "network"
        except (OSError, ValueError):
            return False

    def online_keys(self) -> set[str]:
        """Matches other users have shared, as of the last sync (app/sync.py writes the list); empty when never synced."""
        try:
            return set(json.loads((self.data / "app" / "network_index.json").read_text(encoding="utf-8")))
        except (OSError, ValueError, AttributeError):
            return set()

    def meta(self, key: str) -> dict:
        return json.loads((self.run_dir(key) / "run_meta.json").read_text())

    def info(self, key: str) -> dict:
        d, meta = self.run_dir(key), self.meta(key)
        sched = meta.get("schedule") or {}
        return {"key": key, "label": self.label(key), "event": key.split("_")[0], "season": int(key[:4]),
                "own": self.own(key) is not None,
                "red": sched.get("red", []), "blue": sched.get("blue", []),
                "on_field": meta.get("space") == "field" and int(key[:4]) in self.fields,
                "placed": meta.get("calibrated_frac"),          # share of the video the camera could be placed in
                "pulled": meta.get("source") == "network", "camera": (d / "homography.json").exists(),
                "video": (d / "annotated.mp4").exists(), "replay": (d / "analytics" / "recording.json").exists(),
                "when": (d / "tracks.parquet").stat().st_mtime}

    def results(self) -> list[dict]:
        if not self.runs.exists():
            return []
        keys = [p.name for p in self.runs.iterdir() if MATCH_KEY.fullmatch(p.name) and self.has_run(p.name)]
        return sorted((self.info(k) for k in keys), key=lambda r: -r["when"])

    def samples(self, key: str) -> tuple[pd.DataFrame, float]:
        """(where each named robot was, HZ times a second: team, alliance, t, x, y; length of the match in s).
        Only positions the camera saw or that lie between two sightings."""
        f = self.run_dir(key) / "tracks.parquet"
        fixed = self.run_dir(key) / corrections.FILE
        stamp = (f.stat().st_mtime, fixed.stat().st_mtime_ns if fixed.exists() else 0)
        if key in self._cache and self._cache[key][0] == stamp:
            return self._cache[key][1], self._cache[key][2]
        df = corrections.apply(pd.read_parquet(f), corrections.load(self.run_dir(key)))
        t = df["match_time_s"].to_numpy(float)
        span = float(np.nanmax(t)) if len(df) and np.isfinite(t).any() else 0.0
        seen = df["pos_source"] < 2 if "pos_source" in df else ~df["is_coasting"].astype(bool)
        df = df[seen & df["team"].notna() & df["x_m"].notna() & (df["match_time_s"] >= 0)].copy()
        df["bucket"] = np.floor(df["match_time_s"].to_numpy(float) * HZ).astype(int)
        df = df.drop_duplicates(["team", "bucket"]).sort_values(["team", "match_time_s"])
        out = pd.DataFrame({"team": df["team"].astype(int).to_numpy(), "alliance": df["alliance"].to_numpy(),
                            "t": df["match_time_s"].to_numpy(float), "x": df["x_m"].to_numpy(float),
                            "y": df["y_m"].to_numpy(float)})
        self._cache[key] = (stamp, out, span)
        return out, span

    def score(self, key: str) -> dict | None:
        """The score as the counter in the broadcast picture showed it (scores.csv): the last values, the
        points in each part of the match and every change. None where the counter could not be read."""
        f = self.run_dir(key) / "scores.csv"
        s = pd.read_csv(f).sort_values("match_time_s") if f.exists() else None
        if s is None or s.empty:
            return None
        season = int(key[:4])
        auto_s = (self.meta(key).get("clock") or {}).get("auto_s") or self.auto_s[season]
        t = s["match_time_s"].to_numpy(float)
        sides = {a: s[a].to_numpy(int) for a in ("red", "blue")}

        def at(a: str, when: float) -> int:
            shown = sides[a][t <= when + 0.01]
            return int(shown[-1]) if len(shown) else 0

        parts = [{"name": name, **{a: at(a, stop) - (at(a, start) if start else 0) for a in sides}}
                 for name, start, stop in phases(season, auto_s)]
        return {**{a: int(v[-1]) for a, v in sides.items()}, "auto": {a: at(a, auto_s) for a in sides}, "parts": parts,
                "changes": {"t": np.round(t, 1).tolist(), **{a: v.tolist() for a, v in sides.items()}}}

    # ---- numbers put right by hand -----------------------------------------------------------------------------
    def fix(self, key: str, a: int, b: int, from_s: float | None, to_s: float | None) -> list[dict]:
        if not self.has_run(key):
            raise ValueError("That match has not been processed.")
        return corrections.add(self.run_dir(key), self.meta(key).get("schedule") or {}, a, b, from_s, to_s)

    def unfix(self, key: str, index: int) -> list[dict]:
        return corrections.remove(self.run_dir(key), index)

    def match_summary(self, key: str) -> dict:
        info = self.info(key)
        info["teams"] = []
        info["fixes"] = corrections.load(self.run_dir(key))
        info["score"] = self.score(key)
        if not info["on_field"]:
            return info
        s, span = self.samples(key)
        for alliance in ("red", "blue"):
            for team in info[alliance]:
                r = s[s["team"] == int(team)]
                t, xy = r["t"].to_numpy(), r[["x", "y"]].to_numpy()
                dist, speeds = 0.0, []
                for seg in segments(t, xy):
                    step = np.linalg.norm(np.diff(xy[seg], axis=0), axis=1)
                    go = moving(t[seg], xy[seg])[1:]
                    dist += float(step[go].sum())
                    speeds += (step / np.maximum(np.diff(t[seg]), 1.0 / HZ))[go].tolist()
                info["teams"].append({"team": int(team), "alliance": alliance,
                                      "followed": round(min(1.0, len(r) / HZ / span), 3) if span else 0.0,
                                      "distance_m": round(dist, 1),
                                      "speed_mps": round(float(np.percentile(speeds, 90)), 2) if speeds else None})
        return info

    # ---- teams side by side -------------------------------------------------------------------------------------
    def rankings(self, season: int, event: str | None = None) -> dict:
        """Each team's figures per match over the processed matches of a season, or of one event. Matches in which
        the team was never followed are counted but not averaged. The points are its whole alliance's, from the
        stream's score counter, over the matches where that could be read."""
        results = [r for r in self.results() if r["season"] == season and r["on_field"]]
        events: dict[str, int] = {}
        for r in results:
            events[r["event"]] = events.get(r["event"], 0) + 1
        per: dict[int, dict] = {}
        for r in results:
            if event and r["event"] != event:
                continue
            summary = self.match_summary(r["key"])
            score = summary["score"]
            for t in summary["teams"]:
                row = per.setdefault(t["team"], {k: [] for k in ("followed", "distance_m", "speed_mps", "points", "auto",
                                                                "against")} | {"matches": 0, "wins": 0, "losses": 0, "ties": 0})
                row["matches"] += 1
                if score:
                    mine, theirs = t["alliance"], "blue" if t["alliance"] == "red" else "red"
                    row["points"].append(score[mine])
                    row["auto"].append(score["auto"][mine])
                    row["against"].append(score[theirs])
                    row["wins" if score[mine] > score[theirs] else "losses" if score[mine] < score[theirs] else "ties"] += 1
                if not t["followed"]:
                    continue
                for k in ("followed", "distance_m", "speed_mps"):
                    if t[k] is not None:
                        row[k].append(t[k])
        mean = lambda v, d: round(float(np.mean(v)), d) if v else None  # noqa: E731
        teams = [{"team": team, "matches": row["matches"], "followed": mean(row["followed"], 3),
                  "distance_m": mean(row["distance_m"], 1), "speed_mps": mean(row["speed_mps"], 2),
                  "points": mean(row["points"], 1), "auto": mean(row["auto"], 1), "against": mean(row["against"], 1),
                  "wins": row["wins"], "losses": row["losses"], "ties": row["ties"], "counted": len(row["points"]),
                  "won": round((row["wins"] + 0.5 * row["ties"]) / len(row["points"]), 3) if row["points"] else None}
                 for team, row in per.items()]
        teams.sort(key=lambda t: (-(t["points"] if t["points"] is not None else -1), -(t["distance_m"] or 0), t["team"]))
        return {"season": season, "event": event, "events": [{"key": k, "matches": n} for k, n in sorted(events.items())],
                "teams": teams}

    def export_rankings(self, season: int, event: str | None = None) -> Path:
        """The ranking as a spreadsheet file in the data folder; returns where it was written."""
        out = self.data / "exports"
        out.mkdir(exist_ok=True)
        f = out / f"rankings_{event or season}.csv"
        pd.DataFrame(self.rankings(season, event)["teams"]).rename(columns={
            "followed": "share_of_match_followed", "distance_m": "driven_while_followed_m", "speed_mps": "fast_driving_mps",
            "points": "alliance_points_per_match", "auto": "alliance_points_in_auto",
            "against": "opponent_points_per_match", "counted": "matches_with_a_score", "won": "share_of_matches_won",
        }).to_csv(f, index=False)
        return f

    # ---- the data as plain files, for a team's own charts and scripts -------------------------------------------
    def data_tables(self, key: str) -> dict[str, pd.DataFrame]:
        """One match as four tables a spreadsheet or a script can read (what each column is: DATA_README)."""
        info = self.match_summary(key)
        if not info["on_field"]:
            raise ValueError("This match was not placed on the field, so there are no positions to save.")
        s, _ = self.samples(key)
        positions = pd.DataFrame({"match": key, "time_s": s["t"].round(2), "team": s["team"], "alliance": s["alliance"],
                                  "x_m": s["x"].round(3), "y_m": s["y"].round(3)}).sort_values(["time_s", "team"])
        teams = pd.DataFrame([{"match": key, "team": t["team"], "alliance": t["alliance"], "share_of_match_followed": t["followed"],
                               "driven_while_followed_m": t["distance_m"], "fast_driving_mps": t["speed_mps"]} for t in info["teams"]],
                             columns=["match", "team", "alliance", "share_of_match_followed", "driven_while_followed_m", "fast_driving_mps"])
        auto = []
        for r in self.match_autonomous(key)["robots"]:
            start, end = r["start"] or [None, None], r["parts"][-1][-1] if r["parts"] else [None, None]
            auto.append({"match": key, "team": r["team"], "alliance": r["alliance"], "start_x_m": start[0], "start_y_m": start[1],
                         "end_x_m": end[0], "end_y_m": end[1], "driven_m": r["distance_m"], "seen_s": r["seen_s"]})
        f = self.run_dir(key) / "scores.csv"
        score = (pd.read_csv(f).sort_values("match_time_s").rename(columns={"match_time_s": "time_s"}) if f.exists()
                 else pd.DataFrame(columns=["time_s", "red", "blue"]))
        score.insert(0, "match", key)
        return {"positions": positions, "teams": teams,
                "autonomous": pd.DataFrame(auto, columns=["match", "team", "alliance", "start_x_m", "start_y_m", "end_x_m", "end_y_m",
                                                          "driven_m", "seen_s"]),
                "score": score}

    def write_data(self, folder: Path, keys: list[str]) -> Path:
        """The tables of these matches as .csv files, one file per table, with a README, in `folder`."""
        tables = [self.data_tables(k) for k in keys]
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("positions", "teams", "autonomous", "score"):
            pd.concat([t[name] for t in tables]).to_csv(folder / f"{name}.csv", index=False)
        sizes = "\n".join(f"  {y}: {self.fields[y].length} m long (x) by {self.fields[y].width} m wide (y)"
                          for y in sorted({int(k[:4]) for k in keys}))
        (folder / "README.txt").write_text(DATA_README.format(sizes=sizes, matches=len(keys)), encoding="utf-8")
        return folder

    def export_match(self, key: str) -> Path:
        return self.write_data(self.data / "exports" / f"match_{key}", [key])

    def export_all(self) -> Path:
        keys = [r["key"] for r in sorted(self.results(), key=lambda r: match_order(r["key"])) if r["on_field"]]
        if not keys:
            raise ValueError("No processed match has been placed on the field yet.")
        return self.write_data(self.data / "exports" / "all_matches", keys)

    # ---- how a team moves --------------------------------------------------------------------------------------
    def geometry(self, season: int) -> dict:
        f = self.fields[season]
        return {"length": f.length, "width": f.width, "obstacles": [p.tolist() for p in f.obstacles.values()],
                "zones": {a: [p.tolist() for polys in kinds.values() for p in polys] for a, kinds in f.zones.items()}}

    def overview(self) -> dict:
        """The numbers on the home page."""
        results = self.results()
        calib = self.data / "calib"
        usage = shutil.disk_usage(self.data)
        return {"matches": len(results), "events": len({r["event"] for r in results}),
                "teams": len({int(t) for r in results for t in (*r["red"], *r["blue"])}),
                "cameras": sum(self.calibrated(p.name) for p in calib.iterdir() if p.is_dir()) if calib.exists() else 0,
                "disk_free_gb": round(usage.free / 1e9), "data": str(self.data), "recent": results[:8],
                "event_list": self.event_summaries(results), "seasons": sorted({r["season"] for r in results}, reverse=True)}

    def event_summaries(self, results: list[dict]) -> list[dict]:
        """One line per event with results: how many of its matches are done, whether its camera is set up, and
        how much of the video the camera could be placed in. Latest first."""
        by: dict[str, dict] = {}
        for r in results:
            e = by.setdefault(r["event"], {"season": r["season"], "processed": 0, "last": 0.0, "placed": []})
            e["processed"] += 1
            e["last"] = max(e["last"], r["when"])
            if r["placed"] is not None:
                e["placed"].append(r["placed"])
        names: dict[str, dict] = {}
        if by:
            try:
                marks = ",".join("?" * len(by))
                for row in self._db("SELECT e.event_key AS key, e.name AS name, COUNT(m.match_key) AS total FROM events e "
                                    f"LEFT JOIN matches m ON m.event_key = e.event_key WHERE e.event_key IN ({marks}) "
                                    "GROUP BY e.event_key", list(by)):
                    names[row["key"]] = row
            except sqlite3.Error:                 # no event list on this computer: events are shown by their code
                pass
        for k in by:
            rec = self.own(k + "_qm1")
            if rec:
                names[k] = {"name": rec.get("name") or k, "total": 1}
        out = [{"key": k, "season": e["season"], "name": names.get(k, {}).get("name") or k,
                "total": names.get(k, {}).get("total") or None, "processed": e["processed"], "last": e["last"],
                "camera_ready": self.calibrated(k),
                "placed": round(sum(e["placed"]) / len(e["placed"]), 3) if e["placed"] else None} for k, e in by.items()]
        return sorted(out, key=lambda e: -e["last"])

    def quality(self) -> list[dict]:
        """Per processed match: the share of robot-time that has a position (robots never followed count as zero),
        the share of the video the camera was placed in, and whether the stream's score was read."""
        out = []
        for r in self.results():
            row = {"key": r["key"], "label": r["label"], "event": r["event"], "season": r["season"],
                   "placed": r["placed"], "followed": None, "on_field": r["on_field"],
                   "score_read": (self.run_dir(r["key"]) / "scores.csv").exists()}
            if r["on_field"]:
                try:
                    s, span = self.samples(r["key"])
                except (OSError, ValueError, KeyError):
                    s, span = None, 0.0
                teams = [int(t) for t in (*r["red"], *r["blue"])]
                if s is not None and span and teams:
                    row["followed"] = round(float(np.mean([min(1.0, int((s["team"] == t).sum()) / HZ / span)
                                                           for t in teams])), 3)
            out.append(row)
        return out

    def search(self, text: str, limit: int = 6) -> dict:
        """What a typed word could mean: teams seen in processed matches, processed matches, events."""
        q = (text or "").strip().lower()
        if not q:
            return {"teams": [], "matches": [], "events": []}
        results = self.results()
        teams: dict[tuple[int, int], int] = {}
        for r in results:
            for t in (*r["red"], *r["blue"]):
                teams[(int(t), r["season"])] = teams.get((int(t), r["season"]), 0) + 1
        found_teams = sorted(((t, y, n) for (t, y), n in teams.items() if q.isdigit() and str(t).startswith(q)),
                             key=lambda x: (x[0] != int(q), -x[1], x[0]))[:limit] if q.isdigit() else []
        matches = [r for r in results if q in r["key"].lower() or q in r["label"].lower()][:limit]
        events = []
        if len(q) >= 3 and not q.isdigit():
            try:
                like = f"%{q}%"
                events = self._db("SELECT e.event_key AS key, e.name AS name, e.year AS year FROM events e "
                                  "JOIN matches m ON m.event_key = e.event_key WHERE (lower(e.name) LIKE ? OR e.event_key LIKE ?) "
                                  "GROUP BY e.event_key HAVING COUNT(m.video_id) > 0 ORDER BY e.year DESC, e.start_date DESC LIMIT ?",
                                  (like, like, limit))
            except sqlite3.Error:
                events = []
        return {"teams": [{"team": t, "season": y, "matches": n} for t, y, n in found_teams],
                "matches": [{"key": r["key"], "label": r["label"], "event": r["event"], "red": r["red"], "blue": r["blue"]}
                            for r in matches],
                "events": events}

    def teams(self, season: int) -> list[dict]:
        count: dict[int, int] = {}
        for r in self.results():
            if r["season"] == season and r["on_field"]:
                for team in self.samples(r["key"])[0]["team"].unique():
                    count[int(team)] = count.get(int(team), 0) + 1
        return [{"team": t, "matches": n} for t, n in sorted(count.items())]

    def autonomous(self, team: int, season: int) -> dict:
        """Every processed autonomous of a team as it was played (blue wall on the left, red wall on the right, as in
        the video), and the routines among the ones followed well enough to compare. The routines are found with
        the runs turned alike (own wall on the left) and given back on the side each alliance played them."""
        field = self.fields[season]
        left, auto_s = own_left_alliance(field), self.auto_s[season]
        runs = []
        for r in sorted(self.results(), key=lambda r: match_order(r["key"])):
            if r["season"] != season or not r["on_field"] or team not in [int(t) for t in (*r["red"], *r["blue"])]:
                continue
            alliance = "red" if team in [int(t) for t in r["red"]] else "blue"
            s = self.samples(r["key"])[0]
            mine = s[s["team"] == team]
            t, xy = mine["t"].to_numpy(), mine[["x", "y"]].to_numpy()
            path = auto_path(t, xy, auto_s)
            path["points"] = auto_path(t, mirror(xy, alliance, field, left), auto_s)["points"]
            runs.append({"match": r["key"], "label": r["label"], "event": r["event"], "alliance": alliance,
                         "routine": None, **path})
        full = [i for i, x in enumerate(runs)
                if x["start"] and x["seen_s"] >= COMPLETE * auto_s and x["distance_m"] >= STAYED_M]
        routines = auto_routines([runs[i]["points"] for i in full], radius_m=1.0) if full else []
        for k, routine in enumerate(routines):
            members = routine.pop("members")
            for m in members:
                runs[full[m]]["routine"] = k
            routine["sides"] = {a: np.round(mirror(np.asarray(routine["path"]), a, field, left), 2).tolist()
                                for a in sorted({runs[full[m]]["alliance"] for m in members})}
        for x in runs:
            del x["points"]
        return {"team": team, "season": season, "auto_s": auto_s, "field": self.geometry(season),
                "runs": runs, "routines": routines, "compared": len(full), "min_seen_s": COMPLETE * auto_s}

    def match_autonomous(self, key: str) -> dict:
        """The six autonomous paths of one match, as it was played."""
        info = self.info(key)
        if not info["on_field"]:
            return {"on_field": False, **info}
        season, s = info["season"], self.samples(key)[0]
        robots = []
        for alliance in ("red", "blue"):
            for team in info[alliance]:
                mine = s[s["team"] == int(team)]
                path = auto_path(mine["t"].to_numpy(), mine[["x", "y"]].to_numpy(), self.auto_s[season])
                del path["points"]
                robots.append({"team": int(team), "alliance": alliance, **path})
        return {**info, "auto_s": self.auto_s[season], "field": self.geometry(season), "robots": robots}

    def movement(self, team: int, season: int, match: str | None = None, when: str = "", station: int = 0) -> dict:
        """Heat map, usual drives, autonomous paths and favourite spots of a team: in one match as it was
        played, or over all its processed matches, turned so that its own alliance wall is always on the left.
        `when` limits it to one part of the match (see `phases`), `station` to matches driven from that
        driver station (1-3)."""
        field = self.fields[season]
        windows = {name: (a, b) for name, a, b in phases(season, self.auto_s[season])}
        when = when if when in windows else ""
        start, stop = windows.get(when, (0.0, math.inf))
        left = own_left_alliance(field)
        keys = [match] if match else [r["key"] for r in self.results() if r["season"] == season and r["on_field"]]
        nx, ny = int(math.ceil(field.length / HEAT_CELL_M)), int(math.ceil(field.width / HEAT_CELL_M))
        heat = np.zeros((nx, ny))
        stood, drives, autos, trail, used, alliance = [], [], [], [], [], None
        for key in keys:
            s = self.samples(key)[0]
            r = s[s["team"] == team]
            if len(r) < 10 * HZ:
                continue
            if station:                  # the schedule lists each alliance in driver station order
                sides = (self.meta(key).get("schedule") or {}).values()
                if not any(team in [int(t) for t in side][station - 1:station] for side in sides):
                    continue
            r = r[(r["t"] >= start) & (r["t"] < stop)]
            if len(r) < 2 * HZ:
                continue
            used.append(key)
            alliance = r["alliance"].iloc[0]
            t, xy = r["t"].to_numpy(), r[["x", "y"]].to_numpy()
            if not match:
                xy = mirror(xy, alliance, field, left)
            heat += np.histogram2d(xy[:, 0], xy[:, 1], bins=(nx, ny),
                                   range=((0, nx * HEAT_CELL_M), (0, ny * HEAT_CELL_M)))[0] / HZ
            auto_end = self.auto_s[season]
            for seg in segments(t, xy):
                ts, p = t[seg], xy[seg]
                go = moving(ts, p)
                stood.append(p[~go & (ts > auto_end)])
                drives += trips(p[ts > auto_end], go[ts > auto_end])
                if match:
                    trail.append(np.round(p, 2).tolist())
            first = xy[t <= auto_end]
            if len(first) >= 3 * HZ and np.linalg.norm(np.diff(first, axis=0), axis=1).sum() > 1.0:
                autos.append(first.tolist())
        routes = auto_routines([d.tolist() for d in drives], radius_m=1.0) if drives else []
        return {"team": team, "season": season, "match": match, "matches": used,
                "when": when, "phases": list(windows), "station": station,
                "alliance": alliance if match else left, "field": self.geometry(season), "cell_m": HEAT_CELL_M,
                "heat": np.round(heat, 2).tolist(), "trail": trail,
                "routes": [r for r in routes if r["count"] >= 2][:5], "trips": len(drives),
                "autos": (auto_routines(autos, radius_m=1.0) if autos else [])[:4],
                "hotspots": hotspots(np.concatenate(stood) if stood else np.zeros((0, 2)), field.length, field.width)}
