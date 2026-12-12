"""Team numbers put right by hand: "from 0:30 to 0:55, 254 and 1678 are the other way round".

Kept beside the run (corrections.json) and applied wherever the run is read. The tracker's own files are not
changed, so a correction can always be taken back."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FILE = "corrections.json"
CSV = "tracks_corrected.csv"


def load(run_dir: Path) -> list[dict]:
    f = Path(run_dir) / FILE
    return json.loads(f.read_text()) if f.exists() else []


def add(run_dir: Path, schedule: dict, a: int, b: int, from_s: float | None, to_s: float | None) -> list[dict]:
    """Record one swap. `from_s`/`to_s` are seconds of match time; None means from the start / to the end."""
    a, b = int(a), int(b)
    if a == b:
        raise ValueError("Choose two different teams.")
    if not any({a, b} <= {int(t) for t in schedule.get(side, [])} for side in ("red", "blue")):
        raise ValueError("Choose two teams of the same alliance in this match.")
    from_s = 0.0 if from_s is None else float(from_s)
    if from_s < 0 or (to_s is not None and float(to_s) <= from_s):
        raise ValueError("The end has to be later than the start.")
    done = load(run_dir) + [{"a": a, "b": b, "from_s": from_s, "to_s": None if to_s is None else float(to_s)}]
    _save(run_dir, done)
    return done


def remove(run_dir: Path, index: int) -> list[dict]:
    done = load(run_dir)
    if not 0 <= index < len(done):
        raise ValueError("That correction is no longer there.")
    del done[index]
    _save(run_dir, done)
    return done


def swapped(team, t, corrections: list[dict]) -> np.ndarray:
    """`team` (numbers, NaN = unnamed) at the match times `t`, with the corrections applied in the order made."""
    team = np.array(team, dtype=float)
    t = np.asarray(t, dtype=float)
    for c in corrections:
        when = (t >= c["from_s"]) & (t <= (np.inf if c["to_s"] is None else c["to_s"]))
        was_a, was_b = when & (team == c["a"]), when & (team == c["b"])
        team[was_a], team[was_b] = c["b"], c["a"]
    return team


def apply(df: pd.DataFrame, corrections: list[dict]) -> pd.DataFrame:
    """A table with `team` and `match_time_s` columns, with the numbers put right."""
    if not corrections or not len(df):
        return df
    team = swapped(df["team"].astype("Float64").to_numpy(float, na_value=np.nan), df["match_time_s"], corrections)
    out = df.copy()
    out["team"] = pd.array(np.where(np.isfinite(team), team, np.nan), dtype="Float64").astype("Int64")
    return out


def apply_recording(rec: dict, corrections: list[dict]) -> dict:
    """The 3D replay's recording: each robot carries [first sample, label] changes at `hz` samples a second."""
    if not corrections:
        return rec
    t = np.arange(rec["n"]) / rec["hz"]
    for robot in rec["robots"]:
        labels = np.empty(rec["n"], dtype=object)
        for i, label in robot["teams"]:
            labels[i:] = label
        number = np.array([float(x) if str(x).isdigit() else np.nan for x in labels])
        now = swapped(number, t, corrections)
        out, last = [], None
        for i, (was, new) in enumerate(zip(labels, now)):
            label = str(int(new)) if np.isfinite(new) else was
            if label != last:
                out.append([i, label])
                last = label
        robot["teams"] = out
    return rec


def _save(run_dir: Path, done: list[dict]) -> None:
    run_dir = Path(run_dir)
    (run_dir / FILE).write_text(json.dumps(done, indent=1))
    tracks, csv = run_dir / "tracks.parquet", run_dir / CSV
    if done and tracks.exists():                    # the spreadsheet copy, for use outside the app
        apply(pd.read_parquet(tracks), done).to_csv(csv, index=False)
    elif csv.exists():
        csv.unlink()
