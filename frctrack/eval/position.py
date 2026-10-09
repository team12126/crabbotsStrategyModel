"""Position error at labelled reference points (data/labels/ref_points/<match_key>.csv:
`frame, team, x_m, y_m`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def position_errors(tracks: pd.DataFrame, refs: pd.DataFrame) -> dict:
    by_key = tracks.dropna(subset=["team", "x_m"]).set_index(["frame", "team"])
    errs, missing = [], 0
    for r in refs.itertuples():
        key = (int(r.frame), int(r.team))
        if key not in by_key.index:
            missing += 1
            continue
        row = by_key.loc[key]
        row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
        errs.append(float(np.hypot(row["x_m"] - r.x_m, row["y_m"] - r.y_m)))
    e = np.array(errs)
    return {"n": len(e), "missing": missing,
            "median_m": float(np.median(e)) if len(e) else None,
            "mean_m": float(e.mean()) if len(e) else None,
            "p90_m": float(np.percentile(e, 90)) if len(e) else None}


def load_refs(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)
