"""Physical plausibility of a run's positions (no ground truth needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from frctrack.calibration.field import Field


def sanity(tracks: pd.DataFrame, field: Field, margin: float = 0.5) -> dict:
    born = tracks.dropna(subset=["x_m"])
    inside = (born["x_m"].between(-margin, field.length + margin) & born["y_m"].between(-margin, field.width + margin))
    speed = np.hypot(born["vx"], born["vy"])
    diff_speeds = []
    for _, g in born.sort_values("frame").groupby("track_id"):
        dt = np.diff(g["video_t_s"].to_numpy())
        d = np.hypot(np.diff(g["x_m"].to_numpy()), np.diff(g["y_m"].to_numpy()))
        # A re-acquisition moves the track to another robot: that step is not motion.
        reacq = g["reacquired"].to_numpy()[1:] if "reacquired" in g else np.zeros(len(dt), bool)
        ok = (dt > 0) & ~reacq
        diff_speeds.append(d[ok] / dt[ok])
    ds = np.concatenate(diff_speeds) if diff_speeds else np.zeros(0)
    return {"in_field_frac": float(inside.mean()) if len(born) else None,
            "max_speed_mps": float(speed.max()) if len(speed) else None,
            "p99_speed_mps": float(np.percentile(speed, 99)) if len(speed) else None,
            "max_step_speed_mps": float(ds.max()) if len(ds) else None,
            "p99_step_speed_mps": float(np.percentile(ds, 99)) if len(ds) else None,
            "coasting_frac": float(born["is_coasting"].mean()) if len(born) else None,
            "identified_frac": float(born["team"].notna().mean()) if len(born) else None,
            "locked_frac": float(born["is_locked"].mean()) if len(born) else None}
