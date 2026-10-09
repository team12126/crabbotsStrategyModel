"""Per-frame output table: one row per (processed frame, track slot)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["frame", "video_t_s", "match_time_s", "track_id", "team", "alliance", "x_m", "y_m", "vx", "vy",
           "identity_confidence", "is_locked", "is_coasting"]
EXTRA = ["period", "box_x1", "box_y1", "box_x2", "box_y2", "box_conf", "bumper_x1", "bumper_y1", "bumper_x2",
         "bumper_y2", "calibrated", "reacquired", "tracklet", "pos_source"]


def write_tracks(df: pd.DataFrame, out_dir: Path) -> None:
    """tracks.parquet keeps the extra columns (render boxes, period, calibration); tracks.csv is the
    spec schema only."""
    df = df[COLUMNS + [c for c in EXTRA if c in df.columns]]
    df.to_parquet(out_dir / "tracks.parquet", index=False)
    df[COLUMNS].to_csv(out_dir / "tracks.csv", index=False, float_format="%.4f")


def read_tracks(run_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(run_dir / "tracks.parquet")
