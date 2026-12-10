"""Pictures of the robots in finished runs: what the appearance model (appearance.py) learns from.

For every stretch of every track (a piece that should be one robot) a few pictures, with the team the run shows
there and how sure it is. -> data/crops/robots/<match>.pkl
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from frctrack.config import IdentityConfig
from frctrack.identity.appearance import robot_picture
from frctrack.identity.tracklets import build_tracklets, load_log


def collect(run_dir: Path, out_dir: Path, cfg: IdentityConfig, per_stretch: int = 12) -> int:
    """Save the pictures of one run (it needs its video). Returns how many."""
    meta = json.loads((run_dir / "run_meta.json").read_text())
    t = pd.read_parquet(run_dir / "tracks.parquet").sort_values(["frame", "track_id"]).reset_index(drop=True)
    frames = np.sort(t["frame"].unique())
    n = len(frames)
    box = t[["box_x1", "box_y1", "box_x2", "box_y2"]].to_numpy(float).reshape(n, 6, 4)
    team = t["team"].astype("Int64").fillna(-1).to_numpy(int).reshape(n, 6)
    conf = t["identity_confidence"].to_numpy(float).reshape(n, 6)
    locked = t["is_locked"].fillna(False).to_numpy(bool).reshape(n, 6)
    log = load_log(run_dir / "tracklog.npz")
    need: dict[int, list[tuple[int, int, int]]] = {}
    for k, tl in enumerate(build_tracklets(log, cfg, meta["fps"])):
        rows = np.arange(tl.f0, min(tl.f1 + 1, n))
        rows = rows[log.matched[rows, tl.tid] & np.isfinite(box[rows, tl.tid, 0])]
        if len(rows) < 3:
            continue
        count = min(per_stretch, max(1, len(rows) // 3))
        for r in rows[np.unique(np.linspace(0, len(rows) - 1, count).astype(int))]:
            need.setdefault(int(frames[r]), []).append((int(r), tl.tid, k))
    crops = []
    video = cv2.VideoCapture(meta["video"])
    for index in range(max(need, default=-1) + 1):
        if not video.grab():
            break
        if index not in need:
            continue
        image = video.retrieve()[1]
        for r, tid, k in need[index]:
            picture = robot_picture(image, box[r, tid])
            if picture is None:
                continue
            jpg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()
            crops.append({"row": r, "tid": tid, "tracklet": k, "frame": index, "team": int(team[r, tid]),
                          "conf": float(conf[r, tid]), "locked": bool(locked[r, tid]), "jpg": jpg})
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{meta['match_key']}.pkl", "wb") as f:
        pickle.dump({"match": meta["match_key"], "schedule": meta["schedule"], "crops": crops}, f)
    return len(crops)
