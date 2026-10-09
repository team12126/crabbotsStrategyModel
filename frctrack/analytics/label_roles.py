"""Hand-labelling of role windows: loops a window's top-down clip; press o/d/s/i to label the
highlighted robot (offensive/defensive/support/idle), n to skip, q to quit. Labels are appended to
data/labels/roles.csv (match_key, team, t0, t1, role)."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from frctrack.analytics.field_map import RED, BLUE, _to_px, field_canvas
from frctrack.analytics.interactions import resample
from frctrack.calibration.field import Field

KEYS = {ord("o"): "offensive", ord("d"): "defensive", ord("s"): "support", ord("i"): "idle"}
COLUMNS = ["match_key", "team", "t0", "t1", "role"]


def window_frames(tl, field: Field, team: int, t0: float, t1: float) -> list[np.ndarray]:
    base = field_canvas(field)
    k_focus = tl.teams.index(team)
    idx = np.where((tl.t >= t0) & (tl.t <= t1))[0]
    frames = []
    for n, i in enumerate(idx):
        img = base.copy()
        for k, (tm, al) in enumerate(zip(tl.teams, tl.alliances)):
            col = RED if al == "red" else BLUE
            seg = tl.pos[idx[0]:i + 1, k]
            pts = _to_px(seg[np.isfinite(seg).all(axis=1)], field).astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, col, 3 if k == k_focus else 1, cv2.LINE_AA)
            if np.isfinite(tl.pos[i, k]).all():
                p = tuple(_to_px(tl.pos[i, k], field).astype(int))
                cv2.circle(img, p, 15 if k == k_focus else 10, col, -1, cv2.LINE_AA)
                if k == k_focus:
                    cv2.circle(img, p, 20, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(img, str(tm), (p[0] - 16, p[1] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(img, f"team {team}  {t0:.1f}-{t1:.1f}s   o/d/s/i label, n skip, q quit", (40, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
        frames.append(img)
    return frames


def label(runs: list[Path], field_of, labels_file: Path, n: int, seed: int = 0) -> int:
    done = pd.read_csv(labels_file) if labels_file.exists() else pd.DataFrame(columns=COLUMNS)
    seen = set(zip(done["match_key"], done["team"], done["t0"]))
    cands = []
    for run in runs:
        roles_csv = run / "analytics" / "roles.csv"
        if roles_csv.exists():
            w = pd.read_csv(roles_csv)
            cands += [(run, r.team, r.t0, r.t1) for r in w.itertuples() if (run.name, r.team, r.t0) not in seen]
    random.Random(seed).shuffle(cands)
    added = 0
    for run, team, t0, t1 in cands[:n]:
        tl = resample(pd.read_parquet(run / "tracks.parquet"), 10.0)
        frames = window_frames(tl, field_of(run.name), int(team), t0, t1)
        role, i = None, 0
        while role is None:
            cv2.imshow("label roles", frames[i % len(frames)])
            key = cv2.waitKey(100) & 0xFF
            i += 1
            if key == ord("q"):
                cv2.destroyAllWindows()
                return added
            if key == ord("n"):
                break
            role = KEYS.get(key)
        if role:
            row = pd.DataFrame([[run.name, int(team), t0, t1, role]], columns=COLUMNS)
            row.to_csv(labels_file, mode="a", header=not labels_file.exists(), index=False)
            added += 1
    cv2.destroyAllWindows()
    return added
