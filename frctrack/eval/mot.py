"""Identity metrics against ground truth.

Ground truth (data/labels/gt_tracks/<match_key>.csv) is sparse: `frame, team, x1, y1, x2, y2` pixel
boxes of robots on chosen frames, identified by team number. Hypotheses come from the run's
tracks.parquet: matched boxes labelled with the displayed team (or "track<N>" when undecided).
IDs are compared as team numbers, so IDF1 directly measures "the right number on the right robot"
and every change of the displayed team on a GT robot counts as an ID switch.
"""
from __future__ import annotations

from pathlib import Path

import motmetrics as mm
import numpy as np
import pandas as pd

if not hasattr(np, "asfarray"):           # motmetrics still calls the NumPy 1.x name
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)  # noqa: E731


def load_gt(path: Path) -> pd.DataFrame:
    gt = pd.read_csv(path)
    missing = {"frame", "team", "x1", "y1", "x2", "y2"} - set(gt.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return gt


def identity_metrics(tracks: pd.DataFrame, gt: pd.DataFrame, iou_min: float = 0.3) -> dict:
    acc = mm.MOTAccumulator(auto_id=False)
    hyp = tracks[tracks["box_x1"].notna()]
    hyp_by_frame = {f: g for f, g in hyp.groupby("frame")}
    processed = np.array(sorted(tracks["frame"].unique()))
    for i, (frame, g) in enumerate(gt.groupby("frame")):
        # GT may be marked on a frame the run skipped (process_fps < native): use the nearest one.
        j = int(np.abs(processed - frame).argmin()) if len(processed) else 0
        near = int(processed[j]) if len(processed) and abs(processed[j] - frame) <= 2 else frame
        h = hyp_by_frame.get(near)
        gt_ids = [int(t) for t in g["team"]]                    # motmetrics needs numeric ids
        gt_boxes = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        if h is None:
            acc.update(gt_ids, [], np.empty((len(gt_ids), 0)), frameid=i)
            continue
        hyp_ids = [int(t) if pd.notna(t) else -1 - int(k) for t, k in zip(h["team"], h["track_id"])]   # undecided: -1-track
        hyp_boxes = h[["box_x1", "box_y1", "box_x2", "box_y2"]].to_numpy(float)
        dist = mm.distances.iou_matrix(_xywh(gt_boxes), _xywh(hyp_boxes), max_iou=1 - iou_min)
        acc.update(gt_ids, hyp_ids, dist, frameid=i)
    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=["idf1", "idp", "idr", "num_switches", "mota", "recall", "precision",
                                       "num_frames", "num_objects"], name="run")
    out = {k: float(v) for k, v in summary.iloc[0].items()}
    # Fraction of GT robots that are matched AND shown with the right number.
    ev = acc.mot_events
    matches = ev[ev["Type"].isin(["MATCH", "SWITCH"])]
    out["id_correct"] = float((matches["OId"] == matches["HId"]).sum() / max(1, out["num_objects"]))
    return out


def _xywh(b: np.ndarray) -> np.ndarray:
    b = np.asarray(b, float).reshape(-1, 4)
    return np.column_stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]])
