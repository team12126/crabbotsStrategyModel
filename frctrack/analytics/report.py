"""All analytics for one run: field map replays, interactions, roles -> runs/<match_key>/analytics/."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from frctrack.analytics import field_map, interactions, roles, scouting
from frctrack.output import recording
from frctrack.calibration.field import Field
from frctrack.config import Config


def analyze(cfg: Config, field: Field, run_dir: Path, render_mp4: bool = True, match_json: dict | None = None) -> dict:
    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    meta = json.loads((run_dir / "run_meta.json").read_text())
    out = run_dir / "analytics"
    out.mkdir(exist_ok=True)
    match = meta["match_key"]
    a = cfg.analytics
    if tracks.dropna(subset=["team", "x_m"]).empty:
        return {"skipped": "no identified robots (no OCR reads)"}
    tl = interactions.resample(tracks, a.hz)
    inter = interactions.proximity_events(tl, a, same_alliance=False)
    traffic = interactions.proximity_events(tl, a, same_alliance=True)
    inter.to_csv(out / "interactions.csv", index=False)
    traffic.to_csv(out / "traffic.csv", index=False)
    interactions.pair_matrix(inter, meta["schedule"]["red"], meta["schedule"]["blue"]).to_csv(out / "pair_matrix.csv")
    interactions.heatmap(inter, field, out / "interaction_heatmap.png", a.kde_bandwidth_m, f"{match}: interaction hotspots")
    feats = roles.window_features(tl, field, inter, cfg.roles)
    model = cfg.data / "models" / "roles" / cfg.roles.model / "model.txt"
    if len(feats):
        feats["role_v1"] = roles.v1_predict(feats, cfg.roles)
        if model.exists():
            used = json.loads((model.parent / "metrics.json").read_text())["features"]
            extra = [c for c in used if c not in roles.FEATURES]
            if extra:          # the IRL variant (kept when it beat plain v2 in cross-validation)
                from frctrack.analytics.irl import window_rewards

                feats = feats.join(window_rewards(tl, field, feats))
            feats["role"] = roles.v2_predict(feats, cfg.roles, model, extra)
        else:
            feats["role"] = feats["role_v1"]
        feats.insert(0, "match_key", match)
        feats.to_csv(out / "roles.csv", index=False)
        roles.summarize(feats).to_csv(out / "roles_summary.csv", index=False)
        roles.timeline_png(feats, out / "roles_timeline.png", f"{match}: roles ({cfg.roles.model if model.exists() else 'v1'})")
    # One recording per match for the visualizer (frctrack serve / frctrack viewer).
    sc = run_dir / "scores.csv"
    scores = pd.read_csv(sc) if sc.exists() else None
    scoring = scouting.attribute_scoring(tl, scores, field) if scores is not None else None
    if scoring is not None:
        scoring.assign(teams=scoring["teams"].map(lambda v: " ".join(map(str, v)))).to_csv(out / "scoring.csv", index=False)
    recording.write(recording.build(tracks, meta, field.length, field.width, a.hz, match_json, scores, inter,
                                    feats[["team", "t0", "t1", "role"]] if len(feats) else None, scoring),
                    out / "recording.json")
    if render_mp4:
        field_map.replay_mp4(tl, field, out / "field_map.mp4", a.trail_s, match)
    return {"interactions": len(inter), "likely_contact": int(inter["likely_contact"].sum()) if len(inter) else 0,
            "traffic": len(traffic), "role_windows": len(feats),
            "roles_model": cfg.roles.model if model.exists() else "v1"}
