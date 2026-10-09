"""All analytics for one run: field map replays, interactions, roles -> runs/<match_key>/analytics/."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from frctrack.analytics import field_map, interactions, roles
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
    events = [{"t0": e.start_s, "t1": e.end_s, "a": e.team_a, "b": e.team_b, "x": e.mid_x, "y": e.mid_y}
              for e in inter.itertuples()]
    field_map.replay_html(tl, field, out / "field_map.html", match, a.trail_s, events)
    viewer = None
    if cfg.paths.brain is not None and (cfg.paths.brain / "scripts" / "build_replay_viewer.py").exists():
        # 3D replay in brAIn's viewer (field model, robots with team labels, match clock).
        from frctrack.output.replay3d import build_replay, write_viewer

        rep = out / "replay3d.json"
        rep.write_text(json.dumps(build_replay(tracks, meta, field, cfg.paths.brain, a.hz, match_json),
                                  separators=(",", ":")))
        viewer = str(write_viewer([rep], out / "replay3d.html", cfg.paths.brain))
    if render_mp4:
        field_map.replay_mp4(tl, field, out / "field_map.mp4", a.trail_s, match)
    return {"interactions": len(inter), "likely_contact": int(inter["likely_contact"].sum()) if len(inter) else 0,
            "traffic": len(traffic), "role_windows": len(feats),
            "roles_model": cfg.roles.model if model.exists() else "v1", "replay3d": viewer}
