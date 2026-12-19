"""A bundle: one processed match as a small zip that can be shared and unpacked into another data folder.

Only tracking results go in (never video, local paths or the Blue Alliance key). Corrections are baked in, so a
bundle is what it claims to be. Unpacking it into `runs/<key>/` makes the app treat the match as processed."""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import pandas as pd

from app import __version__
from app.library import MATCH_KEY
from frctrack.output import corrections

SCHEMA_VERSION = 1
MAX_UNPACKED = 200_000_000        # bytes; a real bundle is about 1 MB, this only stops a zip bomb
# The columns the app reads. The pixel boxes and tracklets only serve the annotated video.
TRACK_COLUMNS = ["frame", "video_t_s", "match_time_s", "track_id", "team", "alliance", "x_m", "y_m", "vx", "vy",
                 "identity_confidence", "is_locked", "is_coasting", "period", "calibrated", "reacquired", "pos_source"]
# Whitelist, so a new key in run_meta.json (a model path, say) is never shared by accident.
META_KEYS = ["match_key", "space", "clock", "frames", "fps", "calibrated_frac", "schedule", "association",
             "detector_tta", "appearance_agreement", "n_tracklets", "eval", "analytics"]
EXTRA = ["scores.csv", "analytics/roles.csv", "analytics/interactions.csv"]


def _model(path: str | None) -> str:
    """'...\\detector\\vH2\\best.pt+...\\vA0\\best.pt' -> 'vH2+vA0', '...\\ocr\\v6' -> 'v6' (installed copies have no git sha)."""
    return "+".join((Path(p).parent if Path(p).suffix else Path(p)).name for p in (path or "").split("+") if p) or "?"


def _finite(v):
    """NaN/inf become null: Python writes them bare, which is not valid JSON, and the network's checker could not read the file."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_finite(x) for x in v]
    return v


def pipeline(meta: dict) -> str:
    # ponytail: model folder names stand in for a pipeline generation; a real counter once the tracker has one.
    return f"det={_model(meta.get('detector'))};ocr={_model(meta.get('ocr_model'))};tta={int(bool(meta.get('detector_tta')))}"


def quality(meta: dict, scored: bool) -> float:
    """0..1: the share of the video the camera was placed in, times the share of robot-time with a named team,
    less a tenth when the score could not be read."""
    named = ((meta.get("eval") or {}).get("sanity") or {}).get("identified_frac") or 0.0
    return round((meta.get("calibrated_frac") or 0.0) * named * (1.0 if scored else 0.9), 4)


def export(run_dir: Path, out: Path) -> dict:
    """Write the bundle for `run_dir` to the zip `out`. Returns the manifest that was put in run_meta.json."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run_meta.json").read_text())
    fixes = corrections.load(run_dir)
    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    tracks = corrections.apply(tracks, fixes)[[c for c in TRACK_COLUMNS if c in tracks.columns]]
    scored = (run_dir / "scores.csv").exists() and bool(pd.read_csv(run_dir / "scores.csv")[["red", "blue"]].to_numpy().any())
    shared = _finite({k: meta[k] for k in META_KEYS if k in meta})
    shared.update(schema_version=SCHEMA_VERSION, app_version=__version__, pipeline=pipeline(meta),
                  quality=quality(meta, scored), fixed=bool(fixes))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("run_meta.json", json.dumps(shared, indent=1))
        z.writestr("tracks.parquet", tracks.to_parquet(index=False))
        for name in EXTRA:
            if (run_dir / name).exists():
                z.write(run_dir / name, name)
        rec = run_dir / "analytics" / "recording.json"
        if rec.exists():
            z.writestr("analytics/recording.json", json.dumps(corrections.apply_recording(json.loads(rec.read_text()), fixes)))
    return shared


def unpack(bundle: Path, runs: Path) -> Path:
    """Unpack a bundle into `runs/<match_key>/`, marked as from the network so it is never shared again."""
    with zipfile.ZipFile(bundle) as z:
        meta = json.loads(z.read("run_meta.json"))
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unknown bundle version {meta.get('schema_version')!r}")
        if not MATCH_KEY.fullmatch(str(meta.get("match_key"))):      # it names a folder: a stranger's bundle must not pick ../
            raise ValueError("bundle names no real match")
        if sum(i.file_size for i in z.infolist()) > MAX_UNPACKED:
            raise ValueError("bundle is too large")
        dest = Path(runs) / meta["match_key"]
        for name in z.namelist():            # only the files we know, so a crafted zip cannot write elsewhere
            if name in ["run_meta.json", "tracks.parquet", "analytics/recording.json", *EXTRA]:
                z.extract(name, dest)
    meta["source"] = "network"
    (dest / "run_meta.json").write_text(json.dumps(meta, indent=1))
    return dest
