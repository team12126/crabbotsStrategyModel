"""A bundle round trip: what is shared reads the same as the original, and leaks no local path."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from app import bundle
from app.library import Library
from frctrack.calibration.field import load_field

KEY = "2026test_qm1"


def _run(root: Path) -> Path:
    run = root / KEY
    (run / "analytics").mkdir(parents=True)
    t = np.arange(0, 60, 0.1)
    pd.DataFrame({"frame": np.arange(len(t)), "match_time_s": t, "team": 111, "alliance": "red", "x_m": 13.0 + np.sin(t),
                  "y_m": 2.0, "pos_source": 0, "box_x1": 1.0, "tracklet": 7}).to_parquet(run / "tracks.parquet")
    (run / "run_meta.json").write_text(json.dumps({
        "match_key": KEY, "video": "C:/Users/Someone/videos/x.mp4", "git": "abc", "ocr_model": "C:/m/ocr/v6",
        "detector": "C:/m/detector/vH2/best.pt+C:/m/detector/vA0/best.pt", "space": "field", "calibrated_frac": 1.0,
        "schedule": {"red": [111, 2, 3], "blue": [4, 5, 6]}, "clock": {"auto_s": 20.0},
        "eval": {"sanity": {"identified_frac": 0.9}}}))
    (run / "scores.csv").write_text("match_time_s,red,blue\n0,0,0\n20,15,12\n150,80,95\n")
    (run / "analytics" / "recording.json").write_text(json.dumps({"n": 1, "hz": 10, "robots": []}))
    return run


def test_round_trip_and_privacy(tmp_path):
    run = _run(tmp_path / "a")
    shared = bundle.export(run, tmp_path / "b.zip")
    assert shared["pipeline"] == "det=vH2+vA0;ocr=v6;tta=0" and shared["quality"] == 0.9 and not shared["fixed"]
    with zipfile.ZipFile(tmp_path / "b.zip") as z:
        text = z.read("run_meta.json").decode()
    assert "Someone" not in text and "video" not in text and "git" not in text and "C:/m" not in text
    assert "box_x1" not in pd.read_parquet(bundle.unpack(tmp_path / "b.zip", tmp_path / "c") / "tracks.parquet")

    field = load_field(Path(__file__).resolve().parents[1] / "config" / "fields", 2026, "2026.yaml")
    libs = []
    for root in (tmp_path / "a", tmp_path / "c"):
        lib = Library.__new__(Library)
        lib.runs, lib.fields, lib._cache, lib.auto_s = root, {2026: field}, {}, {2026: 20.0}
        libs.append(lib)
    a, c = libs
    assert c.has_run(KEY) and c.meta(KEY)["source"] == "network"
    pd.testing.assert_frame_equal(a.samples(KEY)[0], c.samples(KEY)[0])
    assert a.score(KEY) == c.score(KEY)


def test_corrections_are_baked_in(tmp_path):
    run = _run(tmp_path / "a")
    meta = json.loads((run / "run_meta.json").read_text())
    from frctrack.output import corrections
    corrections.add(run, meta["schedule"], 111, 2, None, None)
    assert bundle.export(run, tmp_path / "b.zip")["fixed"]
    got = pd.read_parquet(bundle.unpack(tmp_path / "b.zip", tmp_path / "c") / "tracks.parquet")
    assert set(got["team"]) == {2} and not (tmp_path / "c" / KEY / "corrections.json").exists()


def test_nan_in_meta_is_shared_as_valid_json(tmp_path):
    """The network's checker is JavaScript: a bare NaN in run_meta.json made it read no teams and reject the bundle."""
    run = _run(tmp_path / "a")
    meta = json.loads((run / "run_meta.json").read_text())
    meta["eval"]["speed_mps"] = float("nan")
    (run / "run_meta.json").write_text(json.dumps(meta))
    bundle.export(run, tmp_path / "b.zip")
    with zipfile.ZipFile(tmp_path / "b.zip") as z:
        text = z.read("run_meta.json").decode()
    assert "NaN" not in text and json.loads(text, parse_constant=lambda c: 1 / 0)["eval"]["speed_mps"] is None
