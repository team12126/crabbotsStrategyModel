"""The pieces of the Windows package that can be tested anywhere (packaging/build_windows.py, the launcher and the
installer agree on names, the first-start copy keeps the user's event list)."""
from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def build():
    spec = importlib.util.spec_from_file_location("build_windows", ROOT / "packaging" / "build_windows.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CONFIG = """paths:
  data: Y:/somewhere/frctrack_data
  runs: runs
  brain: Y:/somewhere/brAIn   # a checkout

tba:
  base_url: https://example.org   # keep this comment
"""


def test_packaged_config_has_relative_folders_and_no_brain(build):
    out = build.packaged_config(CONFIG)
    raw = yaml.safe_load(out)
    assert raw["paths"] == {"data": "data", "runs": "runs"}
    assert raw["tba"]["base_url"] == "https://example.org" and "# keep this comment" in out
    with pytest.raises(ValueError):
        build.packaged_config("tba:\n  req_per_s: 4\n")


def test_the_real_config_packages_cleanly(build):
    raw = yaml.safe_load(build.packaged_config((ROOT / "config.yaml").read_text(encoding="utf-8")))
    assert raw["paths"]["data"] == "data" and "brain" not in raw["paths"]
    assert raw["detection"]["weights"]                      # the rest is as tested


def test_python_path_file(build):
    lines = build.pth_text().splitlines()
    assert lines[:2] == ["python311.zip", "."] and r"Lib\site-packages" in lines and ".." in lines
    assert lines[-1] == "import site"


def test_version_is_read_from_the_app(build):
    assert build.version_of(ROOT) == __import__("app").__version__


def test_forbidden_finds_what_belongs_to_a_user(build, tmp_path):
    root = tmp_path / "pkg"
    for d in ("python/Lib/site-packages/torch", "app", "seed/models/detector/v1", "seed/.cache/web", "tools"):
        (root / d).mkdir(parents=True)
    (root / "seed/models/detector/v1/best.pt").write_bytes(b"x")
    (root / "seed/manifest.db").write_bytes(b"x")
    (root / "python/Lib/site-packages/torch/a.pyd").write_bytes(b"x")
    assert build.forbidden(root) == []
    (root / "python/Lib/site-packages/torch/sample.mp4").write_bytes(b"x")     # a video anywhere
    (root / "runs").mkdir()                                                    # the user's results
    (root / "seed/calib").mkdir()
    (root / "seed/models/ocr").mkdir()
    (root / "seed/models/labels").mkdir()                                      # not a model folder
    (root / "app/tracks.parquet").write_bytes(b"x")
    (root / "seed/.cache/hf").mkdir()
    (root / "seed/dataset.zip").write_bytes(b"x")
    bad = build.forbidden(root)
    for expected in ("python/Lib/site-packages/torch/sample.mp4", "runs", "seed/calib", "seed/models/labels",
                     "app/tracks.parquet", "seed/.cache/hf", "seed/dataset.zip"):
        assert expected in bad, expected
    assert "seed/models/ocr" not in bad


def _full_manifest(path: Path) -> None:
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE events(event_key TEXT PRIMARY KEY, year INT, name TEXT, event_type INT, start_date TEXT, timezone TEXT,
      webcasts TEXT, matches_crawled INT DEFAULT 0, crawled_at REAL);
    CREATE TABLE frames(match_key TEXT, frame_idx INT, video_t_s REAL, path TEXT, sharpness REAL, label_status TEXT,
      model_conf REAL, PRIMARY KEY(match_key, frame_idx));
    CREATE TABLE matches(match_key TEXT PRIMARY KEY, year INT, event_key TEXT, comp_level TEXT, set_number INT,
      match_number INT, red_teams TEXT, blue_teams TEXT, red_score INT, blue_score INT, video_id TEXT, selected INT DEFAULT 0,
      keep_video INT DEFAULT 0, download_status TEXT CHECK (download_status IN
        ('no_video','pending','downloading','frames_done','kept','failed','skipped_budget')),
      frames_extracted INT DEFAULT 0, bytes_on_disk INT DEFAULT 0, quality_tier TEXT, tier_source TEXT, sharpness REAL,
      attempts INT DEFAULT 0, last_error TEXT, notes TEXT);
    CREATE INDEX matches_event ON matches(event_key);
    INSERT INTO events VALUES ('2026cur', 2026, 'Curie', 0, '2026-03-01', 'x', '[]', 1, 1.0);
    INSERT INTO events VALUES ('2010old', 2010, 'Old', 0, '2010-03-01', 'x', '[]', 1, 1.0);
    INSERT INTO matches VALUES ('2026cur_qm1', 2026, '2026cur', 'qm', 1, 1, '["frc111"]', '["frc222"]', 10, 20, 'abc', 1, 1, 'kept', 100, 5000, 'tier_a', 'resolution', 99.0, 2, 'boom', 'n');
    INSERT INTO matches VALUES ('2026cur_qm2', 2026, '2026cur', 'qm', 1, 2, '[]', '[]', 0, 0, NULL, 0, 0, 'no_video', 0, 0, NULL, NULL, NULL, 0, NULL, NULL);
    INSERT INTO matches VALUES ('2010old_qm1', 2010, '2010old', 'qm', 1, 1, '[]', '[]', 0, 0, 'zzz', 0, 0, 'kept', 0, 0, NULL, NULL, NULL, 0, NULL, NULL);
    INSERT INTO frames VALUES ('2026cur_qm1', 0, 0.0, 'Y:/frames/0.jpg', 50.0, 'x', 0.5);
    """)
    con.commit()
    con.close()


def test_trimmed_manifest_keeps_the_schedule_and_drops_this_computers_traces(build, tmp_path):
    src, dst = tmp_path / "manifest.db", tmp_path / "out" / "manifest.db"
    _full_manifest(src)
    assert build.trimmed_manifest(src, dst, [2026]) == {"events": 1, "matches": 2, "frames": 0}
    con = sqlite3.connect(dst)
    rows = {r[0]: r[1:] for r in con.execute(
        "SELECT match_key, download_status, selected, keep_video, bytes_on_disk, last_error, video_id, red_teams, red_score "
        "FROM matches")}
    assert rows["2026cur_qm1"] == ("pending", 0, 0, 0, None, "abc", '["frc111"]', 10)      # nothing is on this disk
    assert rows["2026cur_qm2"][0] == "no_video"
    assert con.execute("SELECT name FROM sqlite_master WHERE name = 'matches_event'").fetchone()
    assert not list(dst.parent.glob("*.tmp"))
    con.close()


def test_seed_plan_names_the_models_the_config_needs(build, tmp_path):
    data = tmp_path / "data"
    files = ["models/detector/vH2/best.pt", "models/detector/vA0/best.pt", "models/person/best.pt",
             "models/keypoints/v3b/best.pt", "models/ocr/v6/model.safetensors", "models/ocr/v6/tokenizer.json",
             "models/appearance/v2/best.pt", "models/roles/v2/model.txt", "models/roles/v2/classes.json",
             ".cache/easyocr/english_g2.pth", ".cache/web/three-r128.min.js", ".cache/web/fields/2026/model.glb",
             "models/detector/vOther/best.pt", "models/ocr/v5/model.safetensors", "videos/2026/x.mp4",
             ".cache/web/fields/2024/model.glb", ".cache/web/fields/2024/config.json"]
    for f in files:
        (data / f).parent.mkdir(parents=True, exist_ok=True)
        (data / f).write_bytes(b"x")
    cfg = SimpleNamespace(detection=SimpleNamespace(weights="vH2+vA0", person_model="person/best.pt"),
                          calibration=SimpleNamespace(keypoints="v3b"),
                          identity=SimpleNamespace(ocr_model="v6", appearance_model="v2"), roles=SimpleNamespace(model="v2"))
    rel = sorted(r for _, r in build.seed_plan(cfg, data))
    assert rel == sorted(files[:12])                      # not the other detector, the older reader, any video or a 2024 field
    (data / "models/keypoints/v3b/best.pt").unlink()
    with pytest.raises(SystemExit, match="v3b"):
        build.seed_plan(cfg, data)


def test_first_start_never_replaces_the_event_list_the_user_has(tmp_path):
    from app.seed import Seeder, pending

    root, data = tmp_path / "root", tmp_path / "data"
    (root / "seed" / "models").mkdir(parents=True)
    (root / "seed" / "manifest.db").write_bytes(b"new and larger")
    (root / "seed" / "models" / "m.pt").write_bytes(b"model")
    (data).mkdir()
    (data / "manifest.db").write_bytes(b"mine")                      # changed since: a download wrote to it
    assert [t.name for _, t, _ in pending(root, data)] == ["m.pt"]
    s = Seeder(root, data)
    s.start()
    s._thread.join(5)
    assert s.state()["done"] and (data / "models" / "m.pt").read_bytes() == b"model"
    assert (data / "manifest.db").read_bytes() == b"mine"


def test_launcher_installer_and_program_agree_on_names():
    launcher = (ROOT / "packaging" / "launcher.cs").read_text(encoding="utf-8")
    iss = (ROOT / "packaging" / "installer.iss").read_text(encoding="utf-8")
    config = (ROOT / "frctrack" / "config.py").read_text(encoding="utf-8")
    settings = (ROOT / "app" / "settings.py").read_text(encoding="utf-8")
    for var in ("FRCTRACK_DATA", "FRCTRACK_RUNS"):
        assert var in launcher and var in config
    assert "SCOUT_LAUNCHER_FILE" in launcher and "SCOUT_LAUNCHER_FILE" in settings
    assert "location.json" in launcher
    assert "location.json" in iss and "Crabbots Scout\\location.json" in iss
    mutex = launcher.split('new Mutex(true, "Local\\\\')[1].split('"')[0]
    assert f"AppMutex={mutex}" in iss                         # Setup waits for the program to be closed
    assert '"data"' in launcher and '{"data": "' in iss        # the one key both sides write and read
    assert "HF_HUB_OFFLINE" in launcher and "pythonw.exe" in launcher


SEASONS = """# survey notes
2024:
  typical_resolution: 720
  field: fields/2024.yaml
2025:
  typical_resolution: 720   # a comment
  auto_s: 15
  field: fields/2025.yaml
2026:
  typical_resolution: 720
  auto_s: 20
  overlay_masks: [[0.0, 0.0, 1.0, 0.235]]
  field: fields/2026.yaml
2010:
  typical_resolution: 240
"""


def test_packaged_seasons_are_the_two_supported_games(build):
    import yaml

    out = build.packaged_seasons(SEASONS)
    raw = yaml.safe_load(out)
    assert list(raw) == [2025, 2026] and raw[2026]["overlay_masks"] == [[0.0, 0.0, 1.0, 0.235]]
    assert raw[2025]["field"] == "fields/2025.yaml" and raw[2025]["auto_s"] == 15
    with pytest.raises(ValueError):
        build.packaged_seasons("2025:\n  field: fields/2025.yaml\n")
    real = yaml.safe_load(build.packaged_seasons((ROOT / "config" / "seasons.yaml").read_text(encoding="utf-8")))
    assert list(real) == [2025, 2026] and all(v["field"] for v in real.values())


def test_season_leaks_find_any_other_game_in_the_package(build, tmp_path):
    root = tmp_path / "pkg"
    (root / "config" / "fields").mkdir(parents=True)
    (root / "seed" / ".cache" / "web" / "fields" / "2026").mkdir(parents=True)
    (root / "config" / "seasons.yaml").write_text(build.packaged_seasons(SEASONS), encoding="utf-8")
    for y in (2025, 2026):
        (root / "config" / "fields" / f"{y}.yaml").write_text("x: 1")
    _full_manifest(root / "seed" / "manifest.db")                 # holds 2010 and 2026
    assert build.season_leaks(root) == ["seed/manifest.db: year 2010"]
    build.trimmed_manifest(root / "seed" / "manifest.db", root / "seed" / "m2.db", [2026])
    (root / "seed" / "manifest.db").unlink()
    (root / "seed" / "m2.db").rename(root / "seed" / "manifest.db")
    assert build.season_leaks(root) == [] and build.manifest_years(root / "seed" / "manifest.db") == [2026]
    (root / "config" / "fields" / "2024.yaml").write_text("x: 1")
    (root / "seed" / ".cache" / "web" / "fields" / "2024").mkdir()
    (root / "config" / "seasons.yaml").write_text(SEASONS, encoding="utf-8")
    bad = build.season_leaks(root)
    assert "config/fields/2024.yaml" in bad and "seed/.cache/web/fields/2024" in bad
    assert "config/seasons.yaml: 2024" in bad and "config/seasons.yaml: 2010" in bad
