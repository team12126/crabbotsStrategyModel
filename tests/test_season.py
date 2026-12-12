"""New games: the field file and the season entry written from a WPILib AprilTag layout."""
import json

import pytest
import yaml

from frctrack.calibration.field import load_field
from frctrack.config import load_seasons
from frctrack.season import add_season, field_dict, new_season, read_layout, season_block, validate_field

SEASONS = """\
# comment kept
2025:
  has_alliance_bumpers: true
  has_bumper_numbers: true
  typical_resolution: 720
  camera_style: broadcast_composite
  use: [detect_pretrain, detect, track, ocr]
  auto_s: 15
  teleop_s: 135
  overlay_timer_rois: [[0.25, 0.0, 0.5, 0.3], [0.25, 0.7, 0.5, 0.3]]
  overlay_masks: [[0.23, 0.0, 0.54, 0.16]]
  field: fields/2025.yaml
2026:
  has_alliance_bumpers: true
  has_bumper_numbers: true
  typical_resolution: 720
  camera_style: broadcast_composite
  use: [detect_pretrain, detect, track, ocr]
  auto_s: 20
  teleop_s: 140
  overlay_timer_rois: [[0.25, 0.0, 0.5, 0.3]]
  overlay_masks: [[0.0, 0.0, 1.0, 0.235]]
  field: fields/2026.yaml
2099:
  has_alliance_bumpers: true
  has_bumper_numbers: true
  typical_resolution: 480
  camera_style: wide_elevated
  use: [detect_pretrain]
"""


def layout(path, n=8, length=16.5, width=8.0):
    tags = []
    for i in range(n):
        tags.append({"ID": i + 1, "pose": {"translation": {"x": 1.0 + 2 * i, "y": 0.2 if i % 2 else 7.8, "z": 1.3},
                                           "rotation": {"quaternion": {"W": 1.0, "X": 0.0, "Y": 0.0, "Z": 0.0}}}})
    path.write_text(json.dumps({"tags": tags, "field": {"length": length, "width": width}}), encoding="utf-8")
    return path


@pytest.fixture()
def config(tmp_path):
    cfg = tmp_path / "config"
    (cfg / "fields").mkdir(parents=True)
    (cfg / "seasons.yaml").write_text(SEASONS, encoding="utf-8")
    (cfg / "fields" / "2026.yaml").write_text("length_m: 16.5\n", encoding="utf-8")
    return cfg


def test_layout_is_read(tmp_path):
    tags, length, width = read_layout(layout(tmp_path / "l.json"))
    assert sorted(tags) == list(range(1, 9)) and tags[1][:3] == [1.0, 7.8, 1.3] and tags[1][3] == 1.0
    assert (length, width) == (16.5, 8.0)


def test_the_newer_layout_format_is_read_too(tmp_path):
    older = layout(tmp_path / "old.json")
    raw = json.loads(older.read_text(encoding="utf-8"))
    newer = tmp_path / "new.json"
    newer.write_text(json.dumps({"name": "x", "field-tags": raw["tags"], "field-dimensions": raw["field"]}), encoding="utf-8")
    assert read_layout(newer) == read_layout(older)


def test_a_file_that_is_not_a_layout_is_refused(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"name": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="no AprilTag list"):
        read_layout(bad)


def test_new_season_writes_a_usable_field_and_entry(tmp_path, config):
    out = new_season(config, 2098, layout(tmp_path / "l.json"), game="TEST")
    assert out["problems"] == [] and out["tags"] == 8 and out["like"] == 2026      # the newest season with a field
    field = load_field(config, 2098, "fields/2098.yaml")
    assert field.length == 16.5 and field.width == 8.0 and len(field.apriltags) == 8
    assert set(field.landmarks) >= {"corner_x0_y0", "center_yW"} and field.keypoints_like == out["like"]
    assert field.in_zone([4.0, 4.0], "blue", "scoring") and not field.in_zone([4.0, 4.0], "red", "scoring")
    seasons = load_seasons(config / "seasons.yaml")
    assert seasons[2098].field == "fields/2098.yaml" and seasons[2098].auto_s == seasons[out["like"]].auto_s
    assert seasons[2098].overlay_masks == seasons[out["like"]].overlay_masks
    assert seasons[2025].field == "fields/2025.yaml"                    # the others are untouched
    assert (config / "seasons.yaml").read_text(encoding="utf-8").startswith("# comment kept")


def test_the_conventions_come_from_the_season_asked_for(tmp_path, config):
    new_season(config, 2098, layout(tmp_path / "l.json"), like=2025, auto_s=15, teleop_s=135)
    seasons = load_seasons(config / "seasons.yaml")
    assert seasons[2098].overlay_masks == seasons[2025].overlay_masks and seasons[2098].teleop_s == 135
    assert load_field(config, 2098, "fields/2098.yaml").keypoints_like == 2025


def test_an_existing_entry_is_replaced_not_duplicated(tmp_path, config):
    new_season(config, 2099, layout(tmp_path / "l.json"), like=2026)
    text = (config / "seasons.yaml").read_text(encoding="utf-8")
    assert text.count("\n2099:") == 1
    seasons = load_seasons(config / "seasons.yaml")
    assert seasons[2099].field == "fields/2099.yaml" and seasons[2099].typical_resolution == 720
    assert seasons[2026].field == "fields/2026.yaml"


def test_a_field_file_is_not_overwritten_unless_asked(tmp_path, config):
    new_season(config, 2098, layout(tmp_path / "l.json"))
    with pytest.raises(FileExistsError):
        new_season(config, 2098, layout(tmp_path / "l.json"))
    new_season(config, 2098, layout(tmp_path / "l.json", length=16.0), force=True)
    assert load_field(config, 2098, "fields/2098.yaml").length == 16.0


def test_a_layout_without_a_field_size_needs_one_given(tmp_path, config):
    p = layout(tmp_path / "l.json")
    raw = json.loads(p.read_text())
    del raw["field"]
    p.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        new_season(config, 2098, p)
    new_season(config, 2098, p, length=16.5, width=8.0)


def test_a_bad_field_is_reported():
    d = field_dict(2098, "X", {1: [1.0, 1.0, 1.3, 1, 0, 0, 0]}, 16.5, 8.0, "test")
    assert any("AprilTags" in p for p in validate_field(d))
    d = field_dict(2098, "X", {i: [1.0, 1.0, 1.3, 1, 0, 0, 0] for i in range(1, 9)}, 16.5, 8.0, "test")
    assert validate_field(d) == []
    d["apriltags"][3] = [40.0, 1.0, 1.3, 1, 0, 0, 0]
    d["apriltags"][4] = [1.0, 1.0, 1.3, 2, 0, 0, 0]
    d["length_m"] = 3.0
    found = " ".join(validate_field(d))
    assert "tag 3" in found and "unit quaternion" in found and "plausible" in found


def test_the_block_is_plain_yaml(tmp_path):
    block = season_block(2098, {"has_alliance_bumpers": True, "camera_style": "x", "overlay_masks": [[0.0, 0.1, 0.2, 0.3]]},
                         "fields/2098.yaml", like_year=2026)
    parsed = yaml.safe_load(block)[2098]
    assert parsed["overlay_masks"] == [[0.0, 0.1, 0.2, 0.3]] and parsed["field"] == "fields/2098.yaml"
    p = tmp_path / "s.yaml"
    p.write_text("2097:\n  a: 1\n", encoding="utf-8")
    add_season(p, 2098, block)
    assert sorted(yaml.safe_load(p.read_text())) == [2097, 2098]
