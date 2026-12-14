"""New games: the field file and the season entry written from a WPILib AprilTag layout."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from frctrack.calibration.field import load_field
from frctrack.config import load_seasons
from frctrack.season import (add_season, field_dict, new_season, read_layout, season_block, structures_from_tags,
                             validate_field)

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


FIELDS = Path(__file__).resolve().parents[1] / "config" / "fields"


def _tag(x, y, yaw, z=1.2):
    return [x, y, z, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def test_structures_from_tags_match_the_hand_made_outlines_of_2025_and_2026():
    """The reef (2025) and the hub (2026) were drawn by hand from the manual; the tag poses give the same corners."""
    for year, prefix in ((2025, "reef"), (2026, "hub")):
        d = yaml.safe_load((FIELDS / f"{year}.yaml").read_text(encoding="utf-8"))
        found = structures_from_tags({int(k): v for k, v in d["apriltags"].items()})
        by_hand = [np.array(v) for k, v in d["obstacles"].items() if k.startswith(prefix)]
        assert len(found) == len(by_hand) == 2
        for outline in by_hand:
            best = min(found, key=lambda c: np.linalg.norm(c.mean(axis=0) - outline.mean(axis=0)))
            assert len(best) == len(outline)
            assert all(np.linalg.norm(best - p, axis=1).min() < 0.02 for p in outline)


def test_a_closed_ring_of_tags_is_a_structure_and_loose_wall_tags_are_not():
    ring = {i: _tag(5 + 0.7 * math.cos(a), 4 + 0.7 * math.sin(a), a) for i, a in
            enumerate(math.radians(30 + 60 * k) for k in range(6))}
    wall = {10: _tag(0.0, 2.0, 0.0), 11: _tag(0.0, 3.5, 0.0), 12: _tag(0.0, 5.0, 0.0)}
    (hexagon,) = structures_from_tags({**ring, **wall})
    assert len(hexagon) == 6
    assert np.allclose(np.linalg.norm(hexagon - [5, 4], axis=1), 0.7 / math.cos(math.radians(30)), atol=1e-3)
    assert structures_from_tags(wall) == []                      # one side only: not enclosed


def test_new_season_writes_the_structures_it_finds(config, tmp_path):
    tags = [{"ID": i + 1, "pose": {"translation": {"x": 5 + 0.7 * math.cos(a), "y": 4 + 0.7 * math.sin(a), "z": 1.0},
                                   "rotation": {"quaternion": {"W": math.cos(a / 2), "X": 0.0, "Y": 0.0, "Z": math.sin(a / 2)}}}}
            for i, a in enumerate(math.radians(30 + 60 * k) for k in range(6))]
    lay = tmp_path / "ring.json"
    lay.write_text(json.dumps({"field-tags": tags, "field-dimensions": {"length": 16.5, "width": 8.0}}), encoding="utf-8")
    out = new_season(config, 2027, lay, game="RING")
    d = yaml.safe_load((config / "fields" / "2027.yaml").read_text(encoding="utf-8"))
    assert out["structures"] == 1 and list(d["obstacles"]) == ["structure_blue1"]
    assert len(d["obstacles"]["structure_blue1"]) == 6
    assert {f"structure_blue1_v{k}" for k in range(1, 7)} <= set(d["landmarks"])
