"""The six teams of a match: from the event list, or from what the user said about a video of their own."""
import json

import pytest

from frctrack.identity.schedule import get_schedule, own_record


def _record(tmp_path, key, **fields):
    folder = tmp_path / "app" / "own"
    folder.mkdir(parents=True)
    (folder / f"{key}.json").write_text(json.dumps({"name": "x", **fields}))


def test_a_video_with_six_teams_given_is_scheduled_like_any_match(tmp_path):
    _record(tmp_path, "2026uabc123_qm1", red=[254, 1114, 118], blue=[971, 148, 1678])
    s = get_schedule("2026uabc123_qm1", None, None, tmp_path)
    assert (s.red, s.blue) == ((254, 1114, 118), (971, 148, 1678))
    assert own_record(tmp_path, "2026uabc123_qm1")["name"] == "x"


def test_a_video_without_teams_has_none_made_up(tmp_path):
    _record(tmp_path, "2026uabc123_qm1", red=[], blue=[])
    with pytest.raises(KeyError):
        get_schedule("2026uabc123_qm1", None, None, tmp_path)


def test_a_broken_record_is_no_record(tmp_path):
    folder = tmp_path / "app" / "own"
    folder.mkdir(parents=True)
    (folder / "2026uabc123_qm1.json").write_text("{not json")
    assert own_record(tmp_path, "2026uabc123_qm1") is None
    assert own_record(tmp_path, "2026nothing_qm1") is None


def _without_a_blue_alliance_key(monkeypatch, tmp_path):
    """A machine that has never had a key, with its data in tmp_path; returns the configuration."""
    from pathlib import Path

    from frctrack import env
    from frctrack.config import load_config

    monkeypatch.delenv("TBA_API_KEY", raising=False)
    monkeypatch.setattr(env, "_user_env", lambda name: None)
    monkeypatch.setenv("FRCTRACK_DATA", str(tmp_path))
    return load_config(Path(__file__).resolve().parents[1] / "config.yaml")


def test_an_uploaded_video_needs_no_blue_alliance_key(tmp_path, monkeypatch):
    """Tracking your own video never asks for a key: the teams are yours, and the match is not on The Blue Alliance."""
    from frctrack import __main__ as cli

    cfg = _without_a_blue_alliance_key(monkeypatch, tmp_path)
    _record(tmp_path, "2026uabc123_qm1", red=[254, 1114, 118], blue=[971, 148, 1678])
    s = get_schedule("2026uabc123_qm1", None, cli._LazyTba(cfg), tmp_path)
    assert s.red == (254, 1114, 118)
    assert cli._match_json(cfg, "2026uabc123_qm1") is None          # no stop, no key asked for


def test_a_match_without_a_key_stops_only_when_it_must_look_the_match_up(tmp_path, monkeypatch):
    from frctrack import __main__ as cli

    cfg = _without_a_blue_alliance_key(monkeypatch, tmp_path)
    assert cli._match_json(cfg, "2026nothing_qm1") is None          # a replay without the official score, not a crash
    with pytest.raises(SystemExit, match="TBA_API_KEY"):
        cli._LazyTba(cfg).get("/match/2026nothing_qm1/simple")
