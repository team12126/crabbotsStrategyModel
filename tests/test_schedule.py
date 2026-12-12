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
