"""The app's own logic: movement summaries, what it accepts as a match, and how it serves video."""
import numpy as np
import pytest

from app.library import HZ, MATCH_KEY, auto_path, hotspots, label_of, match_order, moving, segments, trips
from app.server import byte_range, clean


def test_labels_and_keys():
    assert label_of("2026cur_qm8") == "Qual 8"
    assert label_of("2026arc_f1m2") == "Final 1-2"
    assert MATCH_KEY.fullmatch("2025cmptx_sf11m1")
    for bad in ("../..", "2026cur_qm8/..", "2026cur", "2026cur_qm8 --out x"):
        assert not MATCH_KEY.fullmatch(bad)


def test_segments_split_at_holes_and_jumps():
    t = np.array([0, 0.2, 0.4, 3.0, 3.2, 3.4])
    xy = np.array([[0, 0], [0.1, 0], [0.2, 0], [0.3, 0], [0.4, 0], [9, 0]], float)
    assert [(s.start, s.stop) for s in segments(t, xy)] == [(0, 3), (3, 5)]


def test_one_drive_between_two_favourite_spots():
    t = np.arange(150) / HZ                                   # 10 s standing, 10 s driving 10 m, 10 s standing
    x = np.r_[np.full(50, 1.0), np.linspace(1, 11, 50), np.full(50, 11.0)]
    xy = np.c_[x, np.full(150, 4.0)]
    go = moving(t, xy)
    drives = trips(xy, go)
    assert len(drives) == 1 and drives[0][-1, 0] - drives[0][0, 0] > 8
    spots = hotspots(xy[~go], 16.5, 8.0)
    assert sorted(round(s["x"]) for s in spots) == [1, 11]
    assert hotspots(np.zeros((0, 2)), 16.5, 8.0) == []


def test_video_ranges():
    assert byte_range(None, 100) is None
    assert byte_range("bytes=10-19", 100) == (10, 19)
    assert byte_range("bytes=90-", 100) == (90, 99)
    assert byte_range("bytes=-5", 100) == (95, 99)
    with pytest.raises(ValueError):
        byte_range("bytes=200-", 100)


def test_numbers_browsers_refuse_become_null():
    assert clean({"a": float("nan"), "b": [1.5, float("inf")]}) == {"a": None, "b": [1.5, None]}


def test_autonomous_path_and_its_time_marks():
    t = np.arange(150) / HZ                                   # drives 6 m in 6 s, then stays
    xy = np.c_[np.clip(2 + t, 2, 8), np.full(150, 3.0)]
    a = auto_path(t, xy, 20.0)
    assert a["start"] == [2.0, 3.0] and 5.0 < a["distance_m"] < 6.5 and a["seen_s"] == 20.0
    assert [m["s"] for m in a["marks"]] == [5, 10, 15, 20] and a["marks"][0]["x"] == 7.0
    assert len(a["parts"]) == 1
    holed = auto_path(t[(t < 8) | (t > 12)], xy[(t < 8) | (t > 12)], 20.0)
    assert len(holed["parts"]) == 2                           # a gap is not drawn across
    assert auto_path(t[t > 6], xy[t > 6], 20.0)["start"] is None
    assert auto_path(t[:5], xy[:5], 20.0)["parts"] == []


def test_matches_sort_in_playing_order():
    keys = ["2026cur_sf1m1", "2026cur_qm10", "2026cur_qm9", "2026arc_f1m2"]
    assert sorted(keys, key=match_order) == ["2026arc_f1m2", "2026cur_qm9", "2026cur_qm10", "2026cur_sf1m1"]
