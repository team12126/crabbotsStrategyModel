"""The app's own logic: movement summaries, what it accepts as a match, and how it serves video."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.library import HZ, MATCH_KEY, Library, auto_path, hotspots, label_of, match_order, moving, segments, trips
from app.server import byte_range, clean
from frctrack.calibration.field import load_field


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


def test_score_from_the_stream_counter_in_the_summary_and_rankings(tmp_path):
    field = load_field(Path(__file__).resolve().parents[1] / "config" / "fields", 2026, "2026.yaml")
    key = "2026test_qm1"
    run = tmp_path / key
    run.mkdir(parents=True)
    t = np.arange(0, 60, 0.1)
    pd.DataFrame({"frame": np.arange(len(t)), "match_time_s": t, "team": 111, "alliance": "red",
                  "x_m": 13.0 + np.sin(t), "y_m": 2.0, "pos_source": 0}).to_parquet(run / "tracks.parquet")
    (run / "run_meta.json").write_text(json.dumps({"space": "field", "schedule": {"red": [111, 2, 3], "blue": [4, 5, 6]},
                                                   "clock": {"auto_s": 20.0}}))
    lib = Library.__new__(Library)
    lib.runs, lib.fields, lib._cache, lib.auto_s = tmp_path, {2026: field}, {}, {2026: 20.0}
    assert lib.match_summary(key)["score"] is None                       # nothing read from the stream
    (run / "scores.csv").write_text("match_time_s,red,blue\n0,0,0\n8,10,0\n20,15,12\n40,35,12\n150,80,95\n")
    score = lib.match_summary(key)["score"]
    assert (score["red"], score["blue"]) == (80, 95) and score["auto"] == {"red": 15, "blue": 12}
    parts = {p["name"]: (p["red"], p["blue"]) for p in score["parts"]}
    assert parts["Auto"] == (15, 12) and parts["Shift 1"] == (20, 0) and parts["End game"] == (45, 83)
    assert sum(p["red"] for p in score["parts"]) == 80 and score["changes"]["blue"][-1] == 95
    lib.data = tmp_path                                                  # rankings and their spreadsheet
    ranks = lib.rankings(2026, "2026test")
    by = {r["team"]: r for r in ranks["teams"]}
    assert ranks["events"] == [{"key": "2026test", "matches": 1}] and len(by) == 6 and ranks["teams"][0]["team"] == 4
    assert (by[4]["points"], by[4]["auto"], by[4]["against"], by[4]["wins"], by[4]["won"]) == (95.0, 12.0, 80.0, 1, 1.0)
    assert (by[111]["points"], by[111]["losses"], by[111]["won"]) == (80.0, 1, 0.0)
    assert by[4]["distance_m"] is None and by[111]["distance_m"] > 0     # not followed: no figures made up
    sheet = lib.export_rankings(2026, "2026test").read_text().splitlines()
    assert sheet[0].startswith("team,matches,share_of_match_followed") and len(sheet) == 7
    auto = lib.movement(111, 2026, when="Auto")                          # one part of the match, one driver station
    later = lib.movement(111, 2026, when="Shift 1")
    assert auto["phases"][0] == "Auto" and auto["phases"][-1] == "End game" and later["matches"] == [key]
    assert np.isclose(np.sum(auto["heat"]), 20.0) and np.isclose(np.sum(later["heat"]), 25.0)
    assert lib.movement(111, 2026, station=1)["matches"] == [key] and lib.movement(111, 2026, station=2)["matches"] == []
    assert lib.movement(111, 2026, when="no such part")["when"] == ""


def test_own_video_start_time_and_path(tmp_path):
    from app.server import own_video, start_seconds

    assert start_seconds("") is None and start_seconds("  ") is None
    assert (start_seconds("65"), start_seconds("1:05"), start_seconds("12:00"), start_seconds("7.5")) == (65, 65, 720, 7.5)
    for bad in ("abc", "1:75", "-3", "1:2:3"):
        with pytest.raises(ValueError):
            start_seconds(bad)
    f = tmp_path / "my match.MOV"
    f.write_bytes(b"x")
    assert own_video(f' "{f}" ') == str(f)                    # pasted with quotes, as Windows copies a path
    (tmp_path / "notes.txt").write_text("x")
    for bad in ("", "match.mp4", str(tmp_path / "missing.mp4"), str(tmp_path / "notes.txt")):
        with pytest.raises(ValueError):
            own_video(bad)


def test_own_video_job_steps(tmp_path):
    from types import SimpleNamespace

    from app.jobs import Job, Jobs, failure_reason

    jobs = Jobs.__new__(Jobs)
    jobs.lib = SimpleNamespace(run_dir=lambda m: tmp_path / m, calibrated=lambda e: True)
    job = Job(1, "2026test_qm1", False, True, source="C:/x.mov", start_s=12.0)
    assert jobs._commands(job, "add")[0][1] == ["add-video", "--match", "2026test_qm1", "--video", "C:/x.mov"]
    camera = jobs._commands(job, "camera")[0][1]
    assert camera[camera.index("--t") + 1] == "65"            # well into the match that starts at 12 s
    track = jobs._commands(job, "track")[0][1]
    assert track[track.index("--match-start-s") + 1] == "12"
    assert "--match-start-s" not in jobs._commands(Job(2, "2026test_qm1", False, True), "track")[0][1]
    assert "enter when the match starts" in failure_reason("SystemExit: cannot read the match clock (x)", "track")
