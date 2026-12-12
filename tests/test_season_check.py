import sqlite3

import pandas as pd

from frctrack.season_check import advice, final_scores, format_row, official_score, pick_matches, plausible, summary


def videos(data, year, events):
    for ev, keys in events.items():
        (data / "videos" / str(year) / ev).mkdir(parents=True)
        for k in keys:
            (data / "videos" / str(year) / ev / f"{k}.mp4").write_bytes(b"")


def test_matches_are_spread_over_the_events_and_qualifications_come_first(tmp_path):
    videos(tmp_path, 2030, {"2030aa": ["2030aa_f1m1", "2030aa_qm1", "2030aa_qm2", "2030aa_qm3"],
                            "2030bb": ["2030bb_qm10", "2030bb_qm11"], "2030cc": ["2030cc_sf1m1"]})
    got = pick_matches(tmp_path, 2030, 4)
    assert got[:3] == ["2030aa_qm2", "2030bb_qm11", "2030cc_sf1m1"]      # one per event first, the middle qualification
    assert len(got) == 4 and len(set(got)) == 4
    assert pick_matches(tmp_path, 2030, 99).count("2030aa_f1m1") == 0     # finals are kept out while qualifications remain
    assert pick_matches(tmp_path, 2031, 3) == []


def test_official_score_from_the_manifest(tmp_path):
    con = sqlite3.connect(tmp_path / "manifest.db")
    con.execute("create table matches (match_key text, red_score int, blue_score int)")
    con.executemany("insert into matches values (?, ?, ?)", [("a_qm1", 40, 55), ("a_qm2", None, None)])
    con.commit()
    con.close()
    assert official_score(tmp_path, "a_qm1") == (40, 55)
    assert official_score(tmp_path, "a_qm2") is None and official_score(tmp_path, "zz") is None
    assert official_score(tmp_path / "nowhere", "a_qm1") is None


def test_final_scores_are_the_last_change_point():
    df = pd.DataFrame({"match_time_s": [50.0, 1.0, 100.0], "red": [20, 0, 44], "blue": [31, 0, 31]})   # read_scores' shape
    assert final_scores(df) == {"red": 44, "blue": 31}
    assert final_scores(pd.DataFrame(columns=["match_time_s", "red", "blue"])) == {}


def test_the_advice_names_what_to_change():
    ok = {"match": "m1", "official": (1, 2), "clock": (1.0, 2.0), "stream": (1, 2), "plausible": True, "camera": "stored"}
    assert advice(2030, [ok], []) == []
    bad = [{"match": "m2", "official": (1, 2), "clock": None, "clock_problem": "only 0 teleop timer reads", "stream": None,
            "plausible": None, "camera": "none", "why": "the keypoint model has no classes for 2030"},
           {"match": "m3", "official": (1, 2), "clock": (1.0, 2.0), "stream": None, "plausible": None, "camera": "none",
            "why": "x"},
           {"match": "m4", "official": (1, 2), "clock": (1.0, 2.0), "stream": (30, 2), "plausible": False}]
    text = " | ".join(advice(2030, bad, ["field size 1 x 1 m is not a plausible FRC field"]))
    assert "overlay_timer_rois" in text and "no score counter read in 1 of 3" in text and "does not fit" in text
    assert "train-keypoints" in text and "field size" in text
    assert "no match of 2030 has a video" in advice(2030, [], [])[0]
    few = [ok, ok, ok, {**bad[0], "camera": "stored"}]
    assert "other graphics" in " ".join(advice(2030, few, [])) and "check `overlay_timer_rois`" not in " ".join(advice(2030, few, []))
    assert "check `overlay_timer_rois`" in " ".join(advice(2030, [bad[0], bad[0], ok], []))


def test_the_counter_is_expected_a_little_below_the_official_score():
    assert plausible((187, 203), (223, 229))            # a 2025 match: endgame and fouls come after the buzzer
    assert plausible((223, 229), (223, 229))
    assert not plausible((230, 203), (223, 229))        # above the official score: a misread
    assert not plausible((60, 203), (223, 229))         # far below it: a digit lost
    assert plausible((0, 0), (0, 0))


def test_the_report_lines_and_summary():
    rows = [{"match": "m1", "official": (1, 2), "clock": (3.0, 190.0), "stream": (1, 2), "plausible": True,
             "camera": "set up", "points": 9, "rms_px": 1.5},
            {"match": "m2", "official": None, "clock": None, "clock_problem": "x", "stream": None, "plausible": None,
             "camera": "none", "why": "no good"}]
    assert "ok" in format_row(rows[0]) and "camera set up (9 pts" in format_row(rows[0])
    assert "clock NOT READ" in format_row(rows[1]) and "NOT set up (no good)" in format_row(rows[1])
    assert summary(rows) == ("2 matches: clock read 1, score counter read 1, counter fits the official score 1/1, "
                             "camera ready 1/2")
