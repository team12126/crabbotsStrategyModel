import json

import numpy as np
import pandas as pd
import pytest

from frctrack.eval.paths import load_paths, report, score_samples


def write_gt(d, team, xy_of_frame, frames, state="visible"):
    d.mkdir(parents=True, exist_ok=True)
    kfs = [{"frame": f, "state": state, "field_xy": list(xy_of_frame(f)), "view": "main"} for f in frames]
    (d / f"{team}.json").write_text(json.dumps(
        {"team": str(team), "match_t0_frame": 0, "video": {"fps": 60.0}, "keyframes": kfs}))


def tracks(rows):
    """rows: (track_id, team, xy_of_frame); processed every 2nd source frame, as for 60 fps video."""
    out = [{"frame": f, "track_id": k, "team": team, "x_m": xy(f)[0], "y_m": xy(f)[1]}
           for f in range(0, 601, 2) for k, team, xy in rows]
    return pd.DataFrame(out).astype({"team": "Int64"})


def a(f):
    return (2.0 + f / 100.0, 2.0)


def b(f):
    return (10.0, 6.0)


def c(f):
    return (14.0, 2.0)


def test_right_wrong_unnamed_and_lost(tmp_path):
    for team, path in ((11, a), (22, b), (33, c)):
        write_gt(tmp_path, team, path, range(0, 600, 3))
    run = tracks([(0, 11, lambda f: (a(f)[0] + 0.2, a(f)[1])),     # right, 0.2 m off
                  (1, 99, b),                                       # wrong number
                  (2, pd.NA, lambda f: (c(f)[0] + 3.0, c(f)[1]))])  # too far: lost
    s = score_samples(load_paths(tmp_path), run)
    r = report(s)["visible"]
    assert r["tracked"] == pytest.approx(2 / 3, abs=0.01)
    assert r["right"] == pytest.approx(1 / 3, abs=0.01) and r["wrong"] == pytest.approx(1 / 3, abs=0.01)
    assert r["unnamed"] == 0.0
    assert s[s["team"] == 11]["error_m"].median() == pytest.approx(0.2, abs=1e-6)


def test_one_track_cannot_serve_two_robots(tmp_path):
    write_gt(tmp_path, 11, lambda f: (5.0, 4.0), range(0, 600, 15))
    write_gt(tmp_path, 22, lambda f: (5.5, 4.0), range(0, 600, 15))
    s = score_samples(load_paths(tmp_path), tracks([(0, pd.NA, lambda f: (5.1, 4.0))]))
    assert s[s["team"] == 11]["matched"].all() and not s[s["team"] == 22]["matched"].any()
    assert report(s)["visible"]["unnamed"] == pytest.approx(0.5)


def test_grid_ignores_annotation_density_and_unprocessed_time(tmp_path):
    write_gt(tmp_path, 11, a, range(0, 900))                       # every frame, past the run's end
    s = score_samples(load_paths(tmp_path), tracks([(0, 11, a)]))
    assert len(s) == 61                                            # 0 to 15 s, one sample per 0.25 s
    assert (~s["processed"]).sum() == report(s)["unprocessed_samples"] == 20
    assert np.nanmax(s["error_m"]) < 1e-9


def test_reported_positions_on_a_real_robot(tmp_path):
    from frctrack.eval.paths import reported_on_robot

    for team, path in ((11, a), (22, b)):
        write_gt(tmp_path, team, path, range(0, 600, 3))
    run = tracks([(0, 11, a),                                    # on a robot
                  (1, 22, lambda f: (1.0, 7.0)),                 # nowhere near one
                  (2, 33, lambda f: (float("nan"), 0.0))])       # no position
    on, reported, slot_times = reported_on_robot(load_paths(tmp_path), run, slots=2)
    assert reported == slot_times and on == reported // 2
    assert reported_on_robot(load_paths(tmp_path), run, slots=3)[0] == reported   # an unlabelled robot excuses one
