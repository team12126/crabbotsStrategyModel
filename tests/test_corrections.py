import numpy as np
import pandas as pd
import pytest

from frctrack.output import corrections

SCHEDULE = {"red": [1, 2, 3], "blue": [4, 5, 6]}


def tracks():
    t = np.repeat(np.arange(0.0, 10.0), 3)
    return pd.DataFrame({"match_time_s": t, "team": pd.array([1, 2, None] * 10, dtype="Int64"), "x_m": 1.0})


def test_swap_only_inside_the_time_given_and_undo(tmp_path):
    tracks().to_parquet(tmp_path / "tracks.parquet")
    corrections.add(tmp_path, SCHEDULE, 1, 2, 3.0, 5.0)
    out = corrections.apply(tracks(), corrections.load(tmp_path))
    team = out["team"].astype("Float64").to_numpy(float, na_value=np.nan).reshape(10, 3)
    assert team[2].tolist()[:2] == [1, 2] and team[3].tolist()[:2] == [2, 1]
    assert team[5].tolist()[:2] == [2, 1] and team[6].tolist()[:2] == [1, 2]
    assert np.isnan(team[:, 2]).all()                                   # unnamed robots stay unnamed
    assert (tmp_path / corrections.CSV).exists()
    assert pd.read_parquet(tmp_path / "tracks.parquet")["team"].iloc[9] == 1      # the tracker's file is untouched
    assert corrections.remove(tmp_path, 0) == []
    assert not (tmp_path / corrections.CSV).exists()
    assert corrections.apply(tracks(), []).equals(tracks())


def test_swaps_stack_in_order_and_open_end():
    two = [{"a": 1, "b": 2, "from_s": 0.0, "to_s": None}, {"a": 2, "b": 3, "from_s": 5.0, "to_s": None}]
    assert corrections.swapped([1, 1, np.nan], [1.0, 6.0, 6.0], two).tolist()[:2] == [2, 3]


@pytest.mark.parametrize("a,b,start,end", [(1, 1, None, None), (1, 4, None, None), (1, 9, None, None), (1, 2, 8.0, 3.0)])
def test_refuses_what_cannot_be_a_swap(tmp_path, a, b, start, end):
    with pytest.raises(ValueError):
        corrections.add(tmp_path, SCHEDULE, a, b, start, end)
    assert corrections.load(tmp_path) == []


def test_replay_labels_follow():
    rec = {"n": 6, "hz": 1.0, "robots": [{"teams": [[0, ""], [1, "1"]]}, {"teams": [[0, "2"], [4, "?"]]}]}
    out = corrections.apply_recording(rec, [{"a": 1, "b": 2, "from_s": 2.0, "to_s": 3.0}])
    assert out["robots"][0]["teams"] == [[0, ""], [1, "1"], [2, "2"], [4, "1"]]
    assert out["robots"][1]["teams"] == [[0, "2"], [2, "1"], [4, "?"]]
