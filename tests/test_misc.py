import numpy as np
import pandas as pd
import pytest

from frctrack.analytics.roles import teleop_points, validate_against_scores
from frctrack.identity.inherit_labels import match_candidate
from frctrack.identity.ocr import CRNN, H, W, candidate_loglik, preprocess
from frctrack.tracking.smoother import rts_smooth


def test_match_candidate():
    assert match_candidate("6665", [6665, 1234, 999]) == 6665
    assert match_candidate("6664", [6665, 1234, 999]) == 6665       # one edit, others far
    assert match_candidate("12", [1, 2, 3]) is None                   # ambiguous
    assert match_candidate("", [1, 2, 3]) is None
    assert match_candidate("254", [254, 2540, 1]) == 254
    assert match_candidate("2541", [254, 2540, 1]) is None            # one edit from both
    assert match_candidate("474991", [4991, 5740, 9022]) == 4991     # junk digits around the number


def test_rts_smoother_reduces_noise_and_respects_breaks():
    rng = np.random.default_rng(0)
    t = np.arange(150) / 30.0
    truth = np.column_stack([1 + 2 * t, np.full_like(t, 3.0)])
    z = truth + rng.normal(0, 0.1, truth.shape)
    z[60:75] = np.nan                                               # coast
    R = np.repeat(np.eye(2)[None] * 0.01, len(t), axis=0)
    s = rts_smooth(t, z, R, q_accel=4.0, max_speed=5.0)
    ok = np.isfinite(z[:, 0])
    assert np.sqrt(np.mean((s[ok, :2] - truth[ok]) ** 2)) < 0.08
    assert np.all(np.hypot(s[:, 2], s[:, 3]) <= 5.0 + 1e-6)
    # A break (track moved to another robot): no smoothing across it.
    z2 = z.copy()
    z2[100:] += [5.0, 0.0]
    br = np.zeros(len(t), bool)
    br[100] = True
    s2 = rts_smooth(t, z2, R, 4.0, 5.0, breaks=br)
    assert abs(s2[99, 0] - truth[99, 0]) < 0.3 and abs(s2[101, 0] - (truth[101, 0] + 5)) < 0.3


def test_crnn_shapes_and_candidate_scoring():
    net = CRNN().eval()
    x = np.stack([preprocess(np.zeros((20, 60, 3), np.uint8)) for _ in range(2)])
    assert x.shape == (2, 3, H, W)
    import torch

    lp = net(torch.from_numpy(x))
    assert lp.shape[1] == 2 and lp.shape[2] == 11
    ll = candidate_loglik(lp[:, :1], [254, 1678, 11000])
    assert ll.shape == (3,) and torch.isfinite(ll).all()


def test_teleop_points_and_validation():
    sb = {"red": {"totalTeleopPoints": 50}, "blue": {"teleopPoints": 20}}
    assert teleop_points(sb, "red") == 50 and teleop_points(sb, "blue") == 20
    assert teleop_points({"red": {"totalPoints": 30, "totalAutoPoints": 10}}, "red") == 20
    runs = []
    for i in range(4):
        w = pd.DataFrame({"alliance": ["red"] * 10 + ["blue"] * 10, "t0": np.arange(20.0), "t1": np.arange(20.0) + 5,
                          "role": ["offensive"] * (2 + 2 * i) + ["idle"] * (8 - 2 * i) + ["offensive"] * (8 - 2 * i) + ["idle"] * (2 + 2 * i)})
        runs.append((f"m{i}", w, {"score_breakdown": {"red": {"teleopPoints": 10 * (2 + 2 * i) + i},
                                                       "blue": {"teleopPoints": 10 * (8 - 2 * i) - i}}}))
    out = validate_against_scores(runs)
    assert out["n_alliances"] == 8 and out["spearman"] > 0.9


def test_recording_states_labels_and_positions():
    from frctrack.output import recording

    rows = []
    for f in range(20):                                   # 2 s at 10 fps, 6 slots
        for k in range(6):
            born = k != 5 or f >= 10                      # slot 5 appears after 1 s
            lost = k == 2 and f >= 15                     # slot 2 has no position for the last 0.5 s
            rows.append({"frame": f, "match_time_s": f / 10, "track_id": k, "alliance": "red" if k < 3 else "blue",
                         "x_m": 1.0 + k if born and not lost else np.nan, "y_m": 2.0 if born and not lost else np.nan,
                         "team": (100 + k) if born and (k != 0 or f >= 5) else pd.NA, "is_coasting": k == 1})
    t = pd.DataFrame(rows).astype({"team": "Int64"})
    meta = {"match_key": "2026test_qm1", "schedule": {"red": [100, 101, 102], "blue": [103, 104, 105]},
            "clock": {"auto_s": 20.0, "teleop_s": 140.0}}
    roles = pd.DataFrame([{"team": 100, "t0": 0.0, "t1": 1.9, "role": "offensive"}])
    match = {"alliances": {"red": {"score": 50}, "blue": {"score": 40}},
             "score_breakdown": {"red": {"totalAutoPoints": 10, "rp": 2}, "blue": {"autoPoints": 5}}}
    r = recording.build(t, meta, 16.5, 8.0, hz=10.0, match=match, roles=roles)
    rb = r["robots"]
    assert r["format"] == "frctrack-recording" and r["n"] == 20 and len(rb) == 6
    assert rb[0]["state"][0] == "1" and rb[1]["state"][0] == "2" and rb[5]["state"][:10] == "0" * 10
    assert rb[2]["x"][-1] == 300 and rb[5]["x"][0] == 600                    # cm; held before first seen
    assert rb[2]["state"][13] == "1" and rb[2]["state"][15:] == "3" * 5 and rb[2]["teams"][-1][1] == "102"     # lost, still named
    assert rb[0]["teams"][0] == [0, "?"] and rb[0]["teams"][-1][1] == "100" and rb[5]["teams"][0] == [0, ""]
    assert r["match"]["final"]["red"] == {"total": 50, "auto": 10, "teleop": None, "fouls": None, "rp": 2}
    assert r["match"]["final"]["blue"]["auto"] == 5 and r["roles"][0]["role"] == "offensive" and r["score"] is None
