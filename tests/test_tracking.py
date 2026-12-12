import numpy as np
import pandas as pd
import pytest

from frctrack.config import TrackingConfig
from frctrack.detection.infer import Detection
from frctrack.identity.tracklets import Tracklet, hide_unsure
from frctrack.tracking import kalman
from frctrack.tracking.tracker import Tracker

CFG = TrackingConfig()
R = np.eye(2) * 0.05 ** 2


def det(x, y, alliance="red", conf=0.9):
    d = Detection(np.array([x - 0.3, y - 0.6, x + 0.3, y]), conf, alliance, 1.0)
    d.z = np.array([x, y])
    return d


def measure(d):
    return d.z, R


def test_kalman_tracks_constant_velocity():
    x, P = kalman.init_state(np.array([0.0, 0.0]), R, 2.0)
    for k in range(1, 31):
        x, P = kalman.predict(x, P, 1 / 30, 4.0)
        x, P = kalman.update(x, P, np.array([k / 30 * 2.0, 0.0]), R)
    assert x[2] == pytest.approx(2.0, abs=0.1) and abs(x[3]) < 0.1


def test_update_clamps_speed():
    x, P = kalman.init_state(np.array([0.0, 0.0]), R, 2.0)
    x, P = kalman.predict(x, P, 0.1, 4.0)
    x, _ = kalman.update(x, P, np.array([3.0, 0.0]), R * 1e-6, max_speed=5.0)
    assert np.hypot(x[2], x[3]) <= 5.0 + 1e-9


def test_mahalanobis_grows_with_distance():
    x, P = kalman.init_state(np.array([0.0, 0.0]), R, 1.0)
    assert kalman.mahalanobis2(x, P, np.array([0.01, 0]), R) < kalman.mahalanobis2(x, P, np.array([1.0, 0]), R)


def test_births_are_capped_and_alliance_separated():
    tr = Tracker(CFG, "field")
    dets = [det(1, 1), det(3, 1), det(5, 1), det(7, 1), det(2, 5, "blue")]
    tracks = tr.step(0.0, dets, measure)
    red = [t for t in tracks if t.alliance == "red"]
    blue = [t for t in tracks if t.alliance == "blue"]
    assert all(t.born for t in red) and sum(t.born for t in blue) == 1
    assert len(tracks) == 6


def test_alliance_is_a_hard_constraint():
    tr = Tracker(CFG, "field")
    tr.step(0.0, [det(1, 1, "red")], measure)
    tracks = tr.step(1 / 30, [det(1, 1, "blue")], measure)
    red0 = tracks[0]
    assert red0.is_coasting and red0.det is None
    assert tracks[3].born and tracks[3].det is not None


def test_physical_gate_rejects_teleport_then_accepts_after_coasting():
    tr = Tracker(CFG, "field")
    others = [det(1, 7), det(14, 7)]
    tr.step(0.0, [det(1, 1), *others], measure)        # all three red slots born
    t = 0.0
    for _ in range(3):
        t += 1 / 30
        tr.step(t, others, measure)
    t += 1 / 30
    tracks = tr.step(t, [det(4, 1), *others], measure)   # 3 m in 0.13 s: impossible
    assert tracks[0].is_coasting and tracks[0].det is None
    tracks = tr.step(t + 0.7, [det(4, 1), *others], measure)  # plausible after 0.8 s of coasting
    assert not tracks[0].is_coasting and tracks[0].det is not None


def test_tracks_never_die_and_coast():
    tr = Tracker(CFG, "field")
    tr.step(0.0, [det(1, 1)], measure)
    for k in range(1, 300):
        tracks = tr.step(k / 30, [], measure)
    assert tracks[0].born and tracks[0].is_coasting
    assert np.isfinite(tracks[0].pos).all()


def test_no_projection_means_everyone_coasts():
    tr = Tracker(CFG, "field")
    tr.step(0.0, [det(1, 1)], measure)
    tracks = tr.step(1 / 30, [det(1, 1)], None)
    assert tracks[0].is_coasting


def test_static_filter_drops_structures_not_moving_robots():
    from frctrack.detection.infer import StaticFilter

    sf = StaticFilter(window_s=10.0, every_s=0.5)
    sign = Detection(np.array([100.0, 100, 160, 140]), 0.9, "blue", 1.0)
    out = []
    for k in range(300):                                     # 20 s at 15 fps
        t = k / 15
        robot = Detection(np.array([300 + 10 * t, 200, 360 + 10 * t, 240]), 0.9, "red", 1.0)
        out.append(sf(t, [sign, robot]))
    assert all(any(d.alliance == "red" for d in o) for o in out)          # moving robot always kept
    assert not any(any(d.alliance == "blue" for d in o) for o in out[-50:])   # static sign dropped


def test_temporal_tubes_fill_gaps_and_drop_flicker():
    from frctrack.detection.temporal import good_tubes, link

    frames = []
    for f in range(0, 90, 3):
        dets = []
        if f not in (30, 33, 36):                                    # detector misses 3 samples
            dets.append((0, 0.8, np.array([100.0 + f, 100, 150 + f, 150])))
        if f == 45:
            dets.append((1, 0.3, np.array([500.0, 500, 520, 520])))   # one-off false positive
        frames.append((f, dets))
    tubes = good_tubes(link(frames, max_gap=30), fps=30.0)
    assert len(tubes) == 1 and tubes[0].label == 0
    b = tubes[0].box_at(33)
    assert b is not None and abs(b[0] - 133) < 1e-6                   # interpolated across the gap


def test_follower_finds_the_robot_again_and_yields_to_detections():
    import cv2

    from frctrack.detection.infer import Detection
    from frctrack.tracking.follow import Follower

    rng = np.random.default_rng(0)
    bg = rng.integers(60, 90, (360, 640, 3), dtype=np.uint8)
    robot = cv2.GaussianBlur(rng.integers(0, 255, (40, 60, 3), dtype=np.uint8), (7, 7), 0)    # textured, smooth

    def frame(x, y):
        im = bg.copy()
        im[y:y + 40, x:x + 60] = robot
        return im

    f = Follower(max_s=2.0)
    f.remember(0, frame(100, 200), Detection(np.array([100, 200, 160, 240.0]), 0.9, "red", 1.0), 0.0)
    d = f.follow(0, frame(108, 203), 0.1, [], "red")
    assert d is not None and d.followed and np.allclose(d.xyxy, [108, 203, 168, 243], atol=2)
    assert f.follow(0, frame(112, 205), 0.2, [np.array([112, 205, 172, 245.0])], "red") is None   # taken
    assert f.follow(0, frame(112, 205), 5.0, [], "red") is None                                  # too old
    blank = cv2.GaussianBlur(bg, (31, 31), 0)
    assert f.follow(0, blank, 0.3, [], "red") is None                                             # gone


def test_fill_gaps_interpolates_same_robot_and_holds_otherwise():
    import pandas as pd

    from frctrack.tracking.smoother import fill_gaps

    t = np.arange(0, 3.0, 0.5)
    rows = []
    for k, (xs, coast, teams) in enumerate([
            ([0, 9, 9, 9, 2, 2], [0, 1, 1, 1, 0, 0], [5, 5, 5, 5, 5, 5]),     # same team, reachable: interpolate
            ([0, 9, 9, 9, 2, 2], [0, 1, 1, 1, 0, 0], [5, 5, 5, 5, 6, 6]),     # team changes: hold
            ([0, 9, 9, 9, 9, 9], [0, 1, 1, 1, 1, 1], [5] * 6)]):               # never seen again: hold
        for i in range(len(t)):
            rows.append({"frame": i, "track_id": k, "match_time_s": t[i], "x_m": float(xs[i]), "y_m": 0.0,
                         "vx": 0.0, "vy": 0.0, "is_coasting": bool(coast[i]), "team": teams[i]})
    df = fill_gaps(pd.DataFrame(rows).astype({"team": "Int64"}), max_speed=5.0)
    x = {k: g.sort_values("frame")["x_m"].round(3).tolist() for k, g in df.groupby("track_id")}
    src = {k: g.sort_values("frame")["pos_source"].tolist() for k, g in df.groupby("track_id")}
    assert x[0] == [0, 0.5, 1.0, 1.5, 2, 2] and src[0] == [0, 1, 1, 1, 0, 0]
    assert x[1] == [0, 0, 0, 0, 2, 2] and src[1] == [0, 2, 2, 2, 0, 0]
    assert x[2] == [0] * 6 and src[2] == [0, 2, 2, 2, 2, 2]


def test_fill_gaps_stops_guessing_after_a_while():
    import pandas as pd

    from frctrack.tracking.smoother import fill_gaps

    t = np.arange(0, 3.0, 0.5)
    rows = []
    for k, (xs, coast) in enumerate([([0, 9, 9, 9, 2, 2], [0, 1, 1, 1, 0, 0]),      # seen again after 2 s
                                     ([0, 9, 9, 9, 9, 9], [0, 1, 1, 1, 1, 1])]):    # never seen again
        for i in range(len(t)):
            rows.append({"frame": i, "track_id": k, "match_time_s": t[i], "x_m": float(xs[i]), "y_m": 0.0,
                         "vx": 0.0, "vy": 0.0, "is_coasting": bool(coast[i]), "team": 5})
    table = pd.DataFrame(rows).astype({"team": "Int64"})
    short = fill_gaps(table.copy(), 5.0, max_interp_s=1.0, max_hold_s=0.5)          # the gap is too long to bridge
    x = {k: g.sort_values("frame")["x_m"].fillna(-1).tolist() for k, g in short.groupby("track_id")}
    assert x[0] == [0, 0, -1, -1, 2, 2] and x[1] == [0, 0, -1, -1, -1, -1]
    long = fill_gaps(table.copy(), 5.0, max_interp_s=3.0, max_hold_s=0.5)
    assert long[long["track_id"] == 0].sort_values("frame")["x_m"].tolist() == [0, 0.5, 1.0, 1.5, 2, 2]
    again = fill_gaps(short.copy(), 5.0, max_interp_s=3.0, max_hold_s=0.5)           # re-solving identities refills
    assert again[again["track_id"] == 0].sort_values("frame")["x_m"].tolist() == [0, 0.5, 1.0, 1.5, 2, 2]


def test_fill_gaps_bridges_from_a_short_unnamed_end_of_a_robots_own_track():
    import pandas as pd

    from frctrack.tracking.smoother import fill_gaps

    t = np.arange(0, 4.0, 0.5)
    seen = [1, 1, 0, 0, 0, 1, 1, 1]
    teams = [[5, None, None, None, None, 5, 5, 5],          # named, then an unnamed detection, then gone
             [None, None, None, None, None, 5, 5, 5],       # no name before the gap at all
             [6, None, None, None, None, 5, 5, 5]]          # another name before the gap
    rows = [{"frame": i, "track_id": k, "match_time_s": t[i], "x_m": i * 0.5, "y_m": 0.0 if seen[i] else 9.0,
             "vx": 0.0, "vy": 0.0, "is_coasting": not seen[i], "team": team[i]}
            for k, team in enumerate(teams) for i in range(len(t))]
    table = pd.DataFrame(rows).astype({"team": "Int64"})
    off = fill_gaps(table.copy(), 5.0, max_hold_s=0.5)
    assert off[off["track_id"] == 0].sort_values("frame")["pos_source"].tolist() == [0, 0, 2, 2, 2, 0, 0, 0]
    on = fill_gaps(table.copy(), 5.0, max_hold_s=0.5, name_held_s=0.0, name_near_s=3.0)
    by = {k: g.sort_values("frame") for k, g in on.groupby("track_id")}
    assert by[0]["pos_source"].tolist() == [0, 0, 1, 1, 1, 0, 0, 0]
    assert by[0]["y_m"].tolist() == [0.0] * 8
    assert by[0]["team"].fillna(-1).tolist() == [5, -1, 5, 5, 5, 5, 5, 5]
    assert by[1]["pos_source"].tolist() == by[2]["pos_source"].tolist() == [0, 0, 2, 2, 2, 0, 0, 0]


def test_faint_detections_carry_a_chosen_path_on_but_never_start_one():
    from frctrack.config import OfflineConfig
    from frctrack.tracking.offline import Obs, plan_match

    def obs(r, x, y, conf):
        return Obs(r, r / 30.0, np.array([x, y]), det(x, y, conf=conf))

    # one robot, surely seen for a second, faintly for a second, surely again; and something only ever faint
    frames = [[obs(r, 2.0 + 0.03 * r, 2.0, 0.1 if 30 <= r < 60 else 0.8), obs(r, 12.0, 6.0, 0.1)] for r in range(90)]
    times = [r / 30.0 for r in range(90)]
    plan = plan_match({"red": frames, "blue": [[] for _ in times]}, times, 30.0, OfflineConfig(plan_conf=0.2))
    assert all(len(here) == 1 for here in plan)
    assert all(abs(o.z[1] - 2.0) < 1e-9 for here in plan for o, _ in here.values())


def test_look_alike_robots_keep_numbers_only_where_a_bumper_was_read():
    read = Tracklet(0, "red", 0, 1, np.zeros(3), agreement=0.8)
    read.reads = [(0, np.zeros(3))]
    unread = Tracklet(1, "red", 0, 1, np.zeros(3), agreement=0.8)
    clear = Tracklet(3, "blue", 0, 1, np.zeros(3))
    df = pd.DataFrame({"frame": [0, 1, 0, 0], "track_id": [0, 0, 1, 3], "alliance": ["red", "red", "red", "blue"],
                       "tracklet": [0, 0, 1, 2], "pos_source": [0, 1, 0, 0], "team": pd.array([1, 1, 2, 4], dtype="Int64"),
                       "identity_confidence": 1.0, "is_locked": True, "x_m": [1.0, 2.0, 3.0, 4.0]})
    before = df["x_m"].tolist()
    hidden = hide_unsure(df, [read, unread, clear], 0.95)
    assert hidden["team"].tolist() == [1, 2]                 # filled in, and never read
    assert df["team"].fillna(-1).tolist() == [1, -1, -1, 4]
    assert df["x_m"].tolist() == before
