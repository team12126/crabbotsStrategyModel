from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from frctrack.analytics import interactions, roles
from frctrack.calibration.field import load_field
from frctrack.config import AnalyticsConfig, RolesConfig, load_config

CONFIG = Path(__file__).resolve().parents[1] / "config"
HZ = 10.0
ACFG = AnalyticsConfig()
RCFG = load_config(Path(__file__).resolve().parents[1] / "config.yaml").roles


@pytest.fixture(scope="module")
def field():
    return load_field(CONFIG, 2026, "fields/2026.yaml")


def tracks_from_paths(paths: dict[int, tuple[str, np.ndarray]], hz: float = 30.0) -> pd.DataFrame:
    """paths: team -> (alliance, (T, 2) positions at `hz`)."""
    rows = []
    for k, (team, (alliance, p)) in enumerate(paths.items()):
        v = np.gradient(p, axis=0) * hz
        for i, (xy, vv) in enumerate(zip(p, v)):
            rows.append({"frame": i, "video_t_s": i / hz, "match_time_s": i / hz, "track_id": k, "team": team,
                         "alliance": alliance, "x_m": xy[0], "y_m": xy[1], "vx": vv[0], "vy": vv[1],
                         "identity_confidence": 1.0, "is_locked": True, "is_coasting": False})
    return pd.DataFrame(rows)


def line(a, b, n):
    return np.linspace(a, b, n)


def test_interaction_detected_with_contact_and_duration():
    n = 300                                   # 10 s at 30 Hz
    red = np.vstack([line([2, 4], [7.0, 4], 150), np.repeat([[7.0, 4]], 150, axis=0)])   # drives in, stops
    blue = np.repeat([[8.0, 4]], n, axis=0)                                               # parked opponent
    far = np.repeat([[14.0, 1.0]], n, axis=0)
    tl = interactions.resample(tracks_from_paths({1: ("red", red), 2: ("blue", blue), 3: ("blue", far)}), HZ)
    ev = interactions.proximity_events(tl, ACFG, same_alliance=False)
    assert len(ev) == 1
    e = ev.iloc[0]
    assert {e.team_a, e.team_b} == {1, 2} and e.likely_contact
    assert e.duration_s >= 5.0 and abs(e.mid_x - 7.5) < 0.2


def test_short_proximity_ignored_and_gaps_bridged():
    t = np.arange(300)
    # Pass-by: within 1.2 m for ~0.3 s only.
    red = np.column_stack([2 + t * 0.4, np.full(300, 4.0)])          # 12 m/s pass (unphysical but short)
    blue = np.repeat([[8.0, 4.8]], 300, axis=0)
    tl = interactions.resample(tracks_from_paths({1: ("red", red), 2: ("blue", blue)}), HZ)
    assert len(interactions.proximity_events(tl, ACFG, False)) == 0
    # Close for 3 s with a 0.2 s excursion in the middle: one event.
    d = np.full(300, 1.0)
    d[150:156] = 1.6
    red2 = np.column_stack([np.full(300, 8.0) - d, np.full(300, 4.0)])
    tl2 = interactions.resample(tracks_from_paths({1: ("red", red2), 2: ("blue", np.repeat([[8.0, 4.0]], 300, axis=0))}), HZ)
    ev = interactions.proximity_events(tl2, ACFG, False)
    assert len(ev) == 1 and ev.iloc[0].duration_s > 9


def test_same_alliance_is_traffic_not_interaction():
    a = np.repeat([[5.0, 4.0]], 100, axis=0)
    b = np.repeat([[5.8, 4.0]], 100, axis=0)
    tl = interactions.resample(tracks_from_paths({1: ("red", a), 2: ("red", b)}), HZ)
    assert len(interactions.proximity_events(tl, ACFG, False)) == 0
    assert len(interactions.proximity_events(tl, ACFG, True)) == 1


def test_fly_by_is_not_contact():
    n = 120
    red = np.column_stack([np.linspace(6, 10, n), np.full(n, 4.0)])     # 1 m/s steady
    blue = np.column_stack([np.linspace(10, 6, n), np.full(n, 4.9)])
    ev = interactions.proximity_events(interactions.resample(tracks_from_paths({1: ("red", red), 2: ("blue", blue)}), HZ), ACFG, False)
    assert len(ev) == 1 and not ev.iloc[0].likely_contact


def test_pair_matrix():
    ev = pd.DataFrame([{"team_a": 1, "team_b": 2, "alliance_a": "red", "alliance_b": "blue"},
                       {"team_a": 2, "team_b": 1, "alliance_a": "blue", "alliance_b": "red"}])
    m = interactions.pair_matrix(ev, [1], [2])
    assert m.loc[1, 2] == 2


def test_role_features_and_v1(field):
    n = 300                                   # 10 s
    t = np.arange(n) / 30.0
    # Red 1: cycles between the neutral zone (source) and its own alliance zone (scoring, x > 12.5).
    cyc = np.column_stack([11.0 + 3.5 * np.abs(np.sin(t * 0.9)), np.full(n, 2.0)])
    # Blue 2: chases red 3 deep in red's half (defense).
    prey = np.column_stack([np.linspace(13.0, 15.0, n), np.full(n, 6.0)])
    hunter = prey - np.column_stack([np.linspace(2.0, 0.6, n), np.zeros(n)])
    # Blue 4: parked.
    parked = np.repeat([[3.0, 1.0]], n, axis=0)
    tracks = tracks_from_paths({1: ("red", cyc), 3: ("red", prey), 2: ("blue", hunter), 4: ("blue", parked)})
    tl = interactions.resample(tracks, HZ)
    inter = interactions.proximity_events(tl, ACFG, False)
    f = roles.window_features(tl, field, inter, RCFG)
    f["role"] = roles.v1_predict(f, RCFG)
    by = f.groupby("team")
    assert by.get_group(2)["pursuit"].mean() > 0.8
    assert by.get_group(2)["opp_half_frac"].mean() > 0.9
    assert (by.get_group(4)["role"] == "idle").all()
    assert (by.get_group(2)["role"] == "defensive").mean() > 0.5
    assert (by.get_group(1)["role"] == "offensive").mean() > 0.5
    assert by.get_group(1)["zone_transitions"].max() >= 1
    s = roles.summarize(f).set_index("team")
    assert s.loc[4, "summary"] == "idle" and s.loc[2, "summary"] == "defensive"


def test_maxent_irl_prefers_visited_zone(field):
    from frctrack.analytics.irl import FEATURE_NAMES, Grid, maxent_irl

    grid = Grid(field, 1.0)
    phi = grid.features("red")
    # A red robot shuttling inside its own scoring zone (x > 12.5) vs one parked near the opponent hub.
    shuttle = [grid.state(np.array([13.5 + (i % 6) * 0.5, 2.0 + (i % 3)])) for i in range(30)]
    camper = [grid.state(np.array([4.6, 5.2])) for _ in range(30)]
    th_s = maxent_irl(grid, phi, [np.array(shuttle)])
    th_c = maxent_irl(grid, phi, [np.array(camper)])
    i_own = FEATURE_NAMES.index("own_scoring")
    assert th_s[i_own] > 0.5 and th_s[i_own] > th_c[i_own]
    # The inferred reward map ranks the visited cells highly.
    for th, path in ((th_s, shuttle), (th_c, camper)):
        r = phi @ th
        assert np.mean([np.mean(r < r[s]) for s in path]) > 0.75


def test_scoring_attribution_credits_robots_in_their_scoring_zone():
    from frctrack.analytics.interactions import Timeline
    from frctrack.analytics.scouting import attribute_scoring, mirror, points_per_team

    field = load_field(CONFIG, 2026, "fields/2026.yaml")
    t = np.arange(0, 10, 0.1)
    pos = np.full((len(t), 2, 2), np.nan)
    pos[:, 0] = [1.0, 4.0]          # red robot in the blue scoring zone (not its own): never credited
    pos[:, 1] = [2.0, 4.0]          # blue robot in the blue scoring zone (x < 4.02)
    tl = Timeline(t, np.arange(len(t)), [254, 1678], ["red", "blue"], pos, np.zeros((len(t), 2)))
    scores = pd.DataFrame({"match_time_s": [0.0, 3.0, 6.0], "red": [0, 5, 5], "blue": [0, 0, 7]})
    a = attribute_scoring(tl, scores, field)
    assert a[a.alliance == "blue"]["teams"].iloc[0] == [1678] and a[a.alliance == "red"]["teams"].iloc[0] == []
    assert points_per_team(a) == {1678: 7.0}
    m = mirror(np.array([[1.0, 2.0]]), "red", field)
    assert np.allclose(m, [[field.length - 1.0, field.width - 2.0]])


def test_cycles_and_defense():
    from frctrack.analytics.interactions import Timeline
    from frctrack.analytics.scouting import cycles

    field = load_field(CONFIG, 2026, "fields/2026.yaml")
    t = np.arange(0, 30, 0.1)
    x = np.where((t % 10) < 5, 2.0, 8.0)          # blue: scoring zone (x<4) for 5 s, neutral zone for 5 s
    pos = np.full((len(t), 2, 2), np.nan)
    pos[:, 0, 0], pos[:, 0, 1] = x, 4.0
    pos[:, 1] = [12.0, 1.0]                        # opponent far away ...
    pos[(t > 15) & (t < 19), 1] = [8.5, 4.0]       # ... except during the second trip out
    tl = Timeline(t, np.arange(len(t)), [1678, 254], ["blue", "red"], pos, np.zeros((len(t), 2)))
    c = cycles(tl, 0, field)
    assert len(c) == 2 and all(abs(x["duration"] - 5.0) < 0.2 for x in c)
    assert [x["defended"] for x in c] == [False, True]


def test_auto_routines_group_similar_paths():
    from frctrack.analytics.scouting import auto_routines

    a = [[1.0, 1.0], [3.0, 1.0], [5.0, 1.5]]
    b = [[1.0, 6.0], [3.0, 6.5], [5.0, 7.0]]
    r = auto_routines([a, [[1.1, 1.1], [3.0, 1.2], [5.1, 1.4]], b, a])
    assert [x["count"] for x in r] == [3, 1] and r[0]["share"] == 0.75 and len(r[0]["path"]) == 12
