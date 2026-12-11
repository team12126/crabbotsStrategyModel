import numpy as np
import pandas as pd

from frctrack.config import OfflineConfig, TrackingConfig
from frctrack.detection.infer import Detection
from frctrack.detection.people import Person, PersonFilter, on_a_person
from frctrack.tracking import stitch
from frctrack.tracking.offline import Obs, PlannedTracker, distinct, plan_match

P = OfflineConfig()
FPS = 30.0


def obs(r, x, y, conf=0.9, look=None):
    box = np.array([40 * x - 12, 40 * y - 24, 40 * x + 12, 40 * y], float)       # 40 px a metre
    return Obs(r, r / FPS, np.array([x, y], float), Detection(box, conf, "red", 1.0), look)


def match_of(*robots, frames):
    """Per frame, the detections the given robots produce; a robot is a function r -> (x, y, conf) or None."""
    out = []
    for r in range(frames):
        here = []
        for k, robot in enumerate(robots):
            p = robot(r)
            if p is not None:
                look = np.eye(8)[k] if r % 3 == 0 else None
                here.append(obs(r, p[0], p[1], p[2], look))
        out.append(here)
    return out


def plan_for(seen):
    times = [r / FPS for r in range(len(seen))]
    return plan_match({"red": seen, "blue": [[] for _ in seen]}, times, FPS, P)


def followed_by(plan, robot, frames):
    """The slot holding the robot's detection on each frame it was detected (None when no path took it)."""
    out = []
    for r in range(frames):
        p = robot(r)
        if p is None:
            continue
        out.append(next((slot for slot, (o, _) in plan[r].items() if np.allclose(o.z, p[:2])), None))
    return out


def test_second_box_on_a_robot_is_dropped():
    a, b = obs(0, 5.0, 4.0, 0.9), obs(0, 5.1, 4.0, 0.4)
    far = obs(0, 8.0, 4.0, 0.5)
    assert distinct([b, far, a], P) == [a, far]


def test_three_robots_keep_their_paths_through_a_crossing_and_a_gap():
    n = 600
    a = lambda r: (2 + 6 * r / n, 3.0, 0.9)                           # noqa: E731
    b = lambda r: (8 - 6 * r / n, 3.05, 0.9)                          # noqa: E731 - drives through a
    c = lambda r: None if 200 <= r < 260 else (11.0, 6.0, 0.9)        # noqa: E731 - hidden for 2 s
    scenery = lambda r: (14.0, 7.0, 0.15)                             # noqa: E731 - a weak box that never moves
    plan = plan_for(match_of(a, b, c, scenery, frames=n))
    slots = []
    for robot in (a, b, c):
        held = followed_by(plan, robot, n)
        found = [s for s in held if s is not None]
        assert len(found) >= 0.9 * len(held)
        slots.append(max(set(found), key=found.count))
        assert found.count(slots[-1]) >= 0.95 * len(found)            # one path, not swapped at the crossing
    assert sorted(slots) == [0, 1, 2]
    assert not any(o.z[0] == 14.0 for here in plan for o, _ in here.values())


def test_the_gap_is_marked_so_the_team_is_decided_afresh():
    robot = lambda r: None if 100 <= r < 160 else (3.0 + r / 300, 3.0, 0.9)      # noqa: E731
    plan = plan_for(match_of(robot, frames=300))
    assert [r for r in range(300) if any(broke for _, broke in plan[r].values())] == [160]


def test_planned_tracker_plays_the_paths_back():
    robot = lambda r: None if r == 5 else (3.0 + r / 30, 3.0, 0.9)                # noqa: E731
    plan = plan_for(match_of(robot, frames=12))
    tracker = PlannedTracker(TrackingConfig(), plan)
    for r in range(12):
        tracks = tracker.step(r / FPS, [], None)
        held = [t for t in tracks if t.det is not None]
        assert len(held) == (0 if r == 5 else 1)
    assert tracks[0].born and tracks[0].vel[0] > 0.5


def test_a_weak_box_on_a_head_is_dropped_but_not_a_robot_behind_a_person():
    mask = np.zeros((100, 100), np.uint8)
    mask[10:90, 40:60] = 1                                            # a person, rows 10-90
    person = Person(mask, 10.0, 90.0)
    box = lambda x1, y1, x2, y2, conf: Detection(np.array([x1, y1, x2, y2], float), conf, "red", 1.0)   # noqa: E731
    head = box(40, 10, 60, 30, 0.3)
    sure = box(40, 10, 60, 30, 0.8)                                   # too sure to throw away
    waist = box(40, 55, 60, 75, 0.3)                                  # all person, but where a robot behind shows
    beside = box(20, 15, 70, 35, 0.3)                                 # mostly not person
    assert on_a_person(head.xyxy, [person], 0.75, 0.45) and not on_a_person(waist.xyxy, [person], 0.75, 0.45)
    f = object.__new__(PersonFilter)
    f.max_share, f.max_conf, f.upper, f.every_n, f._people, f._age = 0.75, 0.5, 0.45, 5, None, 0
    f.find = lambda image: [person]
    assert f(np.zeros((100, 100, 3), np.uint8), [head, sure, waist, beside]) == [sure, waist, beside]


def swapped_paths(n=100):
    """Two red robots, side by side at y = 2 and y = 6, whose paths trade places half way; the first loses its name."""
    t = np.arange(n) / FPS
    matched = np.zeros((n, 6), bool)
    matched[:, :2] = True
    z = np.full((n, 6, 2), np.nan)
    team = np.full((n, 6), -1)
    tracklet = np.full((n, 6), -1)
    half = n // 2
    z[:half, 0], z[half:, 0] = (2.0, 2.0), (2.0, 6.0)
    z[:half, 1], z[half:, 1] = (2.0, 6.0), (2.0, 2.0)
    team[:half, 0], team[half:, 0] = 0, 1
    team[:half, 1] = 1                                                # the other half of path 1 stays unnamed
    tracklet[:half, 0], tracklet[half:, 0], tracklet[:half, 1], tracklet[half:, 1] = 0, 1, 2, 3
    return matched, team, tracklet, z, t


def test_each_track_follows_one_robot_after_a_handover():
    matched, team, tracklet, z, t = swapped_paths()
    source = stitch.sources(matched, team, tracklet, z, t, max_speed=5.0)
    held = stitch.move(z, source, np.nan)
    assert np.allclose(held[:, 0], (2.0, 2.0)) and np.allclose(held[:, 1], (2.0, 6.0))     # unnamed one included
    assert (source[:, 2:] == -1).all()
    assert list(np.flatnonzero(stitch.switched(source)[:, 0])) == [50]
    names = stitch.names_between(stitch.move(team, source, -1), source)
    assert set(names[:50, 0]) == {0} and set(names[50:, 0]) == {-1}


def test_the_table_is_rearranged_with_the_paths():
    matched, team, tracklet, z, t = swapped_paths()
    source = stitch.sources(matched, team, tracklet, z, t, max_speed=5.0)
    F = len(t)
    rows = pd.DataFrame({"frame": np.repeat(np.arange(F), 6), "track_id": np.tile(np.arange(6), F),
                         "alliance": np.tile(["red"] * 3 + ["blue"] * 3, F), "born": True,
                         "is_coasting": ~matched.ravel()})
    for column, axis in (("x_f", 0), ("y_f", 1), ("vx_f", 0), ("vy_f", 1)):
        rows[column] = z[:, :, axis].ravel()
    for column in ("box_x1", "box_y1", "box_x2", "box_y2", "box_conf", "bumper_x1", "bumper_y1", "bumper_x2",
                   "bumper_y2"):
        rows[column] = z[:, :, 1].ravel()
    out = stitch.regroup(rows, source)
    first = out[out["track_id"] == 0]
    assert (first["y_f"] == 2.0).all() and (first["box_y1"] == 2.0).all() and not first["is_coasting"].any()
    assert list(out["track_id"]) == list(rows["track_id"]) and list(out["frame"]) == list(rows["frame"])
    empty = out[out["track_id"] == 2]
    assert empty["is_coasting"].all() and not empty["born"].any() and empty["box_x1"].isna().all()
