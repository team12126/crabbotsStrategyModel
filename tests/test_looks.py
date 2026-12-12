"""Appearance evidence, repeated views and the rules for showing a name (no GPU, no model)."""
from dataclasses import replace

import numpy as np
import pandas as pd

from frctrack.config import IdentityConfig
from frctrack.identity import looks, tracklets
from frctrack.tracking.smoother import fill_gaps

CFG = IdentityConfig(ocr_min_quality=0.5, appearance_model="x")


def _log(n=120, reads=(), look=None, pos=None):
    born = np.ones((n, 6), bool)
    if pos is None:
        pos = np.zeros((n, 6, 2))
        pos[:] = np.array([[3.0 * k, 0.0] for k in range(6)])          # far apart: no contact splits
    return tracklets.TrackLog(n, born, born.copy(), pos, np.zeros((n, 6), bool), reads=list(reads), looks=look)


def _reads(tid, rows, team):
    p = np.full(3, 0.01)
    p[team] = 0.98
    return [(r, tid, p, 1.0) for r in rows]


def _pictures(who, n=120, every=3, noise=0.05, seed=0):
    """Pictures of tracks 0-2 (red): `who(row, tid)` is the robot seen; each robot has its own direction."""
    rng = np.random.default_rng(seed)
    base = np.eye(3, 8)
    rows, tids, vec = [], [], []
    for r in range(0, n, every):
        for tid in range(3):
            v = base[who(r, tid)] + noise * rng.standard_normal(8)
            rows.append(r)
            tids.append(tid)
            vec.append(v / np.linalg.norm(v))
    return np.array(rows), np.array(tids), np.array(vec, np.float32)


def test_classifier_separates_its_examples_in_both_solving_forms():
    rng = np.random.default_rng(0)
    for n, d in ((12, 40), (90, 8)):                      # fewer examples than features, and more
        y = np.arange(n) % 3
        X = np.eye(d)[y] + 0.05 * rng.standard_normal((n, d))
        W = looks.classifier(X, y, 1e-3)
        assert W.shape == (d + 1, 3) and (np.argmax(np.c_[X, np.ones(n)] @ W, axis=1) == y).all()


def test_pictures_per_stretch_are_limited_and_spread():
    ts = [tracklets.Tracklet(0, "red", 0, 99, np.zeros(3))]
    rows = np.arange(0, 100, 2)
    per = looks.pictures_of(ts, rows, np.zeros(len(rows), int), 5)
    assert len(per[0]) == 5 and rows[per[0]][0] == 0 and rows[per[0]][-1] == 98


def test_a_stretch_without_reads_is_named_by_how_it_looks():
    # Track 0 is read as team 0 early, then its reads stop; after a reacquisition only the pictures say who it is.
    reads = _reads(0, range(0, 50), 0) + _reads(1, range(0, 120), 1) + _reads(2, range(0, 120), 2)
    log = _log(reads=reads, look=_pictures(lambda r, tid: tid))
    log.reacquired[60, 0] = True
    without = tracklets.solve_identities(replace(log, looks=None), CFG, fps=20.0)
    with_looks = tracklets.solve_identities(log, CFG, fps=20.0)
    assert (with_looks[1][:, 0] == 0).all()
    late = max((t for t in with_looks[0] if t.tid == 0), key=lambda t: t.f0)
    assert late.n_reads and late.evidence[0] > late.evidence[1:].max()
    assert without[0] and max((t for t in without[0] if t.tid == 0), key=lambda t: t.f0).n_reads == 0


def test_a_team_never_read_gets_examples_by_elimination():
    reads = _reads(0, range(0, 120), 0) + _reads(1, range(0, 120), 1)
    ts = tracklets.build_tracklets(_log(reads=reads), CFG, 20.0)
    tracklets.assign(ts)
    rows, tids, vec = _pictures(lambda r, tid: tid)
    scores = looks.stretch_scores(ts, vec, rows, tids, 120, CFG)
    third = [s for t, s in zip(ts, scores) if t.tid == 2 and s is not None]
    first = [s for t, s in zip(ts, scores) if t.tid == 0 and s is not None]
    assert third and first and not np.isnan(first[0][1][2])          # team 2 has examples without a single read


def test_repeated_views_of_a_still_robot_count_once():
    ts = tracklets.build_tracklets(_log(reads=_reads(0, range(0, 120), 1)), CFG, 20.0)
    full = ts[0].evidence.copy()
    tracklets.discount_repeats(ts, _log(), replace(CFG, repeat_reads=40))
    assert np.allclose(ts[0].evidence, full * 40 / 120)


def test_reads_of_a_moving_robot_all_count():
    pos = np.zeros((120, 6, 2))
    pos[:] = np.array([[10.0 * k, 0.0] for k in range(6)])
    pos[:, 0, 1] = np.arange(120) * 0.1                               # drives 12 m
    log = _log(reads=_reads(0, range(0, 120), 1), pos=pos)
    ts = tracklets.build_tracklets(log, CFG, 20.0)
    full = [t.evidence.copy() for t in ts]
    tracklets.discount_repeats(ts, log, replace(CFG, repeat_reads=10))
    assert all(np.allclose(t.evidence, f) for t, f in zip(ts, full))


def test_a_name_the_stretch_itself_speaks_against_is_not_shown():
    # Tracks 0 and 1 are both read as team 0, track 1 only a little: it is handed another team, which is not shown.
    weak = np.array([0.5, 0.25, 0.25])
    reads = _reads(0, range(0, 120), 0) + [(r, 1, weak, 1.0) for r in range(20)]
    shown = tracklets.solve_identities(_log(reads=reads), replace(CFG, repeat_reads=0), fps=20.0)[1]
    assert (shown[:, 0] == 0).all() and (shown[:, 1] == -1).all()
    kept = tracklets.solve_identities(_log(reads=reads), replace(CFG, repeat_reads=0, hide_contradicted=False),
                                      fps=20.0)[1]
    assert (kept[:, 1] > 0).all()


def test_no_name_without_a_read_where_a_teammate_has_just_vanished():
    # Track 1's robot comes to half a metre from track 0 and is then lost. From there track 0 is a new stretch with
    # only its pictures and its past to go by, and its box may hold either robot.
    reads = _reads(0, range(0, 60), 0) + _reads(1, range(0, 60), 1) + _reads(2, range(0, 120), 2)
    pos = np.zeros((120, 6, 2))
    pos[:] = np.array([[3.0 * k, 0.0] for k in range(6)])
    pos[40:, 1] = [0.5, 0.0]
    log = _log(reads=reads, look=_pictures(lambda r, tid: tid), pos=pos)
    log.matched[60:, 1] = False
    log.reacquired[60, 0] = True
    shown = tracklets.solve_identities(log, replace(CFG, hidden_mate_m=0.75), fps=20.0)[1]
    assert (shown[70:, 0] == -1).all()
    assert (shown[:40, 0] == 0).all() and (shown[:, 2] == 2).all()      # read stretches and others keep their names
    for off in (CFG, replace(CFG, hidden_mate_m=0.3)):                  # rule off, or the teammate not that close
        assert (tracklets.solve_identities(log, off, fps=20.0)[1][70:, 0] == 0).all()


def test_looks_are_saved_with_the_track_log(tmp_path):
    log = _log(look=_pictures(lambda r, tid: tid))
    tracklets.save_log(log, tmp_path / "t.npz")
    back = tracklets.load_log(tmp_path / "t.npz")
    assert np.array_equal(back.looks[0], log.looks[0]) and np.allclose(back.looks[2], log.looks[2], atol=1e-3)
    tracklets.save_log(_log(), tmp_path / "t.npz")
    assert tracklets.load_log(tmp_path / "t.npz").looks is None


def test_a_held_position_carries_no_team():
    t = np.arange(10) * 0.1
    seen = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], bool)             # lost and never found again
    table = pd.DataFrame({"frame": np.arange(10), "track_id": 0, "match_time_s": t, "x_m": 1.0, "y_m": 1.0,
                          "vx": 0.0, "vy": 0.0, "is_coasting": ~seen, "team": pd.array([254] * 10, dtype="Int64"),
                          "identity_confidence": 0.9, "is_locked": True})
    kept = fill_gaps(table.copy(), 5.0, max_hold_s=0.5)
    assert kept["team"].notna().all()
    bare = fill_gaps(table.copy(), 5.0, max_hold_s=0.5, name_held_s=0.0)
    assert bare["team"].notna().tolist() == seen.tolist()
    assert (bare.loc[~seen, "identity_confidence"] == 0).all() and not bare.loc[~seen, "is_locked"].any()
    assert bare["x_m"].equals(kept["x_m"])                            # positions are as before


def test_pictures_taken_in_one_place_count_as_few_views():
    rows, tids = np.arange(0, 120, 10), np.zeros(12, int)
    members = np.arange(12)
    still = np.zeros((120, 6, 2))
    moving = still.copy()
    moving[:, 0, 0] = np.arange(120) * 0.1                            # a new place every picture
    cfg = replace(CFG, appearance_repeat=2, repeat_distance_m=0.5)
    assert looks.views(members, rows, tids[0], still, cfg) == 2
    assert looks.views(members, rows, tids[0], moving, cfg) == 12
    assert looks.views(members, rows, tids[0], still, replace(cfg, appearance_repeat=0)) == 12


def test_a_still_robot_keeps_the_name_it_was_read_as():
    # Track 0 does not move and is read as team 0 a few times, weakly; in its pictures another robot overlaps it, so
    # it looks like team 1. Counted twelve times that would outweigh the reads; counted twice it does not.
    weak = np.array([0.8, 0.19, 0.01])
    reads = [(r, 0, weak, 1.0) for r in range(0, 120, 8)] + _reads(1, range(120), 1) + _reads(2, range(120), 2)
    log = _log(reads=reads, look=_pictures(lambda r, tid: 1 if tid == 0 else tid))
    log.born[:, 1] = np.arange(120) >= 60                              # track 1 (the real team 1) appears later
    log.matched[:] = log.born
    many = tracklets.solve_identities(log, replace(CFG, appearance_repeat=0, appearance_weight=2.0), fps=20.0)[0]
    few = tracklets.solve_identities(log, replace(CFG, appearance_repeat=1, appearance_weight=2.0), fps=20.0)[0]
    first = lambda ts: next(t for t in ts if t.tid == 0)
    assert first(few).evidence[0] - first(few).evidence[1] > first(many).evidence[0] - first(many).evidence[1]
