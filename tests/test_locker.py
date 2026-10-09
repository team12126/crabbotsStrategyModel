import numpy as np
import pytest

from frctrack.config import IdentityConfig
from frctrack.identity.locker import IdentityLocker
from frctrack.identity.schedule import MatchSchedule

SCHED = MatchSchedule("2026test_qm1", (254, 1678, 118), (1114, 2056, 971))
CFG = IdentityConfig()


def read(k: int, conf: float = 0.9, n: int = 3) -> tuple[np.ndarray, float]:
    p = np.full(n, (1 - conf) / (n - 1))
    p[k] = conf
    return p, 0.9


def run(locker, schedule_reads, t0=0.0, dt=0.2):
    """schedule_reads: list of {track: team_index} per step."""
    t = t0
    for step in schedule_reads:
        t += dt
        locker.update(int(t * 30), t, {tid: read(k) for tid, k in step.items()})
    return t


def test_locks_correct_teams_and_assignment_is_unique():
    lk = IdentityLocker(SCHED, CFG)
    run(lk, [{0: 0, 1: 1, 2: 2, 3: 2, 4: 0, 5: 1}] * 8)
    st = lk.states()
    assert [st[i].team for i in range(6)] == [254, 1678, 118, 971, 1114, 2056]
    assert all(st[i].is_locked for i in range(6))
    assert len({st[i].team for i in range(6)}) == 6
    assert sum(e.event == "lock" for e in lk.events) == 6


def test_global_assignment_never_duplicates_under_conflict():
    lk = IdentityLocker(SCHED, CFG)
    # Tracks 0 and 1 both read as team 0; track 0 more strongly.
    for i in range(6):
        lk.update(i, i * 0.2, {0: (np.array([0.97, 0.02, 0.01]), 0.9), 1: (np.array([0.6, 0.3, 0.1]), 0.9)})
    st = lk.states()
    assert st[0].team == 254 and st[1].team != 254
    red = [st[i].team for i in range(3) if st[i].team is not None]
    assert len(red) == len(set(red))


def test_lock_persists_without_reads_and_through_single_bad_reads():
    lk = IdentityLocker(SCHED, CFG)
    t = run(lk, [{0: 0, 1: 1, 2: 2}] * 8)
    t = run(lk, [{}] * 300, t0=t)                       # 60 s of occlusion / coasting
    t = run(lk, [{0: 1}, {0: 0}, {0: 2}, {0: 0}], t0=t)  # sporadic misreads
    assert lk.states()[0].team == 254 and lk.states()[0].is_locked
    assert not any(e.event == "unlock" for e in lk.events)


def test_unlock_on_sustained_contradiction_then_relock():
    lk = IdentityLocker(SCHED, CFG)
    t = run(lk, [{0: 0, 1: 1}] * 8)
    # Track 0 now consistently reads team 2 (e.g. the tracker swapped it onto another robot).
    t = run(lk, [{0: 2, 1: 1}] * 25, t0=t)
    assert any(e.event in ("unlock", "swap") and e.track_id == 0 for e in lk.events)
    st = lk.states()
    assert st[0].team == 118 and st[0].is_locked


def test_lock_by_elimination():
    lk = IdentityLocker(SCHED, CFG)
    run(lk, [{0: 0, 1: 1, 2: 2}] * 7 + [{0: 0, 1: 1}] * 2)
    lk2 = IdentityLocker(SCHED, CFG)
    run(lk2, [{0: 0, 1: 1}] * 8 + [{2: 2}])               # track 2: one weak read only
    st = lk2.states()
    assert st[2].team == 118 and st[2].is_locked
    assert any(e.reason == "elimination" and e.track_id == 2 for e in lk2.events)


def test_elimination_disabled():
    lk = IdentityLocker(SCHED, IdentityConfig(lock_by_elimination=False))
    run(lk, [{0: 0, 1: 1}] * 8 + [{2: 2}])
    assert not lk.states()[2].is_locked


def test_low_quality_reads_ignored():
    lk = IdentityLocker(SCHED, CFG)
    for i in range(20):
        lk.update(i, i * 0.2, {0: (np.array([0.98, 0.01, 0.01]), 0.1)})
    assert lk.n_reads[0] == 0 and not lk.states()[0].is_locked


def test_swap_check_corrects_identity_swap_after_contact():
    lk = IdentityLocker(SCHED, CFG)
    t = 0.0
    far = {0: np.array([2.0, 2.0]), 1: np.array([6.0, 2.0]), 2: np.array([2.0, 6.0])}
    for _ in range(8):
        t += 0.2
        lk.update(int(t * 30), t, {0: read(0), 1: read(1)}, far)
    assert lk.states()[0].team == 254 and lk.states()[0].is_locked
    close = {0: np.array([4.0, 2.0]), 1: np.array([4.5, 2.0]), 2: np.array([2.0, 6.0])}
    for _ in range(5):
        t += 0.2
        lk.update(int(t * 30), t, {}, close)
    # The tracker swapped them during contact: track 0 now sees 1678's bumper and vice versa.
    for _ in range(20):
        t += 0.2
        lk.update(int(t * 30), t, {0: read(1), 1: read(0)}, far)
    st = lk.states()
    assert st[0].team == 1678 and st[1].team == 254
    assert sum(e.event == "swap" for e in lk.events) == 2


def test_no_swap_when_evidence_agrees():
    lk = IdentityLocker(SCHED, CFG)
    t = 0.0
    far = {0: np.array([2.0, 2.0]), 1: np.array([6.0, 2.0]), 2: None}
    close = {0: np.array([4.0, 2.0]), 1: np.array([4.4, 2.0]), 2: None}
    for pos, reads, n in ((far, {0: read(0), 1: read(1)}, 8), (close, {}, 5), (far, {0: read(0), 1: read(1)}, 20)):
        for _ in range(n):
            t += 0.2
            lk.update(int(t * 30), t, reads, pos)
    assert not any(e.event == "swap" for e in lk.events)
    assert lk.states()[0].team == 254
