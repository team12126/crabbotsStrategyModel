import numpy as np

from frctrack.config import IdentityConfig
from frctrack.identity.tracklets import TrackLog, assign, build_tracklets, frame_identities

CFG = IdentityConfig()
FPS = 15.0


def make_log(n: int, pos: np.ndarray, matched: np.ndarray | None = None) -> TrackLog:
    born = np.zeros((n, 6), bool)
    born[:, :3] = True
    m = born.copy() if matched is None else matched
    return TrackLog(n, born, m, pos, np.zeros((n, 6), bool), reads=[], jumped=np.zeros((n, 6), bool))


def read(k: int, conf: float = 0.9) -> np.ndarray:
    p = np.full(3, (1 - conf) / 2)
    p[k] = conf
    return p


def far_positions(n: int) -> np.ndarray:
    pos = np.zeros((n, 6, 2))
    for k in range(6):
        pos[:, k] = [2.0 + 4 * (k % 3), 2.0 + 4 * (k // 3)]
    return pos


def test_simple_assignment_is_unique_and_correct():
    n = 60
    log = make_log(n, far_positions(n))
    for r in range(0, n, 3):
        for k in range(3):
            log.reads.append((r, k, read((k + 1) % 3), 0.9))
    tls = build_tracklets(log, CFG, FPS)
    assign(tls)
    team, conf, locked = frame_identities(tls, n)
    assert list(team[-1, :3]) == [1, 2, 0]
    assert locked[-1, :3].all() and (conf[-1, :3] > 0.95).all()


def test_conflicting_evidence_still_distinct():
    n = 30
    log = make_log(n, far_positions(n))
    for r in range(0, n, 2):
        log.reads.append((r, 0, read(0, 0.95), 0.9))
        log.reads.append((r, 1, read(0, 0.6), 0.9))       # weaker claim on the same team
        log.reads.append((r, 2, read(2), 0.9))
    tls = build_tracklets(log, CFG, FPS)
    assign(tls)
    team, _, _ = frame_identities(tls, n)
    assert team[0, 0] == 0 and team[0, 1] == 1 and team[0, 2] == 2


def test_contact_splits_and_swap_is_recovered():
    """Tracks 0 and 1 meet; afterwards the tracker has exchanged them (reads say so)."""
    n = 90
    pos = far_positions(n)
    pos[30:45, 0] = [6.0, 2.0]
    pos[30:45, 1] = [6.5, 2.0]                             # within proximity_m during 30..44
    log = make_log(n, pos)
    for r in range(0, n, 2):
        before = r < 30
        log.reads.append((r, 0, read(0 if before else 1), 0.9))
        log.reads.append((r, 1, read(1 if before else 0), 0.9))
        log.reads.append((r, 2, read(2), 0.9))
    tls = build_tracklets(log, CFG, FPS)
    assert len([t for t in tls if t.tid == 0]) >= 3      # before / contact / after
    assign(tls)
    team, _, _ = frame_identities(tls, n)
    assert team[10, 0] == 0 and team[10, 1] == 1
    assert team[80, 0] == 1 and team[80, 1] == 0


def test_continuity_keeps_identity_across_contact_without_reads():
    n = 90
    pos = far_positions(n)
    pos[30:45, 0] = [6.0, 2.0]
    pos[30:45, 1] = [6.5, 2.0]
    log = make_log(n, pos)
    for r in range(0, 30, 2):
        for k in range(3):
            log.reads.append((r, k, read(k), 0.9))
    tls = build_tracklets(log, CFG, FPS)
    assign(tls)
    team, _, _ = frame_identities(tls, n)
    assert list(team[80, :3]) == [0, 1, 2]                # no reads after contact: keep teams


def test_evidence_change_point_split():
    """No geometric cue, but the reads switch team half way: the tracklet is split there."""
    n = 80
    log = make_log(n, far_positions(n))
    for r in range(0, n, 2):
        log.reads.append((r, 0, read(0 if r < 40 else 1, 0.95), 0.9))
        log.reads.append((r, 1, read(1 if r < 40 else 0, 0.95), 0.9))
        log.reads.append((r, 2, read(2), 0.9))
    tls = build_tracklets(log, CFG, FPS)
    assign(tls)
    team, _, _ = frame_identities(tls, n)
    assert team[10, 0] == 0 and team[70, 0] == 1
    assert team[10, 1] == 1 and team[70, 1] == 0


def test_coast_only_piece_is_unassigned_or_filled_without_conflict():
    """Track 2 coasts while track 1 (re-acquired) reads track 2's team: no duplicate team is shown."""
    n = 90
    matched = np.zeros((n, 6), bool)
    matched[:, :3] = True
    matched[30:70, 2] = False                              # long coast
    log = make_log(n, far_positions(n), matched)
    for r in range(0, n, 2):
        log.reads.append((r, 0, read(0), 0.9))
        log.reads.append((r, 1, read(1 if r < 30 else 2), 0.9))
        if matched[r, 2]:
            log.reads.append((r, 2, read(2), 0.9))
    tls = build_tracklets(log, CFG, FPS)
    assign(tls)
    team, _, _ = frame_identities(tls, n)
    for r in range(n):
        shown = [t for t in team[r, :3] if t >= 0]
        assert len(shown) == len(set(shown))
    assert team[50, 1] == 2


def test_no_reads_no_identity():
    n = 60
    log = make_log(n, far_positions(n))
    tls = build_tracklets(log, CFG, FPS)
    assign(tls)
    team, _, _ = frame_identities(tls, n)
    assert (team[:, :3] == -1).all()


def test_no_reads_with_frequent_coasts_no_identity():
    n = 120
    matched = np.zeros((n, 6), bool)
    matched[:, :3] = ((np.arange(n) // 12) % 2 == 0)[:, None]  # alternating 0.8 s detection gaps
    log = make_log(n, far_positions(n), matched)
    tls = build_tracklets(log, CFG, FPS)
    assign(tls)
    team, _, _ = frame_identities(tls, n)
    assert (team[:, :3] == -1).all()


def test_elimination_fills_the_remaining_team():
    from frctrack.identity.tracklets import Tracklet, eliminate

    team = np.array([[0, 1, -1, -1, -1, -1],     # red: 0, 1 shown -> slot 2 gets 2
                     [0, -1, -1, 2, 0, -1],      # red: two undecided -> unchanged; blue: slot 5 gets 1
                     [1, 1, -1, -1, -1, -1],     # duplicate team shown -> unchanged
                     [0, 1, -1, -1, -1, -1],     # a partner not firmly read -> unchanged
                     [0, 1, -1, -1, -1, -1]])    # slot 2's own reads say otherwise -> unchanged
    born = np.ones((5, 6), bool)
    locked = team >= 0
    locked[3, 1] = False
    own = Tracklet(2, "red", 4, 4, np.array([0.0, -8.0, -8.0]), n_reads=3)
    tracklet_id = np.full((5, 6), -1)
    tracklet_id[4, 2] = 0
    eliminate(team, born, locked, [own], tracklet_id)
    assert team[0].tolist() == [0, 1, 2, -1, -1, -1]
    assert team[1].tolist() == [0, -1, -1, 2, 0, 1]
    assert team[2].tolist() == [1, 1, -1, -1, -1, -1]
    assert team[3].tolist() == team[4].tolist() == [0, 1, -1, -1, -1, -1]
