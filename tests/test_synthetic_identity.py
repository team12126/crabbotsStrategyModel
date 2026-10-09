"""End-to-end synthetic check of tracker + identity (phase 5 acceptance).

200 seeded scenarios with same-alliance collisions/crossings, 2-5 s occlusions, 5% missed
detections, pixel noise and 20% confidently wrong OCR reads must produce zero identity swaps in the
final (offline tracklet) identities: no run of >= 1 s in which a robot is displayed with another
robot's team after the first 10 s (showing no team while undecided is not a swap). The online locker runs alongside (it produces the event log).
"""
import numpy as np
import pytest

from frctrack.calibration.camera import FloorMap
from frctrack.config import IdentityConfig, TrackingConfig
from frctrack.identity.locker import IdentityLocker
from frctrack.identity.schedule import MatchSchedule
from frctrack.identity.tracklets import TrackLog, assign, build_tracklets, frame_identities
from frctrack.tracking.tracker import Tracker
from tests import sim

STEP = 2                 # process every 2nd frame (15 fps)
SWAP_MIN_S = 1.0
SETTLE_S = 10.0


def run_scenario(seed: int, error_rate: float = 0.2) -> dict:
    rng = np.random.default_rng(seed + 10_000)
    sc = sim.make_scenario(seed)
    fm = FloorMap(sim.broadcast_camera())
    sched = MatchSchedule("sim", tuple(r.team for r in sc.robots[:3]), tuple(r.team for r in sc.robots[3:]))
    cfg = IdentityConfig()
    tracker = Tracker(TrackingConfig(), "field")
    locker = IdentityLocker(sched, cfg)
    team_of = {r.rid: r.team for r in sc.robots}
    frames = list(range(0, sc.n_frames, STEP))
    F = len(frames)
    log = TrackLog(F, np.zeros((F, 6), bool), np.zeros((F, 6), bool), np.zeros((F, 6, 2)), np.zeros((F, 6), bool),
                   jumped=np.zeros((F, 6), bool))
    truth_rows = []
    for r, f in enumerate(frames):
        t = f / sc.fps
        dets = sim.detections(sc, f, fm, rng)
        truth = {id(d): rid for d, rid in dets}
        tracks = tracker.step(t, [d for d, _ in dets], lambda d: fm.measurement(d.ground_px, 4.0))
        reads = {}
        for tr in tracks:
            log.born[r, tr.track_id] = tr.born
            log.matched[r, tr.track_id] = tr.det is not None
            log.pos[r, tr.track_id] = tr.pos
            log.reacquired[r, tr.track_id] = tr.reacquired_t == t or tr.released
            log.jumped[r, tr.track_id] = tr.jumped
            if tr.det is not None and rng.random() < 0.5:          # bumper legible in half the frames
                rid = truth[id(tr.det)]
                cands = sched.teams(tr.alliance)
                reads[tr.track_id] = sim.ocr_read(cands.index(team_of[rid]), len(cands), rng, error_rate)
                log.reads.append((r, tr.track_id, *reads[tr.track_id]))
        locker.update(f, t, reads, {tr.track_id: tr.pos.copy() if tr.born else None for tr in tracks})
        truth_rows.append({tr.track_id: team_of[truth[id(tr.det)]] for tr in tracks if tr.det is not None})
    tracklets = build_tracklets(log, cfg, sc.fps / STEP)
    assign(tracklets)
    team_idx, _, _ = frame_identities(tracklets, F)
    wrong_run = np.zeros(6, int)
    swap_frames = int(np.ceil(SWAP_MIN_S * sc.fps / STEP))
    swaps = scored = correct = 0
    for r, f in enumerate(frames):
        if f / sc.fps < SETTLE_S:
            continue
        for tid, true_team in truth_rows[r].items():
            shown = sched.teams("red" if tid < 3 else "blue")[team_idx[r, tid]] if team_idx[r, tid] >= 0 else None
            ok = shown == true_team
            scored += 1
            correct += ok
            # A swap is showing ANOTHER robot's team; showing no team (undecided) only costs accuracy.
            wrong_run[tid] = 0 if ok or shown is None else wrong_run[tid] + 1
            if wrong_run[tid] == swap_frames:
                swaps += 1
    return {"swaps": swaps, "accuracy": correct / max(1, scored), "events": locker.events,
            "tracklets": len(tracklets)}


@pytest.mark.parametrize("block", range(10))
def test_zero_identity_swaps(block):
    """20 scenarios per block, 200 total."""
    results = [run_scenario(seed) for seed in range(block * 20, block * 20 + 20)]
    bad = [(block * 20 + i, r["swaps"], round(r["accuracy"], 3)) for i, r in enumerate(results) if r["swaps"]]
    assert not bad, f"identity swaps in scenarios (seed, swaps, accuracy): {bad}"
    assert np.mean([r["accuracy"] for r in results]) > 0.98
