"""Offline identity assignment over tracklets.

The online locker decides identities causally, so after a tracker switch it shows the old team until
enough contradicting reads arrive. A match is processed offline, so final identities are instead
decided per tracklet with all of its reads, before and after:

* each track is split where its robot may have changed: when a same-alliance proximity episode
  begins and ends, when it is re-acquired/released, where a coast begins and ends, and where its
  reads change team (evidence change point);
* per alliance an exact 0/1 program assigns each tracklet a team or "unassigned", maximising read
  evidence plus a continuity bonus for keeping the team across a split, subject to concurrent
  tracklets having distinct teams (scipy milp). Leaving a tracklet unassigned costs per matched
  frame, so only coast-only (or duplicate) pieces stay unassigned;
* unassigned pieces then inherit the neighbouring team of their track when no other track shows it.
* finally, per frame, an undecided track whose two alliance partners are firmly read as the other two
  teams gets the remaining one (each alliance has exactly 3 slots for its 3 robots).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, milp
from scipy.sparse import lil_matrix

from frctrack.config import IdentityConfig
from frctrack.identity.looks import add_evidence, stretch_scores


@dataclass
class Tracklet:
    tid: int
    alliance: str
    f0: int                      # first row of the per-frame table
    f1: int                      # last row, inclusive
    evidence: np.ndarray         # summed log-probabilities over the alliance's teams
    n_reads: int = 0
    n_matched: int = 0
    prev: int | None = None      # index of the preceding tracklet of the same track
    cont_bonus: float = 0.0      # continuity bonus for keeping prev's team
    team_idx: int | None = None  # None = unassigned
    margin: float = 0.0
    confidence: float = 0.0      # posterior of the assigned team from this tracklet's reads
    locked: bool = False         # decided with posterior >= lock_p from >= lock_min_reads reads
    reads: list = field(default_factory=list)   # (row, clipped log-probs) of accepted reads
    agreement: float = 1.0       # of its alliance: how often appearance names the robot its bumper reads say


@dataclass
class TrackLog:
    """Per processed frame (row r) and track: born, matched, position, re-acquisition flags, reads."""
    n_frames: int
    born: np.ndarray             # (F, 6) bool
    matched: np.ndarray          # (F, 6) bool
    pos: np.ndarray              # (F, 6, 2)
    reacquired: np.ndarray       # (F, 6) bool: re-acquired or released this frame
    jumped: np.ndarray | None = None   # (F, 6) bool: measurement far from the prediction
    reads: list[tuple[int, int, np.ndarray, float]] = field(default_factory=list)   # (row, tid, probs, quality)
    looks: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None   # (row, tid, unit vector) of robot pictures


def _long_coasts(coasting: np.ndarray, min_len: int) -> np.ndarray:
    """Mark rows inside runs of >= min_len consecutive coasting rows."""
    out = np.zeros(len(coasting), bool)
    start = None
    for r, c in enumerate(list(coasting) + [False]):
        if c and start is None:
            start = r
        elif not c and start is not None:
            if r - start >= min_len:
                out[start:r] = True
            start = None
    return out


def build_tracklets(log: TrackLog, cfg: IdentityConfig, fps: float, coast_split_s: float = 0.3) -> list[Tracklet]:
    prox = cfg.swap_check.proximity_m
    out: list[Tracklet] = []
    for tid in range(6):
        alliance = "red" if tid < 3 else "blue"
        mates = [j for j in range(6) if j != tid and (j < 3) == (tid < 3)]
        long_coast = _long_coasts(log.born[:, tid] & ~log.matched[:, tid], max(1, int(coast_split_s * fps)))
        jumped = log.jumped[:, tid] if log.jumped is not None else np.zeros(log.n_frames, bool)
        # `reacquired` is set on a re-acquisition frame and on every frame a track is released (it then
        # coasts until re-acquired): the robot may change where a release starts and where it ends.
        rq = log.reacquired[:, tid]
        before, before2 = np.r_[False, rq[:-1]], np.r_[False, False, rq[:-2]]
        reacq = (rq & ~before) | (~rq & before & before2)
        cur, last_idx = None, None
        in_prox = in_coast = False
        for r in range(log.n_frames):
            if not log.born[r, tid]:
                continue
            near = any(log.born[r, j] and np.linalg.norm(log.pos[r, tid] - log.pos[r, j]) < prox for j in mates)
            split = cur is None or bool(reacq[r]) or near != in_prox or bool(long_coast[r]) != in_coast or bool(jumped[r])
            bonus = 0.0
            if cur is not None and split:
                # Prior log-odds that the robot did NOT change at this boundary.
                if reacq[r]:
                    bonus = cfg.continuity_reacquire
                elif near != in_prox or jumped[r]:
                    bonus = cfg.continuity_contact
                else:
                    bonus = cfg.continuity_coast
            in_prox, in_coast = near, bool(long_coast[r])
            if split:
                cur = Tracklet(tid, alliance, r, r, np.zeros(3), prev=last_idx, cont_bonus=bonus)
                out.append(cur)
                last_idx = len(out) - 1
            cur.f1 = r
            cur.n_matched += int(log.matched[r, tid])
    _attach_reads(out, log, cfg)
    return _split_on_evidence(out, cfg)


def _attach_reads(tracklets: list[Tracklet], log: TrackLog, cfg: IdentityConfig) -> None:
    index = {}
    for k, tl in enumerate(tracklets):
        tl.evidence[:] = 0
        tl.n_reads = 0
        tl.reads = []
        for r in range(tl.f0, tl.f1 + 1):
            index[(r, tl.tid)] = k
    for r, tid, p, q in log.reads:
        k = index.get((r, tid))
        if k is not None and q >= cfg.ocr_min_quality:
            lp = np.maximum(np.log(np.clip(p, 1e-12, 1.0)), cfg.log_p_floor)
            tracklets[k].evidence += lp
            tracklets[k].n_reads += 1
            tracklets[k].reads.append((r, lp))


def _split_on_evidence(tracklets: list[Tracklet], cfg: IdentityConfig) -> list[Tracklet]:
    """Split a tracklet where its reads switch team (a tracker switch the geometric rules missed):
    the best split must gain >= cfg.evidence_split_logodds over one team for the whole piece, with
    >= cfg.evidence_split_min_reads reads on each side. Applied recursively."""
    pieces_of = [_split_one(tl, cfg) for tl in tracklets]
    out: list[Tracklet] = []
    first, last = [], []
    for pieces in pieces_of:
        first.append(len(out))
        out.extend(pieces)
        last.append(len(out) - 1)
    for k, pieces in enumerate(pieces_of):
        prev = tracklets[k].prev
        pieces[0].prev = last[prev] if prev is not None else None
        for i in range(1, len(pieces)):
            pieces[i].prev = first[k] + i - 1
    return out


def _split_one(tl: Tracklet, cfg: IdentityConfig) -> list[Tracklet]:
    m = cfg.evidence_split_min_reads
    if len(tl.reads) < 2 * m:
        return [tl]
    lps = np.array([lp for _, lp in tl.reads])
    cum = np.cumsum(lps, axis=0)
    total = cum[-1]
    best_gain, best_i = 0.0, None
    for i in range(m, len(lps) - m + 1):
        left, right = cum[i - 1], total - cum[i - 1]
        gain = left.max() + right.max() - total.max()
        if int(left.argmax()) != int(right.argmax()) and gain > best_gain:
            best_gain, best_i = gain, i
    if best_i is None or best_gain < cfg.evidence_split_logodds:
        return [tl]
    r_split = tl.reads[best_i][0]
    a = Tracklet(tl.tid, tl.alliance, tl.f0, r_split - 1, lps[:best_i].sum(axis=0), best_i, prev=tl.prev,
                 cont_bonus=tl.cont_bonus)
    b = Tracklet(tl.tid, tl.alliance, r_split, tl.f1, lps[best_i:].sum(axis=0), len(lps) - best_i,
                 cont_bonus=cfg.evidence_split_continuity)
    a.reads, b.reads = tl.reads[:best_i], tl.reads[best_i:]
    frac = (r_split - tl.f0) / max(1, tl.f1 - tl.f0 + 1)
    a.n_matched = int(round(tl.n_matched * frac))
    b.n_matched = tl.n_matched - a.n_matched
    return _split_one(a, cfg) + _split_one(b, cfg)


def discount_repeats(tracklets: list[Tracklet], log: TrackLog, cfg: IdentityConfig) -> None:
    """A robot that does not move shows the reader nearly the same view over and over, so a misreading repeats
    hundreds of times. Reads while it stays within `repeat_distance_m` count as at most `repeat_reads`."""
    if not cfg.repeat_reads:
        return
    for tl in tracklets:
        if len(tl.reads) <= cfg.repeat_reads:
            continue
        anchor, groups = None, []
        for r, lp in tl.reads:
            p = log.pos[r, tl.tid]
            if anchor is None or np.linalg.norm(p - anchor) > cfg.repeat_distance_m:
                anchor = p
                groups.append([])
            groups[-1].append(lp)
        tl.evidence = sum(min(1.0, cfg.repeat_reads / len(g)) * np.sum(g, axis=0) for g in groups)


def assign(tracklets: list[Tracklet], unassigned_cost: float = 1.0, lock_p: float = 0.95,
           lock_min_reads: int = 5) -> None:
    """Exact per-alliance assignment (in place). Variables: x[k, j] = tracklet k has team j (j = 3:
    unassigned, costing `unassigned_cost` per matched frame); y[l, j] = link l (tracklet and its
    predecessor) keeps team j and earns the continuity bonus."""
    for alliance in ("red", "blue"):
        ks = [k for k, t in enumerate(tracklets) if t.alliance == alliance]
        if not ks:
            continue
        local = {k: i for i, k in enumerate(ks)}
        # A continuity bonus only where one side has reads: chains without any evidence stay unassigned.
        links = [(local[k], local[tracklets[k].prev], tracklets[k].cont_bonus) for k in ks
                 if tracklets[k].prev is not None and tracklets[k].prev in local
                 and (tracklets[k].n_reads or tracklets[tracklets[k].prev].n_reads)]
        nx, ny = 4 * len(ks), 3 * len(links)
        c = np.zeros(nx + ny)
        for i, k in enumerate(ks):
            t = tracklets[k]
            if t.n_reads:
                c[4 * i:4 * i + 3] = -t.evidence
                c[4 * i + 3] = unassigned_cost * t.n_matched
            else:
                # No reads: a team only through continuity with neighbours that have evidence
                # (strictly positive cost, so ties go to "unassigned").
                c[4 * i:4 * i + 3] = 0.01 * (t.n_matched + 1)
                c[4 * i + 3] = 0.0
        for li, (_, _, bonus) in enumerate(links):
            c[nx + 3 * li:nx + 3 * li + 3] = -bonus
        constraints = []
        a1 = lil_matrix((len(ks), nx + ny))
        for i in range(len(ks)):
            a1[i, 4 * i:4 * i + 4] = 1
        constraints.append(LinearConstraint(a1.tocsr(), 1, 1))
        cliques = []
        for f in sorted({tracklets[k].f0 for k in ks}):
            active = tuple(sorted(local[k] for k in ks if tracklets[k].f0 <= f <= tracklets[k].f1))
            if len(active) > 1 and active not in cliques:
                cliques.append(active)
        if cliques:
            a2 = lil_matrix((3 * len(cliques), nx + ny))
            for ci, active in enumerate(cliques):
                for j in range(3):
                    for i in active:
                        a2[3 * ci + j, 4 * i + j] = 1
            constraints.append(LinearConstraint(a2.tocsr(), 0, 1))
        if links:
            a3 = lil_matrix((6 * len(links), nx + ny))
            for li, (i, ip, _) in enumerate(links):
                for j in range(3):
                    a3[6 * li + 2 * j, nx + 3 * li + j] = 1
                    a3[6 * li + 2 * j, 4 * i + j] = -1
                    a3[6 * li + 2 * j + 1, nx + 3 * li + j] = 1
                    a3[6 * li + 2 * j + 1, 4 * ip + j] = -1
            constraints.append(LinearConstraint(a3.tocsr(), -np.inf, 0))
        res = milp(c, constraints=constraints, integrality=np.ones(nx + ny), bounds=(0, 1))
        if res.x is None:
            raise RuntimeError(f"identity assignment failed for {alliance}: {res.message}")
        x = res.x[:nx].reshape(-1, 4)
        for i, k in enumerate(ks):
            j = int(np.argmax(x[i]))
            e = tracklets[k].evidence
            tl = tracklets[k]
            tl.team_idx = None if j == 3 else j
            if j < 3 and tl.n_reads:
                tl.margin = float(e[j] - np.max(np.delete(e, j)))
                p = np.exp(e - e.max())
                tl.confidence = float(p[j] / p.sum())
                tl.locked = tl.confidence >= lock_p and tl.n_reads >= lock_min_reads
        _fill_unassigned(ks, tracklets)


def _fill_unassigned(ks: list[int], tracklets: list[Tracklet], contradiction: float = 3.0) -> None:
    """Pieces without reads (typically coasts) take their track's neighbouring team, propagated along
    the track's chain: forward in time from the previous piece, then backward from the next one.
    Only teams backed by reads (confidence > 0) propagate; a piece is not filled when another
    tracklet shows that team at the same time or its own reads contradict it."""
    nxt = {tracklets[k].prev: k for k in ks if tracklets[k].prev is not None}

    def take(k: int, src: Tracklet) -> None:
        t = tracklets[k]
        j = src.team_idx
        if j is None or src.confidence <= 0:
            return
        if t.team_idx is not None:
            if t.team_idx == j and t.n_reads == 0 and t.confidence <= 0:
                t.confidence, t.locked = src.confidence, src.locked    # MILP continuity piece: inherit trust
            return
        if t.n_reads and t.evidence.max() - t.evidence[j] > contradiction:
            return
        if any(o != k and tracklets[o].team_idx == j and tracklets[o].f0 <= t.f1 and t.f0 <= tracklets[o].f1 for o in ks):
            return
        t.team_idx, t.confidence, t.locked = j, src.confidence, src.locked

    for k in sorted(ks, key=lambda k: tracklets[k].f0):
        if tracklets[k].prev is not None:
            take(k, tracklets[tracklets[k].prev])
    for k in sorted(ks, key=lambda k: -tracklets[k].f0):
        if k in nxt:
            take(k, tracklets[nxt[k]])


def frame_identities(tracklets: list[Tracklet], n_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(F, 6) team index (-1 = unborn or unassigned), (F, 6) confidence, (F, 6) locked."""
    team = np.full((n_frames, 6), -1)
    conf = np.zeros((n_frames, 6))
    locked = np.zeros((n_frames, 6), bool)
    for tl in tracklets:
        team[tl.f0:tl.f1 + 1, tl.tid] = -1 if tl.team_idx is None else tl.team_idx
        conf[tl.f0:tl.f1 + 1, tl.tid] = tl.confidence
        locked[tl.f0:tl.f1 + 1, tl.tid] = tl.locked
    return team, conf, locked


def eliminate(team_idx: np.ndarray, born: np.ndarray, locked: np.ndarray, tracklets: list[Tracklet],
              tracklet_id: np.ndarray, contradiction: float = 3.0) -> None:
    """Per frame and alliance (3 slots for 3 robots): a born track without a team gets the remaining one when both
    partners show the other two teams firmly (locked) and its own reads do not contradict it (in place). With a
    partner's name unsure, the third is more often wrong than right, so that robot stays unnamed."""
    for base in (0, 3):
        t = team_idx[:, base:base + 3]
        undecided = born[:, base:base + 3] & (t < 0)
        for r in np.where(undecided.sum(axis=1) == 1)[0]:
            k = int(np.argmax(undecided[r]))
            partners = [i for i in range(3) if i != k]
            shown = t[r, partners]
            if shown.min() < 0 or shown[0] == shown[1] or not locked[r, [base + i for i in partners]].all():
                continue
            j = 3 - int(shown.sum())
            n = tracklet_id[r, base + k]
            if n >= 0 and tracklets[n].n_reads and tracklets[n].evidence.max() - tracklets[n].evidence[j] > contradiction:
                continue
            t[r, k] = j


def beside_hidden_teammate(log: TrackLog, distance_m: float, wait_frames: float) -> np.ndarray:
    """(F, 6) bool: a teammate is not detected now, was within `wait_frames` before, and was then less than
    `distance_m` from where this robot is. It is probably behind or against this one, so one box may hold either."""
    rows = np.arange(log.n_frames)
    last = np.maximum.accumulate(np.where(log.matched, rows[:, None], -1), axis=0)   # last row detected so far
    out = np.zeros((log.n_frames, 6), bool)
    for k in range(6):
        for j in range(3 * (k // 3), 3 * (k // 3) + 3):
            if j == k:
                continue
            r = np.flatnonzero(~log.matched[:, j] & (last[:, j] >= 0) & (rows - last[:, j] <= wait_frames))
            out[r, k] |= np.linalg.norm(log.pos[last[r, j], j] - log.pos[r, k], axis=1) < distance_m
    return out


def solve_identities(log: TrackLog, cfg: IdentityConfig, fps: float):
    """Tracklets, (F, 6) team index, confidence, locked and tracklet id for a whole match."""
    tracklets = build_tracklets(log, cfg, fps)
    discount_repeats(tracklets, log, cfg)
    assign(tracklets, lock_p=cfg.lock_p, lock_min_reads=cfg.lock_min_reads)
    agreement: dict[str, float] = {}      # per alliance, see looks.stretch_scores
    if log.looks is not None and len(log.looks[0]) and cfg.appearance_weight > 0:
        # Once more, with each stretch also compared with what each team looks like where the reads were sure.
        rows, tids, vectors = log.looks
        scores = stretch_scores(tracklets, vectors, rows, tids, log.n_frames, cfg, log.pos, agreement)
        add_evidence(tracklets, scores, cfg)
        assign(tracklets, lock_p=cfg.lock_p, lock_min_reads=cfg.lock_min_reads)
    team_idx, conf, locked = frame_identities(tracklets, log.n_frames)
    tracklet_id = np.full((log.n_frames, 6), -1)
    for k, tl in enumerate(tracklets):
        tracklet_id[tl.f0:tl.f1 + 1, tl.tid] = k
    if cfg.fill_by_elimination:
        eliminate(team_idx, log.born, locked, tracklets, tracklet_id)
    if cfg.hide_contradicted:
        # With three teams for three tracks, a stretch can be handed the team its own evidence points away from.
        for tl in tracklets:
            j = tl.team_idx
            if j is not None and tl.n_reads and tl.evidence[j] < np.delete(tl.evidence, j).max():
                rows_ = slice(tl.f0, tl.f1 + 1)
                team_idx[rows_, tl.tid], conf[rows_, tl.tid], locked[rows_, tl.tid] = -1, 0.0, False
    if cfg.hidden_mate_m > 0:
        # Without a bumper read, only looks and continuity name a stretch, and both can follow the wrong robot
        # when two of an alliance are on top of each other.
        hidden = beside_hidden_teammate(log, cfg.hidden_mate_m, cfg.hidden_mate_s * fps)
        for tl in tracklets:
            rows_ = slice(tl.f0, tl.f1 + 1)
            if not tl.reads and hidden[rows_, tl.tid].mean() > 0.5:
                team_idx[rows_, tl.tid], conf[rows_, tl.tid], locked[rows_, tl.tid] = -1, 0.0, False
    for tl in tracklets:
        tl.agreement = agreement.get(tl.alliance, 1.0)
    return tracklets, team_idx, conf, locked, tracklet_id


def hide_unsure(df: pd.DataFrame, tracklets: list[Tracklet], min_agree: float) -> pd.DataFrame:
    """Where appearance disagrees with the bumper reads more often than `min_agree` allows, an alliance's robots look
    alike. Show their numbers only where a bumper was read: on other stretches, and where a position was filled in,
    a number rests on nothing that tells those robots apart. Only the number shown changes (in place), never a
    position or which track is which. Returns the rows hidden (frame, track_id, team).
    (Carrying a number across the gap between two reads of the same team was tried: for each extra right number it
    added one wrong one in two to four, so those numbers stay hidden.)"""
    unsure = {t.alliance for t in tracklets if t.agreement < min_agree}
    read = np.array([bool(t.reads) for t in tracklets] + [False])      # the last: no stretch (-1)
    unseen = ~read[df["tracklet"].to_numpy(int)] | (df["pos_source"].to_numpy() != 0)
    mask = df["alliance"].isin(unsure) & df["team"].notna() & unseen
    hidden = df.loc[mask, ["frame", "track_id", "team"]].copy()
    df.loc[mask, "team"] = pd.NA
    df.loc[mask, "identity_confidence"] = 0.0
    df.loc[mask, "is_locked"] = False
    return hidden


def save_log(log: TrackLog, path) -> None:
    """tracklog.npz: everything the offline assignment needs, so identities can be re-solved
    (`frctrack reassign`) without re-running detection and OCR."""
    reads = log.reads
    extra = {}
    if log.looks is not None:
        rows, tids, vectors = log.looks
        extra = {"look_row": rows, "look_tid": tids, "look_vec": vectors.astype(np.float16)}
    np.savez_compressed(
        path, n_frames=log.n_frames, born=log.born, matched=log.matched, pos=log.pos, reacquired=log.reacquired,
        jumped=log.jumped if log.jumped is not None else np.zeros_like(log.born),
        read_row=np.array([r[0] for r in reads], int), read_tid=np.array([r[1] for r in reads], int),
        read_probs=np.array([r[2] for r in reads], float).reshape(len(reads), 3),
        read_quality=np.array([r[3] for r in reads], float), **extra)


def load_log(path) -> TrackLog:
    z = np.load(path)
    reads = [(int(r), int(t), p, float(q)) for r, t, p, q in
             zip(z["read_row"], z["read_tid"], z["read_probs"], z["read_quality"])]
    looks = (z["look_row"], z["look_tid"], z["look_vec"].astype(np.float32)) if "look_row" in z else None
    return TrackLog(int(z["n_frames"]), z["born"], z["matched"], z["pos"], z["reacquired"], z["jumped"], reads,
                    looks)
