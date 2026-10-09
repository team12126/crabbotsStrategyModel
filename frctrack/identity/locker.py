"""Identity Locker: turns per-crop OCR evidence into stable track -> team assignments.

Each track keeps accumulated log-probabilities over its alliance's 3 teams. Every update the
assignment is solved globally per alliance (Hungarian on -evidence, locked pairs fixed) so no two
tracks hold the same team. A track locks once its posterior and margin are high and enough reads
agree; a lock survives occlusion and coasting and is released only by sustained contradicting
evidence. After two same-alliance robots touch, a swap check compares "kept" and "swapped"
identities over the following window. Every lock/unlock/swap is logged.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from frctrack.config import IdentityConfig
from frctrack.identity.schedule import MatchSchedule

ALLIANCE_OF = {i: ("red" if i < 3 else "blue") for i in range(6)}


@dataclass
class IdentityState:
    team: int | None
    confidence: float
    is_locked: bool


@dataclass
class LockEvent:
    frame: int
    match_time_s: float
    track_id: int
    event: str           # assign | lock | unlock | swap
    team: int | None
    reason: str
    confidence: float
    margin: float
    n_reads: int

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class _Pair:
    a: int
    b: int
    t_sep: float | None = None
    la: np.ndarray | None = None
    lb: np.ndarray | None = None
    na: int = 0
    nb: int = 0


class IdentityLocker:
    def __init__(self, schedule: MatchSchedule, cfg: IdentityConfig):
        self.cfg = cfg
        self.teams = {"red": list(schedule.red), "blue": list(schedule.blue)}
        self.E = {i: np.zeros(len(self.teams[ALLIANCE_OF[i]])) for i in range(6)}
        self.n_reads = {i: 0 for i in range(6)}
        self.agree = {i: 0 for i in range(6)}
        self.assign: dict[int, int | None] = {i: None for i in range(6)}
        self.locked: dict[int, bool] = {i: False for i in range(6)}
        self.recent: dict[int, deque] = {i: deque() for i in range(6)}     # (t, logp vector)
        self.pairs: dict[tuple[int, int], _Pair] = {}
        self._last_unlock = {"red": -np.inf, "blue": -np.inf}
        self.cusum = {i: 0.0 for i in range(6)}
        self.since_cp: dict[int, list[np.ndarray]] = {i: [] for i in range(6)}
        self.cp_t = {i: 0.0 for i in range(6)}                  # when the current CUSUM excursion began
        self.events: list[LockEvent] = []
        self._frame, self._t = 0, 0.0

    # ---- public -------------------------------------------------------------------------------
    def update(self, frame: int, t: float, reads: dict[int, tuple[np.ndarray, float]],
               positions: dict[int, np.ndarray | None] | None = None) -> dict[int, IdentityState]:
        """`reads`: track id -> (probabilities over its alliance's teams, OCR quality).
        `positions`: track id -> field position (for the swap check), None if unborn."""
        self._frame, self._t = frame, t
        for tid, (p, q) in reads.items():
            if q >= self.cfg.ocr_min_quality:
                self._add_read(tid, np.asarray(p, float), t)
        if positions is not None:
            self._swap_check(positions, t)
        for alliance in ("red", "blue"):
            self._solve(alliance)
            self._try_locks(alliance)
        return self.states()

    def states(self) -> dict[int, IdentityState]:
        out = {}
        for tid in range(6):
            k = self.assign[tid]
            team = None if k is None else self.teams[ALLIANCE_OF[tid]][k]
            out[tid] = IdentityState(team, self._posterior(tid, k), self.locked[tid])
        return out

    # ---- evidence -----------------------------------------------------------------------------
    def _add_read(self, tid: int, p: np.ndarray, t: float) -> None:
        lp = np.maximum(np.log(np.clip(p, 1e-12, 1.0)), self.cfg.log_p_floor)
        self.E[tid] += lp
        self.n_reads[tid] += 1
        self.recent[tid].append((t, lp))
        while self.recent[tid] and t - self.recent[tid][0][0] > self.cfg.unlock_window_s:
            self.recent[tid].popleft()
        k = self.assign[tid]
        if k is not None and int(np.argmax(lp)) == k:
            self.agree[tid] += 1
        pending = False
        for key, pair in list(self.pairs.items()):
            if pair.t_sep is not None and tid in (pair.a, pair.b):
                if tid == pair.a:
                    pair.la = lp if pair.la is None else pair.la + lp
                    pair.na += 1
                else:
                    pair.lb = lp if pair.lb is None else pair.lb + lp
                    pair.nb += 1
                if self._resolve_pair(pair, final=False):
                    del self.pairs[key]
                else:
                    pending = True
        # While a post-contact swap check is open, contradicting reads are its evidence, not an unlock.
        if self.locked[tid] and not pending:
            self._maybe_unlock(tid, lp)

    def _maybe_unlock(self, tid: int, lp: np.ndarray) -> None:
        """CUSUM change detection on "best other team minus locked team" log-odds, so a tracker swap
        is noticed within a few reads however long the track was right before. On an alarm: if the
        reads since the change point favour a team held by a same-alliance partner whose own reads
        since then point back, the tracker exchanged the two robots, so swap them (both stay locked);
        otherwise unlock and restart this track's evidence from the change point."""
        k = self.assign[tid]
        delta = float(np.max(np.delete(lp, k)) - lp[k])
        if self.cusum[tid] == 0.0 and delta > 0:
            self.cp_t[tid] = self._t
        self.cusum[tid] = max(0.0, self.cusum[tid] + delta)
        if self.cusum[tid] == 0.0:
            self.since_cp[tid] = []
            return
        self.since_cp[tid].append(lp)
        seg = np.array(self.since_cp[tid])
        n_contra = int((np.max(np.delete(seg, k, axis=1), axis=1) > seg[:, k]).sum())
        if self.cusum[tid] <= self.cfg.unlock_logodds or n_contra < self.cfg.unlock_min_reads:
            return
        k_alt = int(np.argmax(np.delete(seg.sum(axis=0), k)))
        k_alt += k_alt >= k
        partner = next((i for i in range(6) if i != tid and ALLIANCE_OF[i] == ALLIANCE_OF[tid]
                        and self.assign[i] == k_alt), None)
        if partner is not None:
            since = [lp for t, lp in self.recent[partner] if t >= self.cp_t[tid]]
            if len(since) >= 2 and np.sum(since, axis=0)[k] > np.sum(since, axis=0)[k_alt]:
                # The partner now reads this track's team: the tracker exchanged the two robots.
                self.assign[tid], self.assign[partner] = k_alt, k
                self.E[tid], self.E[partner] = seg.sum(axis=0), np.sum(since, axis=0)
                for i in (tid, partner):
                    self.agree[i], self.cusum[i], self.since_cp[i] = 0, 0.0, []
                self._log(tid, "swap", f"reads since change point favour partner track {partner}'s team")
                self._log(partner, "swap", f"exchanged with track {tid}")
                return
            if not since:
                # The partner holding that team has not read anything since the change (coasting or
                # off on another robot): its claim is stale. Transfer the team; release the partner.
                self.assign[tid], self.assign[partner] = k_alt, k
                self.locked[partner] = False
                self.E[tid] = seg.sum(axis=0)
                self.E[partner] = np.zeros_like(self.E[partner])
                for i in (tid, partner):
                    self.agree[i], self.cusum[i], self.since_cp[i] = 0, 0.0, []
                self._last_unlock[ALLIANCE_OF[tid]] = self._t
                self._log(tid, "swap", f"took team from track {partner} (silent since the change)")
                self._log(partner, "unlock", f"team taken by track {tid}")
                return
        self.locked[tid] = False
        self._last_unlock[ALLIANCE_OF[tid]] = self._t
        self.E[tid] = seg.sum(axis=0)
        self.agree[tid], self.cusum[tid], self.since_cp[tid] = 0, 0.0, []
        self._log(tid, "unlock", "sustained contradicting reads")

    # ---- assignment ---------------------------------------------------------------------------
    def _solve(self, alliance: str) -> None:
        tids = [i for i in range(6) if ALLIANCE_OF[i] == alliance]
        n = len(self.teams[alliance])
        free_t = [i for i in tids if not self.locked[i]]
        taken = {self.assign[i] for i in tids if self.locked[i]}
        free_k = [k for k in range(n) if k not in taken]
        if not free_t or not free_k:
            return
        C = np.array([[-self.E[i][k] for k in free_k] for i in free_t])
        rows, cols = linear_sum_assignment(C)
        new = {free_t[r]: free_k[c] for r, c in zip(rows, cols)}
        for i in free_t:
            k = new.get(i)
            if k != self.assign[i]:
                self.assign[i] = k
                self.agree[i] = 0
                if k is not None and self.n_reads[i]:
                    self._log(i, "assign", "global re-solve")

    def _available(self, tid: int) -> list[int]:
        alliance = ALLIANCE_OF[tid]
        taken = {self.assign[i] for i in range(6) if ALLIANCE_OF[i] == alliance and i != tid and self.locked[i]}
        return [k for k in range(len(self.teams[alliance])) if k not in taken]

    def _posterior(self, tid: int, k: int | None) -> float:
        if k is None:
            return 0.0
        avail = self._available(tid)
        e = np.array([self.E[tid][j] for j in avail])
        p = np.exp(e - e.max())
        p /= p.sum()
        return float(p[avail.index(k)]) if k in avail else 0.0

    def _margin(self, tid: int, k: int) -> float:
        others = [self.E[tid][j] for j in self._available(tid) if j != k]
        return float(self.E[tid][k] - max(others)) if others else float("inf")

    def _try_locks(self, alliance: str) -> None:
        tids = [i for i in range(6) if ALLIANCE_OF[i] == alliance]
        for i in tids:
            k = self.assign[i]
            if self.locked[i] or k is None:
                continue
            if (self._posterior(i, k) > self.cfg.lock_p and self._margin(i, k) > self.cfg.lock_margin_logodds
                    and self.agree[i] >= self.cfg.lock_min_reads):
                self.locked[i] = True
                self.cusum[i], self.since_cp[i] = 0.0, []
                self._log(i, "lock", "evidence")
        cooled = self._t - self._last_unlock[alliance] > self.cfg.unlock_window_s
        if self.cfg.lock_by_elimination and cooled:
            unlocked = [i for i in tids if not self.locked[i]]
            if len(unlocked) == 1 and len(tids) - 1 >= 2:
                i = unlocked[0]
                if self.assign[i] is not None and self.n_reads[i] > 0 and not self._contradicts(i):
                    self.locked[i] = True
                    self.cusum[i], self.since_cp[i] = 0.0, []
                    self._log(i, "lock", "elimination")

    def _contradicts(self, tid: int) -> bool:
        """The remaining team is strongly contradicted by this track's own reads."""
        k = self.assign[tid]
        others = [j for j in range(len(self.E[tid])) if j != k]
        return bool(others) and max(self.E[tid][j] for j in others) - self.E[tid][k] > self.cfg.lock_margin_logodds

    # ---- swap check after contact -------------------------------------------------------------
    def _swap_check(self, positions: dict[int, np.ndarray | None], t: float) -> None:
        sc = self.cfg.swap_check
        for alliance in ("red", "blue"):
            tids = [i for i in range(6) if ALLIANCE_OF[i] == alliance]
            for x in range(len(tids)):
                for y in range(x + 1, len(tids)):
                    a, b = tids[x], tids[y]
                    pa, pb = positions.get(a), positions.get(b)
                    if pa is None or pb is None:
                        continue
                    close = float(np.linalg.norm(np.asarray(pa) - np.asarray(pb))) < sc.proximity_m
                    pair = self.pairs.get((a, b))
                    if close:
                        self.pairs[(a, b)] = _Pair(a, b)          # (re)start: still in contact
                    elif pair is not None:
                        if pair.t_sep is None:
                            pair.t_sep = t
                        elif t - pair.t_sep >= sc.window_s:
                            self._resolve_pair(pair, final=True)
                            del self.pairs[(a, b)]

    def _resolve_pair(self, pair: _Pair, final: bool) -> bool:
        """Decide kept vs swapped identities for a pair that touched. Returns True once decided
        (early when the evidence is decisive either way, else at the end of the window). A swap needs
        reads on both tracks, each individually favouring the exchange, so a burst of misreads on one
        track cannot swap two correct identities."""
        a, b = pair.a, pair.b
        ka, kb = self.assign[a], self.assign[b]
        if ka is None or kb is None:
            return True
        if pair.na < 2 or pair.nb < 2:
            return final
        kept = pair.la[ka] + pair.lb[kb]
        swapped = pair.la[kb] + pair.lb[ka]
        thr = self.cfg.swap_check.min_logodds
        both = pair.la[kb] > pair.la[ka] and pair.lb[ka] > pair.lb[kb]
        if swapped - kept > thr and both:
            self.assign[a], self.assign[b] = kb, ka
            self.E[a], self.E[b] = self.E[b].copy(), self.E[a].copy()
            self.agree[a] = self.agree[b] = 0
            self._log(a, "swap", f"post-contact evidence with track {b}")
            self._log(b, "swap", f"post-contact evidence with track {a}")
            return True
        return final or kept - swapped > thr

    def _log(self, tid: int, event: str, reason: str) -> None:
        k = self.assign[tid]
        team = None if k is None else self.teams[ALLIANCE_OF[tid]][k]
        margin = self._margin(tid, k) if k is not None else 0.0
        self.events.append(LockEvent(self._frame, round(self._t, 3), tid, event, team, reason,
                                     round(self._posterior(tid, k), 4), round(min(margin, 1e6), 3), self.n_reads[tid]))
