"""Which of its alliance's three robots does a stretch of a track look like?

The bumper number is not always readable, but within one match the three robots of an alliance look different.
So after the reads have decided the stretches they can, a small linear classifier is fitted to the pictures of
those firmly decided stretches (appearance.py gives each picture a vector), and every stretch is compared with the
others. The result is added to the read evidence and the assignment is solved again. Nothing is learned from
labels here: the match supplies its own examples.

A stretch is never judged by a classifier that saw its own pictures. A robot that is never read gets examples by
elimination: while its two partners are firmly read, the third track of the alliance must be it.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from frctrack.config import IdentityConfig


def classifier(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Class-balanced ridge fit of one-hot targets (3 classes) with an intercept, solved in whichever form is
    smaller. Returns W (D + 1, 3)."""
    X = np.c_[X, np.ones(len(X))]
    w = 1.0 / np.bincount(y, minlength=3)[y]
    Y = np.eye(3)[y]
    if len(X) < X.shape[1]:
        return X.T @ np.linalg.solve(X @ X.T + np.diag(lam / w), Y)
    Xw = X * w[:, None]
    return np.linalg.solve(Xw.T @ X + lam * np.eye(X.shape[1]), Xw.T @ Y)


def pictures_of(tracklets, rows: np.ndarray, tids: np.ndarray, per_stretch: int) -> list[np.ndarray]:
    """Per stretch, the indices of its pictures: at most `per_stretch`, spread evenly over it."""
    index = {(r, t.tid): k for k, t in enumerate(tracklets) for r in range(t.f0, t.f1 + 1)}
    per: list[list[int]] = [[] for _ in tracklets]
    for i, key in enumerate(zip(rows.tolist(), tids.tolist())):
        k = index.get(key)
        if k is not None:
            per[k].append(i)
    out = []
    for members in per:
        members = np.array(sorted(members, key=lambda i: rows[i]), int)
        if len(members) > per_stretch:
            members = members[np.unique(np.linspace(0, len(members) - 1, per_stretch).astype(int))]
        out.append(members)
    return out


def views(members: np.ndarray, rows: np.ndarray, tid: int, pos: np.ndarray | None, cfg: IdentityConfig) -> float:
    """How many of a stretch's pictures count. Pictures taken while the robot stays in one place are one view of
    it repeated (and, where another robot overlaps it, one mistake repeated), so each place counts at most
    `appearance_repeat` times."""
    if pos is None or not cfg.appearance_repeat:
        return len(members)
    total, anchor, here = 0, None, 0
    for i in members:
        p = pos[rows[i], tid]
        if anchor is None or np.linalg.norm(p - anchor) > cfg.repeat_distance_m:
            total += min(here, cfg.appearance_repeat)
            anchor, here = p, 0
        here += 1
    return total + min(here, cfg.appearance_repeat)


def _by_elimination(tracklets, per, firm: dict[int, int], n_frames: int) -> dict[int, int]:
    """Stretches that must be the third robot: both partners are firmly read for (nearly) all of them."""
    shown = np.full((n_frames, 6), -1)
    for k, j in firm.items():
        t = tracklets[k]
        shown[t.f0:t.f1 + 1, t.tid] = j
    out = {}
    for k, t in enumerate(tracklets):
        if k in firm or not len(per[k]):
            continue
        base = 0 if t.tid < 3 else 3
        a, b = (shown[t.f0:t.f1 + 1, i] for i in range(base, base + 3) if i != t.tid)
        known = (a >= 0) & (b >= 0) & (a != b)
        if known.mean() >= 0.8:
            j, n = Counter((3 - a[known] - b[known]).tolist()).most_common(1)[0]
            if n >= 0.9 * known.sum():
                out[k] = int(j)
    return out


def stretch_scores(tracklets, vectors: np.ndarray, rows: np.ndarray, tids: np.ndarray, n_frames: int,
                   cfg: IdentityConfig, pos: np.ndarray | None = None,
                   agreement: dict | None = None) -> list[tuple[float, np.ndarray] | None]:
    """Per stretch, (pictures that count, classifier outputs over its alliance's three teams, NaN for a team
    without examples), or None when it has no pictures or there is nothing to compare with. Needs the
    stretches already assigned from their reads.

    Appearance is checked against the reads as it goes: `agreement` receives, per alliance, the share of firmly read
    pictures on which it names the robot the bumpers plainly say (each stretch judged without its own pictures).
    A low share means it cannot tell that alliance's robots apart (see `tracklets.hide_unsure`)."""
    per = pictures_of(tracklets, rows, tids, cfg.appearance_per_stretch)
    firm = {k: t.team_idx for k, t in enumerate(tracklets) if t.team_idx is not None and t.locked and t.n_reads}
    known = {**_by_elimination(tracklets, per, firm, n_frames), **firm}
    out: list[tuple[float, np.ndarray] | None] = [None] * len(tracklets)
    for alliance in ("red", "blue"):
        ks = [k for k, t in enumerate(tracklets) if t.alliance == alliance]
        examples = {k: known[k] for k in ks if k in known and len(per[k])}

        def fit(without):
            members = [k for k in examples if k != without]
            if not members:
                return None, None
            X = np.concatenate([vectors[per[k]] for k in members]).astype(np.float64)
            y = np.concatenate([np.full(len(per[k]), examples[k]) for k in members])
            have = np.bincount(y, minlength=3) >= cfg.appearance_min_examples
            return (classifier(X[have[y]], y[have[y]], cfg.appearance_ridge), have) if have.sum() >= 2 else (None, None)

        everything = fit(None)
        agreed = checked = 0
        for k in ks:
            if not len(per[k]):
                continue
            W, have = fit(k) if k in examples else everything
            if W is None:
                continue
            q = vectors[per[k]].astype(np.float64).sum(axis=0)
            s = np.r_[q / max(np.linalg.norm(q), 1e-9), 1.0] @ W
            out[k] = (views(per[k], rows, tracklets[k].tid, pos, cfg), np.where(have, s, np.nan))
            if k in firm and have[firm[k]]:
                checked += len(per[k])
                agreed += len(per[k]) * int(np.argmax(np.where(have, s, -np.inf)) == firm[k])
        if agreement is not None and checked:
            agreement[alliance] = agreed / checked
    return out


def add_evidence(tracklets, scores, cfg: IdentityConfig) -> None:
    """Add each stretch's appearance to its read evidence (in place) and clear the previous assignment. A stretch
    with pictures but no reads becomes assignable (`n_reads` 1, too few to ever count as firmly read)."""
    for t, score in zip(tracklets, scores):
        if score is not None:
            count, s = score
            x = np.where(np.isnan(s), cfg.appearance_unknown, s) / cfg.appearance_temperature
            lp = x - x.max()
            lp -= np.log(np.exp(lp).sum())
            t.evidence = t.evidence + cfg.appearance_weight * count * np.maximum(lp, cfg.log_p_floor)
            t.n_reads = t.n_reads or 1
        t.team_idx, t.margin, t.confidence, t.locked = None, 0.0, 0.0, False
