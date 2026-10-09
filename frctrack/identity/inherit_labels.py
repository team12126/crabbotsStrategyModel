"""OCR training labels by inheritance: bumper crops saved during a run take the team of their
track at that frame when the identity was decided with high confidence (and optionally confirmed by
manual tags), excluding crops taken while a same-alliance robot was close (swap risk)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def inherit(run_dir: Path, min_confidence: float = 0.99, min_sep_m: float = 1.5,
            tags: dict[int, int] | None = None) -> pd.DataFrame:
    """Rows: crop_path, team, match_key, alliance_teams (JSON), source. `tags` (track_id -> team) are
    manual identifications applied to whole tracks; they override the inferred team."""
    meta = json.loads((run_dir / "run_meta.json").read_text())
    crops = pd.read_parquet(run_dir / "crops.parquet")
    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    key = tracks.set_index(["frame", "track_id"])
    pos = {f: g for f, g in tracks.groupby("frame")}
    sched = meta["schedule"]
    rows = []
    for c in crops.itertuples():
        if (c.frame, c.track_id) not in key.index:
            continue
        r = key.loc[(c.frame, c.track_id)]
        alliance = r["alliance"]
        team, source = (tags.get(c.track_id), "manual") if tags and c.track_id in tags else (r["team"], "inherited")
        if team is None or pd.isna(team):
            continue
        if source == "inherited" and not (r["is_locked"] and r["identity_confidence"] >= min_confidence):
            continue
        g = pos[c.frame]
        mates = g[(g["alliance"] == alliance) & (g["track_id"] != c.track_id)].dropna(subset=["x_m"])
        if len(mates) and np.isfinite(r["x_m"]):
            d = np.hypot(mates["x_m"] - r["x_m"], mates["y_m"] - r["y_m"]).min()
            if d < min_sep_m:
                continue
        rows.append({"crop_path": c.crop_path, "team": int(team), "match_key": meta["match_key"],
                     "alliance_teams": json.dumps(sched[alliance]), "source": source})
    return pd.DataFrame(rows, columns=["crop_path", "team", "match_key", "alliance_teams", "source"])


def _iou4(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _static_boxes(tracks: pd.DataFrame, fps: float, every_s: float = 1.0, frac: float = 0.3) -> list[np.ndarray]:
    """Pixel boxes that recur (IoU > 0.6) in more than `frac` of the run's sampled frames: field
    structures detected as robots under a fixed camera."""
    m = tracks[tracks["box_x1"].notna()]
    frames = sorted(m["frame"].unique())[::max(1, int(round(every_s * fps)))]
    boxes = [m[m["frame"] == f][["box_x1", "box_y1", "box_x2", "box_y2"]].to_numpy() for f in frames]
    out = []
    for i, bs in enumerate(boxes):
        for b in bs:
            if any(_iou4(b, o) > 0.6 for o in out):
                continue
            hits = sum(any(_iou4(b, o) > 0.6 for o in other) for other in boxes)
            if hits > frac * len(boxes):
                out.append(b)
    return out


def write_match_labels(labels_dir: Path, new: pd.DataFrame, match_key: str) -> None:
    """One file per match (labels/ocr/matches/<match_key>.parquet), so jobs never race on a table."""
    d = labels_dir / "matches"
    d.mkdir(parents=True, exist_ok=True)
    new.to_parquet(d / f"{match_key}.parquet", index=False)


def load_labels(labels_dir: Path, subdir: str = "matches") -> pd.DataFrame:
    """OCR crop labels: `matches/` (bootstrapped per run) or `manual/` (hand-verified per tracklet)."""
    files = sorted((labels_dir / subdir).glob("*.parquet"))
    cols = ["crop_path", "team", "match_key", "alliance_teams", "source"]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame(columns=cols)


def _edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _substring_edit(text: str, cand: str) -> int:
    """Edit distance between `cand` and its best-matching window of `text` (reads often carry junk
    digits from logos or neighbouring robots)."""
    if len(text) <= len(cand):
        return _edit(text, cand)
    return min(_edit(text[i:i + len(cand)], cand) for i in range(len(text) - len(cand) + 1))


def match_candidate(text: str, candidates: list[int]) -> int | None:
    """The candidate a read string unambiguously names: exact (or an exact substring for 3+ digit
    numbers), or one edit away for 4+ digit numbers when every other candidate is >= 3 edits away."""
    text = "".join(ch for ch in text if ch.isdigit())
    if not text:
        return None
    d = {c: (_edit(text, str(c)) if len(str(c)) < 3 else _substring_edit(text, str(c))) for c in candidates}
    best = min(d, key=d.get)
    others = [v for c, v in d.items() if c != best]
    full = text == str(best)
    if d[best] == 0 and all(v > (0 if full else 1) for v in others):
        return best
    if d[best] == 1 and len(str(best)) >= 4 and all(v >= 3 for v in others):
        return best
    return None


def bootstrap_labels(run_dir: Path, data: Path, reader, ocr=None, min_crops: int = 6, min_post: float = 0.99,
                     min_share: float = 0.6, log_p_floor: float = -4.0) -> pd.DataFrame:
    """Label a run's saved crops before a real-data OCR model exists. Per crop: an EasyOCR read
    matched to the alliance's scheduled teams (a vote) and, if given, the current CRNN's candidate
    probabilities. A tracklet is labelled with team T when the CRNN evidence over its crops gives
    T posterior >= min_post with >= min_share of crops voting T, and EasyOCR votes do not
    contradict T (or, without a CRNN, when >= 2 EasyOCR votes agree with share >= 0.8). Concurrent
    same-alliance tracklets claiming the same team are both dropped."""
    import cv2

    meta = json.loads((run_dir / "run_meta.json").read_text())
    crops = pd.read_parquet(run_dir / "crops.parquet")
    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    # Field structures detected as robots barely move: skip tracklets that stay put for > 8 s.
    spread = tracks.groupby("tracklet").agg(sx=("x_m", "std"), sy=("y_m", "std"), t0=("video_t_s", "min"),
                                            t1=("video_t_s", "max"))
    static = set(spread[(spread.t1 - spread.t0 > 8) & (np.hypot(spread.sx, spread.sy) < 0.15)].index)
    static_px = _static_boxes(tracks, meta["fps"])
    tracks = tracks[["frame", "track_id", "alliance", "tracklet", "box_x1", "box_y1", "box_x2", "box_y2"]]
    crops = crops.merge(tracks, on=["frame", "track_id"], how="left")
    crops = crops[~crops["tracklet"].isin(static)].reset_index(drop=True)
    is_static = [any(_iou4(np.array([r.box_x1, r.box_y1, r.box_x2, r.box_y2]), b) > 0.6 for b in static_px)
                 for r in crops.itertuples()]
    crops = crops[~np.array(is_static, bool)].reset_index(drop=True)
    sched = meta["schedule"]
    votes, logps = [], []
    for c in crops.itertuples():
        img = cv2.imread(str(data / c.crop_path))
        cands = sched[c.alliance]
        team, lp = None, np.zeros(len(cands))
        if img is not None and img.shape[0] >= 8:
            res = reader.recognize(cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC),
                                   allowlist="0123456789", detail=1)
            if res and res[0][2] > 0.1:
                team = match_candidate(res[0][1], cands)
            if ocr is not None:
                p, _ = ocr.score(img, cands)
                lp = np.maximum(np.log(np.clip(p, 1e-12, 1)), log_p_floor)
        votes.append(team)
        logps.append(lp)
    crops["vote"] = votes
    decided = {}
    for tl, g in crops.groupby("tracklet"):
        if tl < 0 or len(g) < (min_crops if ocr is not None else 2):
            continue
        cands = sched[g["alliance"].iloc[0]]
        ev = pd.Series(g["vote"].dropna().astype(int)).value_counts()
        if ocr is not None:
            E = np.sum([logps[i] for i in g.index], axis=0)
            post = np.exp(E - E.max())
            post /= post.sum()
            k = int(np.argmax(post))
            crnn_votes = np.array([np.argmax(logps[i]) for i in g.index])
            team = cands[k]
            ok = post[k] >= min_post and (crnn_votes == k).mean() >= min_share
            ok &= ev.drop(team, errors="ignore").sum() <= max(0, ev.get(team, 0) // 3)
        else:
            if ev.sum() < 2 or ev.iloc[0] / ev.sum() < 0.8:
                continue
            team, ok = int(ev.index[0]), True
        if ok:
            decided[tl] = (team, g["alliance"].iloc[0], int(g["frame"].min()), int(g["frame"].max()))
    # Two overlapping tracklets of one alliance cannot both be the same robot.
    bad = set()
    items = list(decided.items())
    for i, (a, (ta, al_a, f0a, f1a)) in enumerate(items):
        for b, (tb, al_b, f0b, f1b) in items[i + 1:]:
            if ta == tb and al_a == al_b and f0a <= f1b and f0b <= f1a:
                bad |= {a, b}
    rows = []
    for i, c in enumerate(crops.itertuples()):
        if c.tracklet in decided and c.tracklet not in bad:
            team, alliance, _, _ = decided[c.tracklet]
            k = sched[alliance].index(team)
            # A crop is inherited only when its own read supports the tracklet's team (else it may
            # show another robot): an EasyOCR vote for it, or CRNN probability >= 0.5.
            voted = c.vote is not None and c.vote == c.vote
            if voted and c.vote != team:
                continue
            if not (voted or (ocr is not None and logps[i][k] >= np.log(0.5))):
                continue
            rows.append({"crop_path": c.crop_path, "team": int(team), "match_key": meta["match_key"],
                         "alliance_teams": json.dumps(sched[alliance]),
                         "source": "easyocr" if c.vote == team else "bootstrap"})
    return pd.DataFrame(rows, columns=["crop_path", "team", "match_key", "alliance_teams", "source"])
