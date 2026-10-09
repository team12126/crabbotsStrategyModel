"""Deterministic sampling of which matches to harvest."""
from __future__ import annotations

import random

import numpy as np

from frctrack.config import HarvestConfig
from frctrack.harvest.manifest import DONE_STATUSES, Manifest

_LEVEL_ORDER = {"qm": 0, "ef": 1, "qf": 2, "sf": 3, "f": 4}


def season_weight(year: int, cfg: HarvestConfig) -> float:
    y0, y1 = cfg.years
    frac = 1.0 if y1 == y0 else (year - y0) / (y1 - y0)
    return cfg.season_weight.min + frac * (cfg.season_weight.max - cfg.season_weight.min)


def _spread(items: list, n: int) -> list:
    if n >= len(items):
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, n).round().astype(int)]


def pick_event_matches(rows: list, cfg: HarvestConfig) -> list[str]:
    rows = sorted(rows, key=lambda r: (_LEVEL_ORDER.get(r["comp_level"], 9), r["set_number"] or 0, r["match_number"] or 0))
    quals = [r["match_key"] for r in rows if r["comp_level"] == "qm"]
    playoffs = [r["match_key"] for r in rows if r["comp_level"] != "qm"]
    n = cfg.max_matches_per_event
    n_po = min(len(playoffs), round(n * cfg.playoff_share))
    n_q = min(len(quals), n - n_po)
    n_po = min(len(playoffs), n - n_q)
    return _spread(quals, n_q) + _spread(playoffs, n_po)


def select_matches(manifest: Manifest, cfg: HarvestConfig) -> dict[int, int]:
    """Mark `selected` (and `keep_video`) in the manifest. Returns selected count per year.
    Matches that already have frames stay selected."""
    chosen: set[str] = set()
    per_year: dict[int, int] = {}
    for year in range(cfg.years[0], cfg.years[1] + 1):
        rows = manifest.query(
            "SELECT match_key, event_key, comp_level, set_number, match_number FROM matches "
            "WHERE year=? AND video_id IS NOT NULL", (year,))
        by_event: dict[str, list] = {}
        for r in rows:
            by_event.setdefault(r["event_key"], []).append(r)
        n_events = max(1, round(cfg.max_events_per_season * season_weight(year, cfg)))
        rng = random.Random(cfg.seed * 10_000 + year)
        events = sorted(by_event)
        for ek in sorted(rng.sample(events, min(n_events, len(events)))):
            chosen.update(pick_event_matches(by_event[ek], cfg))
    done = {r[0] for r in manifest.query(
        f"SELECT match_key FROM matches WHERE download_status IN ({','.join('?' * len(DONE_STATUSES))})",
        DONE_STATUSES)}
    chosen |= done
    manifest.execute("UPDATE matches SET selected=0, keep_video=0")
    keep_pool = []
    for key in sorted(chosen):
        manifest.execute("UPDATE matches SET selected=1 WHERE match_key=?", (key,))
        year = int(key[:4])
        per_year[year] = per_year.get(year, 0) + 1
        if cfg.keep_full_video.enabled and year in cfg.keep_full_video.years:
            keep_pool.append(key)
    rng = random.Random(cfg.seed)
    for key in rng.sample(keep_pool, min(cfg.keep_full_video.max_matches, len(keep_pool))):
        manifest.execute("UPDATE matches SET keep_video=1 WHERE match_key=?", (key,))
    return per_year


def pilot_keys(manifest: Manifest, cfg: HarvestConfig) -> list[str]:
    """`pilot.matches` selected matches from the pilot season, round-robin across events."""
    year = cfg.pilot.year
    if year == "latest":
        year = manifest.query("SELECT MAX(year) FROM matches WHERE selected=1")[0][0]
    rows = manifest.query("SELECT match_key, event_key FROM matches WHERE selected=1 AND year=? "
                          "ORDER BY event_key, match_key", (int(year),))
    by_event: dict[str, list[str]] = {}
    for r in rows:
        by_event.setdefault(r["event_key"], []).append(r["match_key"])
    out: list[str] = []
    queues = [list(v) for v in by_event.values()]
    while len(out) < cfg.pilot.matches and any(queues):
        for q in queues:
            if q and len(out) < cfg.pilot.matches:
                out.append(q.pop(0))
    return out
