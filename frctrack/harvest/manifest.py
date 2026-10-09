"""SQLite manifest of events, matches, and sampled frames."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qs, urlparse

SCHEMA = """
CREATE TABLE IF NOT EXISTS events(
  event_key TEXT PRIMARY KEY, year INT, name TEXT, event_type INT, start_date TEXT, timezone TEXT,
  webcasts TEXT, matches_crawled INT DEFAULT 0, crawled_at REAL);
CREATE TABLE IF NOT EXISTS matches(
  match_key TEXT PRIMARY KEY, year INT, event_key TEXT, comp_level TEXT, set_number INT, match_number INT,
  red_teams TEXT, blue_teams TEXT, red_score INT, blue_score INT,
  scheduled_time INT, predicted_time INT, actual_time INT, post_result_time INT,
  video_id TEXT, video_offset_s REAL, alt_video_ids TEXT,
  resolution_w INT, resolution_h INT, fps REAL, duration_s REAL,
  selected INT DEFAULT 0, keep_video INT DEFAULT 0,
  download_status TEXT CHECK (download_status IN
    ('no_video','pending','downloading','frames_done','kept','failed','skipped_budget')),
  frames_extracted INT DEFAULT 0, bytes_on_disk INT DEFAULT 0,
  quality_tier TEXT CHECK (quality_tier IN ('tier_a','tier_b','tier_c')),
  tier_source TEXT CHECK (tier_source IN ('resolution','detector')),
  sharpness REAL, attempts INT DEFAULT 0, last_error TEXT, notes TEXT, updated_at REAL);
CREATE INDEX IF NOT EXISTS matches_year ON matches(year);
CREATE INDEX IF NOT EXISTS matches_event ON matches(event_key);
CREATE TABLE IF NOT EXISTS frames(
  match_key TEXT, frame_idx INT, video_t_s REAL, path TEXT, sharpness REAL,
  label_status TEXT, model_conf REAL, PRIMARY KEY(match_key, frame_idx));
"""

DONE_STATUSES = ("frames_done", "kept")


def team_number(team_key: str) -> int:
    return int(team_key.removeprefix("frc").rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))


def parse_youtube_key(key: str) -> tuple[str, float]:
    """TBA youtube keys may carry a start offset: 'abc123?t=45' or 'abc123#t=1m5s'."""
    vid, _, rest = key.replace("#", "?", 1).partition("?")
    t = parse_qs(urlparse("?" + rest).query).get("t", ["0"])[0] if rest else "0"
    secs = 0.0
    num = ""
    for ch in t:
        if ch.isdigit() or ch == ".":
            num += ch
        elif num:
            secs += float(num) * {"h": 3600, "m": 60, "s": 1}.get(ch, 1)
            num = ""
    if num:
        secs += float(num)
    return vid, secs


def parse_match(m: dict[str, Any]) -> dict[str, Any]:
    """TBA match JSON -> manifest row fields (download state untouched)."""
    al = m.get("alliances") or {}
    yt = [v["key"] for v in (m.get("videos") or []) if v.get("type") == "youtube" and v.get("key")]
    vid, offset = parse_youtube_key(yt[0]) if yt else (None, 0.0)
    return {
        "match_key": m["key"],
        "year": int(m["key"][:4]),
        "event_key": m["event_key"],
        "comp_level": m["comp_level"],
        "set_number": m.get("set_number"),
        "match_number": m.get("match_number"),
        "red_teams": json.dumps([team_number(t) for t in al.get("red", {}).get("team_keys", [])]),
        "blue_teams": json.dumps([team_number(t) for t in al.get("blue", {}).get("team_keys", [])]),
        "red_score": al.get("red", {}).get("score"),
        "blue_score": al.get("blue", {}).get("score"),
        "scheduled_time": m.get("time"),
        "predicted_time": m.get("predicted_time"),
        "actual_time": m.get("actual_time"),
        "post_result_time": m.get("post_result_time"),
        "video_id": vid,
        "video_offset_s": offset,
        "alt_video_ids": json.dumps([parse_youtube_key(k)[0] for k in yt[1:]]),
    }


class Manifest:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=60)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.RLock()

    def close(self) -> None:
        self._db.close()

    def query(self, sql: str, params: Iterable = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, tuple(params)).fetchall()

    def execute(self, sql: str, params: Iterable = ()) -> None:
        with self._lock, self._db:
            self._db.execute(sql, tuple(params))

    def upsert_event(self, e: dict[str, Any]) -> None:
        with self._lock, self._db:
            self._db.execute(
                """INSERT INTO events(event_key, year, name, event_type, start_date, timezone, webcasts)
                   VALUES(?,?,?,?,?,?,?)
                   ON CONFLICT(event_key) DO UPDATE SET name=excluded.name, event_type=excluded.event_type,
                     start_date=excluded.start_date, timezone=excluded.timezone, webcasts=excluded.webcasts""",
                (e["key"], e["year"], e.get("name"), e.get("event_type"), e.get("start_date"),
                 e.get("timezone"), json.dumps(e.get("webcasts") or [])))

    def upsert_matches(self, event_key: str, matches: list[dict[str, Any]]) -> None:
        """Insert/refresh TBA fields. Download state is preserved; a match that gains a video
        moves from no_video to pending."""
        rows = [parse_match(m) for m in matches]
        cols = list(rows[0]) if rows else []
        now = time.time()
        with self._lock, self._db:
            for r in rows:
                status = "pending" if r["video_id"] else "no_video"
                self._db.execute(
                    f"""INSERT INTO matches({','.join(cols)}, download_status, updated_at)
                        VALUES({','.join('?' * len(cols))}, ?, ?)
                        ON CONFLICT(match_key) DO UPDATE SET
                          {', '.join(f'{c}=excluded.{c}' for c in cols if c != 'match_key')},
                          download_status=CASE
                            WHEN matches.download_status='no_video' AND excluded.video_id IS NOT NULL THEN 'pending'
                            ELSE matches.download_status END,
                          updated_at=excluded.updated_at""",
                    [r[c] for c in cols] + [status, now])
            self._db.execute("UPDATE events SET matches_crawled=1, crawled_at=? WHERE event_key=?", (now, event_key))

    def update_match(self, match_key: str, **fields: Any) -> None:
        fields["updated_at"] = time.time()
        with self._lock, self._db:
            self._db.execute(f"UPDATE matches SET {', '.join(f'{k}=?' for k in fields)} WHERE match_key=?",
                             [*fields.values(), match_key])

    def replace_frames(self, match_key: str, rows: list[tuple[int, float, str, float]]) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM frames WHERE match_key=?", (match_key,))
            self._db.executemany(
                "INSERT INTO frames(match_key, frame_idx, video_t_s, path, sharpness) VALUES(?,?,?,?,?)",
                [(match_key, *r) for r in rows])

    def bytes_used(self) -> int:
        return int(self.query("SELECT COALESCE(SUM(bytes_on_disk),0) FROM matches")[0][0])

    def reset_interrupted(self) -> list[str]:
        keys = [r[0] for r in self.query("SELECT match_key FROM matches WHERE download_status='downloading'")]
        if keys:
            self.execute("UPDATE matches SET download_status='pending' WHERE download_status='downloading'")
        return keys
