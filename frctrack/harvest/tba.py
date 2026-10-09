"""The Blue Alliance API v3 client: rate-limited, retrying, ETag-cached on disk."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import requests

from frctrack.config import TbaConfig

log = logging.getLogger(__name__)

_RETRY_STATUS = {429, 500, 502, 503, 504}


class TbaError(RuntimeError):
    pass


class TbaClient:
    def __init__(self, cfg: TbaConfig, cache_dir: Path, api_key: str, session: requests.Session | None = None):
        self.cfg = cfg
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session = session or requests.Session()
        self._session.headers["X-TBA-Auth-Key"] = api_key
        self._lock = threading.Lock()
        self._next_t = 0.0

    def _cache_file(self, path: str) -> Path:
        return self.cache_dir / f"{hashlib.sha1(path.encode()).hexdigest()}.json"

    def cached(self, path: str) -> Any | None:
        f = self._cache_file(path)
        return json.loads(f.read_text(encoding="utf-8"))["body"] if f.exists() else None

    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_t - now
            self._next_t = max(now, self._next_t) + 1.0 / self.cfg.req_per_s
        if wait > 0:
            time.sleep(wait)

    def get(self, path: str, max_age_s: float | None = None) -> Any:
        """GET `path`. Cached responses younger than `max_age_s` (None = forever) are returned
        without a request; older ones are revalidated with If-None-Match."""
        f = self._cache_file(path)
        entry = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        if entry is not None and (max_age_s is None or time.time() - entry["fetched_at"] < max_age_s):
            return entry["body"]
        headers = {"If-None-Match": entry["etag"]} if entry and entry.get("etag") else {}
        url = self.cfg.base_url.rstrip("/") + path
        for attempt in range(self.cfg.max_retries + 1):
            self._throttle()
            try:
                r = self._session.get(url, headers=headers, timeout=30)
            except requests.RequestException as e:
                err = str(e)
            else:
                if r.status_code == 304 and entry is not None:
                    entry["fetched_at"] = time.time()
                    self._write(f, entry)
                    return entry["body"]
                if r.status_code == 200:
                    entry = {"path": path, "etag": r.headers.get("ETag"), "fetched_at": time.time(), "body": r.json()}
                    self._write(f, entry)
                    return entry["body"]
                if r.status_code == 404:
                    raise TbaError(f"404 for {path}")
                if r.status_code not in _RETRY_STATUS:
                    raise TbaError(f"HTTP {r.status_code} for {path}")
                err = f"HTTP {r.status_code}"
            delay = self.cfg.backoff_s * 2 ** attempt
            log.warning("TBA %s failed (%s); retry in %.0fs", path, err, delay)
            time.sleep(delay)
        raise TbaError(f"giving up on {path} after {self.cfg.max_retries} retries")

    @staticmethod
    def _write(f: Path, entry: dict) -> None:
        tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(entry), encoding="utf-8")
        tmp.replace(f)


def crawl(client: TbaClient, manifest, years: range, current_season: int) -> None:
    """Populate events + matches for `years`. Past seasons are cached forever; the current season
    is revalidated after `current_season_max_age_s`. Events already crawled in a past season are skipped."""
    from tqdm import tqdm

    for year in years:
        age = client.cfg.current_season_max_age_s if year >= current_season else None
        events = [e for e in client.get(f"/events/{year}", max_age_s=age)
                  if e.get("event_type") in client.cfg.event_types]
        done = {r[0] for r in manifest.query(
            "SELECT event_key FROM events WHERE year=? AND matches_crawled=1", (year,))}
        for e in events:
            manifest.upsert_event(e)
        todo = [e for e in events if year >= current_season or e["key"] not in done]
        for e in tqdm(todo, desc=f"crawl {year}", unit="event", leave=False):
            try:
                matches = client.get(f"/event/{e['key']}/matches", max_age_s=age)
            except TbaError as err:
                log.warning("skip %s: %s", e["key"], err)
                continue
            manifest.upsert_matches(e["key"], matches)
