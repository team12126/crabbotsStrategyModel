"""Sharing matches between Crabbots Scout users: sign-in, pull what others processed, push what this app processed.

Talks to Supabase's REST endpoints with `requests` and the public key only. Everything here is best effort: any network
problem is swallowed and retried later, and with sync off or nobody signed in the app behaves exactly as before.
Never sent: video, local paths, the Blue Alliance key (a bundle holds tracking results only, see app/bundle.py)."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
import shutil
import threading
import time
import uuid
from pathlib import Path

import requests

from app import bundle, settings
from app.library import MATCH_KEY, Library

URL = "https://ncfkxqxltzqreplpjbch.supabase.co"
KEY = "sb_publishable_-7CBEeMv4S5OKTbteen0Iw_ZEQ0PXkB"          # public: it is only allowed what row-level security allows
EVERY_S = 900                                                  # pull and flush the outbox this often
MAX_BYTES = 20_000_000                                          # the database refuses larger bundles too
MIN_QUALITY = 0.2                                               # ponytail: a flat floor; tune it once real shared data exists
NS = uuid.UUID("5c0b7a54-6d0e-4a9e-9a0c-0c7a5c0b7a54")
PATH = re.compile(r"\d{4}/[a-z0-9]+/[a-z0-9_]+/[0-9a-f-]{36}\.zip")


def pkce() -> tuple[str, str]:
    """(verifier, challenge): the challenge is the S256 of the verifier, as Supabase's sign-in expects."""
    verifier = secrets.token_urlsafe(48)
    return verifier, base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()


class Sync:
    def __init__(self, lib: Library, url: str = URL, key: str = KEY, every_s: float = EVERY_S):
        self.lib, self.url, self.key, self.every_s = lib, url.rstrip("/"), key, every_s
        self.outbox = lib.data / "app" / "outbox"
        self.index = lib.data / "app" / "network_index.json"       # match keys others have shared (the match list reads it)
        self.last = {"at": 0.0, "pulled": 0, "pushed": 0, "error": ""}
        self._pending: tuple[str, str] | None = None               # (PKCE verifier, team number the user asked for)
        self._queue: list[str] = []
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._closed = False

    # ---- the user's choices and who is signed in (settings.json, in the data folder) ----------------------------
    def _s(self) -> dict:
        return settings.load(self.lib.data)

    def sync_on(self) -> bool:
        return bool(self._s().get("net_sync")) and self.signed_in()

    def share_on(self) -> bool:
        return bool(self._s().get("net_share")) and self.signed_in()

    def signed_in(self) -> bool:
        return bool((self._s().get("net_session") or {}).get("refresh_token"))

    def status(self) -> dict:
        s, sess = self._s(), self._s().get("net_session") or {}
        return {"signed_in": self.signed_in(), "email": sess.get("email", ""), "team": sess.get("team"),
                "team_status": sess.get("team_status", ""), "sync": bool(s.get("net_sync")), "share": bool(s.get("net_share")),
                "last_at": self.last["at"], "pulled": self.last["pulled"], "pushed": self.last["pushed"],
                "error": self.last["error"], "outbox": len(list(self.outbox.glob("*.zip"))) if self.outbox.exists() else 0,
                "got_total": int(s.get("net_got") or 0), "sent_total": int(s.get("net_sent") or 0), "available": self._available()}

    def _available(self) -> int:
        """How many matches the network has (from the last pull)."""
        try:
            return len(json.loads(self.index.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return 0

    def _save_session(self, **changes) -> None:
        sess = {**(self._s().get("net_session") or {}), **changes}
        settings.save(self.lib.data, net_session=sess)

    def sign_out(self) -> None:
        settings.save(self.lib.data, net_session=None, net_sync=None, net_share=None, net_got=None, net_sent=None)

    # ---- sign-in (PKCE: the app opens the browser, Supabase sends the person back to /auth/callback) ---------------
    def begin_signin(self, redirect: str, email: str = "", team: int = 0, provider: str = "") -> str:
        """Start signing in: a link is mailed to `email` and "" is returned. `redirect` is http://localhost:<port>/auth/callback.
        (`provider` is kept so old callers still work; only the email link is supported.)"""
        if not 1 <= int(team) <= 99999:
            raise ValueError("Give your team number.")
        if provider:
            raise ValueError("Sign in with an email link.")
        verifier, challenge = pkce()
        self._pending = (verifier, str(int(team)))
        q = {"code_challenge": challenge, "code_challenge_method": "s256"}
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email or ""):
            raise ValueError("That does not look like an email address.")
        r = requests.post(f"{self.url}/auth/v1/otp", params={"redirect_to": redirect}, timeout=20,
                          headers={"apikey": self.key}, json={"email": email, "create_user": True, **q})
        if r.status_code >= 400:
            raise ValueError(_say(r, "The sign-in email could not be sent."))
        return ""

    def finish_signin(self, code: str) -> dict:
        """The browser came back to /auth/callback with a code. Raises ValueError if no sign-in was started or the code is wrong."""
        pending, self._pending = self._pending, None
        if not pending or not code:
            raise ValueError("No sign-in is waiting. Start it again from Settings.")
        verifier, team = pending
        r = requests.post(f"{self.url}/auth/v1/token", params={"grant_type": "pkce"}, timeout=20,
                          headers={"apikey": self.key}, json={"auth_code": code, "code_verifier": verifier})
        if r.status_code >= 400:
            raise ValueError(_say(r, "Sign-in was refused."))
        self._keep(r.json())
        name = (r.json().get("user") or {}).get("email", "").split("@")[0]
        got = self._call("POST", "/rest/v1/rpc/request_access", json={"team": int(team), "display_name": name})
        self._save_session(team=self._team_number(), team_status=got if isinstance(got, str) else "")
        return self.status()

    def _keep(self, tok: dict) -> None:
        self._save_session(access_token=tok["access_token"], refresh_token=tok["refresh_token"],
                           expires_at=time.time() + float(tok.get("expires_in") or 3600),
                           user_id=(tok.get("user") or {}).get("id") or self._s().get("net_session", {}).get("user_id", ""),
                           email=(tok.get("user") or {}).get("email") or self._s().get("net_session", {}).get("email", ""))

    def _token(self) -> str | None:
        """A valid access token, refreshed when about to expire. None when signed out or the network is down."""
        with self._lock:
            sess = self._s().get("net_session") or {}
            if not sess.get("refresh_token"):
                return None
            if sess.get("access_token") and sess.get("expires_at", 0) - 60 > time.time():
                return sess["access_token"]
            try:
                r = requests.post(f"{self.url}/auth/v1/token", params={"grant_type": "refresh_token"}, timeout=20,
                                  headers={"apikey": self.key}, json={"refresh_token": sess["refresh_token"]})
            except requests.RequestException:
                return None
            if r.status_code in (400, 401, 403):             # the refresh token is no good any more: sign out, no crash
                self.sign_out()
                return None
            if r.status_code >= 400:
                return None
            self._keep(r.json())
            return r.json()["access_token"]

    # ---- one authorised call ------------------------------------------------------------------------------------
    def _call(self, method: str, path: str, **kw):
        tok = self._token()
        if tok is None:
            raise requests.ConnectionError("not signed in")
        headers = {"apikey": self.key, "Authorization": f"Bearer {tok}", **kw.pop("headers", {})}
        r = requests.request(method, self.url + path, headers=headers, timeout=kw.pop("timeout", 30), **kw)
        if r.status_code >= 400:
            raise requests.HTTPError(f"{r.status_code} {r.text[:200]}", response=r)
        return r.json() if r.content and "json" in r.headers.get("Content-Type", "") else r

    def _team_number(self) -> int | None:
        rows = self._call("GET", "/rest/v1/profiles", params={"select": "team_number"})
        return rows[0]["team_number"] if rows else None

    def _team_status(self) -> str:
        rows = self._call("GET", "/rest/v1/teams", params={"select": "number,status"})
        return rows[0]["status"] if rows else ""

    # ---- pull ---------------------------------------------------------------------------------------------------
    def pull(self) -> int:
        """Download the best bundle of every match this computer does not have. Returns how many arrived."""
        rows, start = [], 0
        while True:                                         # ponytail: the whole index each time (one row a match); filter by date if it ever gets big
            page = self._call("GET", "/rest/v1/best_bundles",
                              params={"select": "id,match_key,sha256,storage_path,bytes", "order": "match_key"},
                              headers={"Range-Unit": "items", "Range": f"{start}-{start + 999}"})
            rows += page
            if len(page) < 1000:
                break
            start += 1000
        keys = [r["match_key"] for r in rows if MATCH_KEY.fullmatch(str(r["match_key"]))]
        self.index.parent.mkdir(parents=True, exist_ok=True)
        self.index.write_text(json.dumps(keys), encoding="utf-8")
        got = 0
        for r in rows:
            key = str(r["match_key"])
            if not MATCH_KEY.fullmatch(key) or int(key[:4]) not in self.lib.fields or self.lib.has_run(key):
                continue                                    # never overwrite a run, and only seasons this app can show
            if not PATH.fullmatch(str(r["storage_path"])) or not 0 < int(r["bytes"]) <= MAX_BYTES:
                continue
            try:
                got += self._fetch(key, r)
            except (requests.RequestException, ValueError, OSError):
                continue                                    # one bad bundle must not stop the rest
        return got

    def _fetch(self, key: str, r: dict) -> int:
        resp = self._call("GET", f"/storage/v1/object/authenticated/bundles/{r['storage_path']}", timeout=120)
        data = resp.content
        if len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != r["sha256"]:
            return 0                                        # damaged or swapped: write nothing
        tmp = self.lib.data / "app" / "tmp" / f"pull-{uuid.uuid4().hex}"
        tmp.mkdir(parents=True)
        try:
            (tmp / "b.zip").write_bytes(data)
            dest = bundle.unpack(tmp / "b.zip", tmp / "runs")
            if dest.name != key:
                return 0                                    # the bundle says it is another match than the index
            target = self.lib.run_dir(key)
            if self.lib.has_run(key):
                return 0
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                shutil.rmtree(target)                       # a half-made folder with no results
            dest.replace(target)
            return 1
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # ---- push ---------------------------------------------------------------------------------------------------
    def shareable(self, key: str) -> str:
        """"" when this run may be shared, else why not."""
        if not self.lib.has_run(key):
            return "no results"
        if self.lib.own(key) is not None:
            return "an uploaded video (it has no real match key)"
        meta = self.lib.meta(key)
        if meta.get("source") == "network":
            return "it came from the network"
        if int(key[:4]) not in self.lib.fields:
            return "unknown season"
        rows = self.lib._db("SELECT red_teams, blue_teams FROM matches WHERE match_key = ?", (key,)) if \
            (self.lib.data / "manifest.db").exists() else []
        if not rows:
            return "not in the match list, so its teams cannot be checked"
        sched = meta.get("schedule") or {}
        if (sorted(sched.get("red") or []), sorted(sched.get("blue") or [])) != (sorted(json.loads(rows[0]["red_teams"] or "[]")),
                                                                                 sorted(json.loads(rows[0]["blue_teams"] or "[]"))):
            return "its teams are not the real match's teams"
        if meta.get("space") != "field" or float(meta.get("calibrated_frac") or 0) <= 0:
            return "not placed on the field"
        return ""

    def push(self, key: str) -> bool:
        """Build the bundle and upload it; if that fails it waits in the outbox. Returns True when it is uploaded."""
        if self.shareable(key):
            return False
        self.outbox.mkdir(parents=True, exist_ok=True)
        zf = self.outbox / f"{key}.zip"
        shared = bundle.export(self.lib.run_dir(key), zf)
        if shared["quality"] < MIN_QUALITY:
            zf.unlink(missing_ok=True)
            return False
        return self._upload(zf)

    def _upload(self, zf: Path) -> bool:
        import zipfile
        data = zf.read_bytes()
        with zipfile.ZipFile(zf) as z:
            meta = json.loads(z.read("run_meta.json"))
        key, sha = meta["match_key"], hashlib.sha256(data).hexdigest()
        sess = self._s().get("net_session") or {}
        if not MATCH_KEY.fullmatch(key) or len(data) > MAX_BYTES or not sess.get("user_id") or not sess.get("team"):
            return False
        if sess.get("team_status") != "approved":
            return False
        bid = str(uuid.uuid5(NS, sess["user_id"] + sha))      # the same bundle always gets the same id, so a retry is safe
        path = f"{key[:4]}/{key.split('_')[0]}/{key}/{bid}.zip"
        row = {"id": bid, "match_key": key, "team_number": sess["team"], "pipeline": meta["pipeline"],
               "schema_version": meta["schema_version"], "app_version": meta["app_version"], "quality": meta["quality"],
               "fixed": bool(meta["fixed"]), "bytes": len(data), "sha256": sha, "storage_path": path}
        try:
            try:
                self._call("POST", "/rest/v1/bundles", json=row, headers={"Prefer": "return=minimal"})
            except requests.HTTPError as e:
                if e.response.status_code != 409:           # 409: this exact bundle is already there (an earlier try got that far)
                    raise
            try:
                self._call("POST", f"/storage/v1/object/bundles/{path}", data=data, timeout=120,
                           headers={"Content-Type": "application/zip"})
            except requests.HTTPError as e:
                if e.response.status_code not in (400, 409) or "Duplicate" not in e.response.text:
                    raise                                    # "Duplicate": the file is already uploaded
        except (requests.RequestException, OSError):
            return False                                    # stays in the outbox
        zf.unlink(missing_ok=True)
        return True

    def notify_done(self, key: str) -> None:
        """Called when a match finished processing: push it soon, on the sync thread."""
        if self.share_on():
            with self._lock:
                self._queue.append(key)
            self._wake.set()

    def flush(self) -> int:
        """Upload everything waiting: matches just processed, then what failed earlier."""
        with self._lock:
            keys, self._queue = self._queue, []
        sent = 0
        for key in keys:
            try:
                sent += self.push(key)
            except Exception:  # noqa: BLE001  (sharing must never disturb the app)
                pass
        for zf in sorted(self.outbox.glob("*.zip")) if self.outbox.exists() else []:
            try:
                sent += self._upload(zf)
            except Exception:  # noqa: BLE001
                pass
        return sent

    # ---- the background thread ----------------------------------------------------------------------------------
    def cycle(self) -> None:
        """One round: refresh who we are, push, pull. Never raises."""
        if not self.signed_in():
            return
        try:
            self._save_session(team=self._team_number(), team_status=self._team_status())
            if self._s().get("net_session", {}).get("team_status") != "approved":
                self.last.update(at=time.time(), error="Your team is not approved yet.")
                return
            pushed = self.flush() if self.share_on() else 0
            pulled = self.pull() if self.sync_on() else 0
            self.last.update(at=time.time(), pulled=pulled, pushed=pushed, error="")
            if pulled or pushed:
                s = self._s()
                settings.save(self.lib.data, net_got=int(s.get("net_got") or 0) + pulled, net_sent=int(s.get("net_sent") or 0) + pushed)
        except Exception as e:  # noqa: BLE001
            self.last.update(error="Could not reach the network." if isinstance(e, requests.RequestException) else f"{type(e).__name__}: {e}")

    def sync_now(self) -> None:
        self._wake.set()

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self) -> None:
        self._closed = True
        self._wake.set()

    def _loop(self) -> None:
        self._wake.wait(5)                                   # let the app finish starting
        while not self._closed:
            self._wake.clear()
            self.cycle()
            self._wake.wait(self.every_s)


def _say(r: requests.Response, fallback: str) -> str:
    try:
        d = r.json()
        return str(d.get("error_description") or d.get("msg") or d.get("message") or fallback)
    except ValueError:
        return fallback
