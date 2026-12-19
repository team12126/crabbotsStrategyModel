"""Sharing, against a fake Supabase on this computer: no real network, no real account."""
import hashlib
import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from app import bundle, settings
from app.library import Library
from app.sync import Sync, pkce
from app.test_bundle import KEY, _run
from frctrack.calibration.field import load_field

USER = "11111111-1111-1111-1111-111111111111"


class Fake:
    """What the server holds, and every request it was sent."""

    def __init__(self):
        self.seen, self.bundles, self.files, self.rows = [], [], {}, []
        self.challenge, self.status, self.fail = "", "approved", 0          # fail: answer this many requests with 500

    def best(self):
        return [{k: b[k] for k in ("id", "match_key", "sha256", "storage_path", "bytes")} for b in self.bundles]


@pytest.fixture
def fake():
    state = Fake()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _reply(self, code, body=b"", ctype="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _go(self, method):
            u = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            state.seen.append({"method": method, "path": u.path, "q": q, "headers": dict(self.headers), "body": raw})
            if state.fail > 0:
                state.fail -= 1
                return self._reply(500, {"message": "boom"})
            js = json.loads(raw) if raw and "json" in self.headers.get("Content-Type", "") else {}
            p = u.path
            if p == "/auth/v1/otp":
                state.challenge = js["code_challenge"]
                return self._reply(200, {})
            if p == "/auth/v1/token" and q["grant_type"] == "pkce":
                ok = js["auth_code"] == "good" and hashlib.sha256(js["code_verifier"].encode()).digest() and \
                    pkce_ok(js["code_verifier"], state.challenge)
                if not ok:
                    return self._reply(400, {"error_description": "bad code"})
                return self._reply(200, {"access_token": "A1", "refresh_token": "R1", "expires_in": 3600,
                                         "user": {"id": USER, "email": "sam@example.com"}})
            if p == "/auth/v1/token":
                if js["refresh_token"] != "R1":
                    return self._reply(400, {"error_description": "invalid refresh token"})
                return self._reply(200, {"access_token": "A2", "refresh_token": "R1", "expires_in": 3600,
                                         "user": {"id": USER, "email": "sam@example.com"}})
            if self.headers.get("Authorization", "")[7:] not in ("A1", "A2"):
                return self._reply(401, {"message": "no"})
            if p == "/rest/v1/rpc/request_access":
                state.rows.append(js)
                return self._reply(200, state.status)
            if p == "/rest/v1/profiles":
                return self._reply(200, [{"team_number": 12126}])
            if p == "/rest/v1/teams":
                return self._reply(200, [{"number": 12126, "status": state.status}])
            if p == "/rest/v1/best_bundles":
                return self._reply(200, state.best())
            if p == "/rest/v1/bundles" and method == "POST":
                if any(b["match_key"] == js["match_key"] and b["sha256"] == js["sha256"] for b in state.bundles):
                    return self._reply(409, {"message": "duplicate key"})
                state.bundles.append(js)
                return self._reply(201)
            if p.startswith("/storage/v1/object/authenticated/bundles/"):
                name = p[len("/storage/v1/object/authenticated/bundles/"):]
                return self._reply(200, state.files[name], "application/zip") if name in state.files else self._reply(404, {})
            if p.startswith("/storage/v1/object/bundles/") and method == "POST":
                name = p[len("/storage/v1/object/bundles/"):]
                if name in state.files:
                    return self._reply(400, {"message": "Duplicate"})
                state.files[name] = raw
                return self._reply(200, {"Key": name})
            self._reply(404, {})

        def do_GET(self):
            self._go("GET")

        def do_POST(self):
            self._go("POST")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{srv.server_port}"
    yield state
    srv.shutdown()


def pkce_ok(verifier: str, challenge: str) -> bool:
    import base64
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode() == challenge


def make_lib(root: Path) -> Library:
    lib = Library.__new__(Library)
    lib.data, lib.runs, lib._cache = root, root / "runs", {}
    lib.fields = {2026: load_field(Path(__file__).resolve().parents[1] / "config" / "fields", 2026, "2026.yaml")}
    lib.auto_s = {2026: 20.0}
    lib.runs.mkdir(parents=True, exist_ok=True)
    return lib


def manifest(lib: Library, red=(111, 2, 3), blue=(4, 5, 6)):
    con = sqlite3.connect(lib.data / "manifest.db")
    con.execute("create table matches (match_key text, event_key text, comp_level text, set_number int, match_number int, "
                "red_teams text, blue_teams text, video_id text)")
    con.execute("insert into matches values (?, '2026test', 'qm', 1, 1, ?, ?, 'x')", (KEY, json.dumps(red), json.dumps(blue)))
    con.commit()
    con.close()


def signed_in(lib: Library, **extra):
    settings.save(lib.data, net_sync=True, net_share=True, net_session={
        "access_token": "A1", "refresh_token": "R1", "expires_at": time.time() + 3000, "user_id": USER, "email": "sam@example.com",
        "team": 12126, "team_status": "approved", **extra})


def sync(lib, fake) -> Sync:
    return Sync(lib, fake.url, "PUBLIC")


def shared_bundle(tmp_path, fake, key=KEY):
    """Put a match on the fake server as another user's accepted bundle."""
    zf = tmp_path / "other.zip"
    bundle.export(_run(tmp_path / "other"), zf)
    data = zf.read_bytes()
    bid = "22222222-2222-2222-2222-222222222222"
    path = f"2026/2026test/{key}/{bid}.zip"
    fake.files[path] = data
    fake.bundles.append({"id": bid, "match_key": key, "sha256": hashlib.sha256(data).hexdigest(), "storage_path": path,
                         "bytes": len(data), "pipeline": "p", "schema_version": 1, "app_version": "1", "quality": 0.9, "fixed": False})
    return data


# ---- off, signed out, offline -------------------------------------------------------------------------------------
def test_signed_out_or_off_makes_no_request(tmp_path, fake):
    lib = make_lib(tmp_path)
    s = sync(lib, fake)
    s.cycle()
    s.notify_done(KEY)
    s.flush()
    assert fake.seen == [] and not s.status()["signed_in"]
    signed_in(lib)
    settings.save(lib.data, net_sync=None, net_share=None)         # signed in, both switches off
    s.cycle()
    assert not [r for r in fake.seen if "best_bundles" in r["path"] or "bundles" == r["path"].split("/")[-1]]


def test_server_errors_are_swallowed_and_nothing_is_written(tmp_path, fake):
    lib = make_lib(tmp_path)
    signed_in(lib)
    shared_bundle(tmp_path, fake)
    fake.fail = 100
    s = sync(lib, fake)
    s.cycle()                                                      # must not raise
    assert not lib.has_run(KEY) and s.status()["error"]
    s2 = Sync(lib, "http://127.0.0.1:1", "PUBLIC")                 # nothing listens there
    s2.cycle()
    assert s2.status()["error"] and not lib.has_run(KEY)


# ---- pull ---------------------------------------------------------------------------------------------------------
def test_pull_unpacks_a_shared_match(tmp_path, fake):
    lib = make_lib(tmp_path / "me")
    signed_in(lib)
    shared_bundle(tmp_path, fake)
    s = sync(lib, fake)
    s.cycle()
    assert lib.has_run(KEY) and lib.meta(KEY)["source"] == "network"
    assert json.loads(s.index.read_text()) == [KEY] and s.status()["pulled"] == 1
    assert s.shareable(KEY) == "it came from the network"          # and so it is never pushed back
    assert not [r for r in fake.seen if r["path"] == "/rest/v1/bundles"]


def test_pull_never_overwrites_a_local_run(tmp_path, fake):
    lib = make_lib(tmp_path / "me")
    _run(lib.runs)
    before = (lib.runs / KEY / "tracks.parquet").read_bytes()
    signed_in(lib)
    shared_bundle(tmp_path, fake)
    sync(lib, fake).pull()
    assert (lib.runs / KEY / "tracks.parquet").read_bytes() == before and "source" not in lib.meta(KEY)


def test_a_damaged_download_writes_nothing(tmp_path, fake):
    lib = make_lib(tmp_path / "me")
    signed_in(lib)
    shared_bundle(tmp_path, fake)
    path = fake.bundles[0]["storage_path"]
    fake.files[path] = fake.files[path][:-20] + b"x" * 20           # same size, wrong content
    assert sync(lib, fake).pull() == 0
    assert not (lib.runs / KEY).exists() and not list((lib.data / "app" / "tmp").glob("pull-*"))


def test_an_index_row_cannot_point_outside(tmp_path, fake):
    lib = make_lib(tmp_path / "me")
    signed_in(lib)
    shared_bundle(tmp_path, fake)
    fake.bundles[0]["storage_path"] = "../../../etc/x.zip"
    fake.bundles.append({**fake.bundles[0], "match_key": "../evil", "storage_path": "2026/a/b/" + "0" * 36 + ".zip"})
    assert sync(lib, fake).pull() == 0 and not (tmp_path / "evil").exists()


def test_a_bundle_for_another_match_than_listed_is_dropped(tmp_path, fake):
    lib = make_lib(tmp_path / "me")
    signed_in(lib)
    shared_bundle(tmp_path, fake)
    fake.bundles[0]["match_key"] = "2026test_qm2"                   # the index says qm2, the bundle inside is qm1
    assert sync(lib, fake).pull() == 0 and not lib.has_run("2026test_qm2") and not lib.has_run(KEY)


def test_only_seasons_the_app_can_show(tmp_path, fake):
    lib = make_lib(tmp_path / "me")
    signed_in(lib)
    shared_bundle(tmp_path, fake)
    fake.bundles[0]["match_key"] = "2019test_qm1"
    assert sync(lib, fake).pull() == 0


# ---- push ---------------------------------------------------------------------------------------------------------
def test_push_uploads_a_real_match_and_leaks_nothing(tmp_path, fake):
    lib = make_lib(tmp_path / "me")
    _run(lib.runs)
    manifest(lib)
    settings.save(lib.data, tba_key="K" * 64)
    signed_in(lib)
    s = sync(lib, fake)
    s.notify_done(KEY)
    assert s.flush() == 1
    row = fake.bundles[0]
    assert row["match_key"] == KEY and row["team_number"] == 12126 and "status" not in row and "user_id" not in row
    assert fake.files[row["storage_path"]] and not list(s.outbox.glob("*.zip"))
    wire = b"".join(r["body"] + json.dumps(r["headers"]).encode() + r["path"].encode() for r in fake.seen)
    for secret in (b"Someone", b"C:/Users", b"K" * 64, b"x.mp4", str(tmp_path).encode().replace(b"\\", b"\\\\")):
        assert secret not in wire
    assert all(r["headers"].get("apikey") == "PUBLIC" for r in fake.seen)


def test_push_again_is_harmless(tmp_path, fake):
    lib = make_lib(tmp_path / "me")
    _run(lib.runs)
    manifest(lib)
    signed_in(lib)
    s = sync(lib, fake)
    assert s.push(KEY) and s.push(KEY)                              # the second finds the row and the file already there
    assert len(fake.bundles) == 1 and len(fake.files) == 1


def test_push_skips_what_must_not_be_shared(tmp_path, fake):
    lib = make_lib(tmp_path / "me")
    _run(lib.runs)
    signed_in(lib)
    s = sync(lib, fake)
    assert "match list" in s.shareable(KEY)                         # no manifest: teams cannot be checked
    manifest(lib, red=(1, 2, 3))
    assert "teams" in s.shareable(KEY)                              # schedule differs from the real match
    (lib.data / "manifest.db").unlink()
    manifest(lib)
    assert s.shareable(KEY) == ""
    (lib.data / "app" / "own").mkdir(parents=True)
    (lib.data / "app" / "own" / f"{KEY}.json").write_text(json.dumps({"name": "x", "year": 2026, "red": [], "blue": []}))
    assert "uploaded" in s.shareable(KEY)                           # an uploaded video has no real key
    assert not s.push(KEY) and fake.bundles == []


def test_failed_push_waits_in_the_outbox_and_is_retried(tmp_path, fake):
    lib = make_lib(tmp_path / "me")
    _run(lib.runs)
    manifest(lib)
    signed_in(lib)
    s = sync(lib, fake)
    fake.fail = 100
    assert not s.push(KEY) and [p.name for p in s.outbox.glob("*.zip")] == [f"{KEY}.zip"]
    fake.fail = 0
    s.cycle()
    assert not list(s.outbox.glob("*.zip")) and len(fake.bundles) == 1


def test_unapproved_team_pushes_and_pulls_nothing(tmp_path, fake):
    lib = make_lib(tmp_path / "me")
    _run(lib.runs)
    manifest(lib)
    signed_in(lib)
    shared_bundle(tmp_path / "x", fake, key="2026test_qm9")
    fake.status = "pending"
    s = sync(lib, fake)
    s.cycle()
    assert len(fake.bundles) == 1 and not lib.has_run("2026test_qm9") and "approved" in s.status()["error"]


# ---- sign-in ------------------------------------------------------------------------------------------------------
def test_pkce_pair_is_valid_and_fresh():
    v, c = pkce()
    assert pkce_ok(v, c) and 43 <= len(v) <= 128 and pkce()[0] != v


def test_sign_in_stores_tokens_and_asks_for_the_team(tmp_path, fake):
    lib = make_lib(tmp_path)
    s = sync(lib, fake)
    assert s.begin_signin("http://localhost:1/auth/callback", email="sam@example.com", team=12126) == ""
    assert fake.seen[0]["q"]["redirect_to"] == "http://localhost:1/auth/callback"
    st = s.finish_signin("good")
    assert st["signed_in"] and st["team"] == 12126 and st["team_status"] == "approved"
    assert fake.rows == [{"team": 12126, "display_name": "sam"}]
    assert settings.load(lib.data)["net_session"]["refresh_token"] == "R1"
    assert not settings.load(lib.data).get("net_sync") and not settings.load(lib.data).get("net_share")   # sharing starts off


def test_callback_without_a_started_sign_in_or_with_a_wrong_code_is_refused(tmp_path, fake):
    lib = make_lib(tmp_path)
    s = sync(lib, fake)
    with pytest.raises(ValueError):
        s.finish_signin("good")                                     # nobody started a sign-in
    s.begin_signin("http://localhost:1/auth/callback", email="sam@example.com", team=12126)
    with pytest.raises(ValueError):
        s.finish_signin("forged")
    assert not s.signed_in()
    with pytest.raises(ValueError):                                 # the attempt is spent: it cannot be replayed
        s.finish_signin("good")


def test_only_the_email_link_signs_in_and_bad_input_is_refused(tmp_path, fake):
    s = sync(make_lib(tmp_path), fake)
    with pytest.raises(ValueError):                                 # Google is not offered
        s.begin_signin("http://localhost:1/auth/callback", team=12126, provider="google")
    assert fake.seen == []
    with pytest.raises(ValueError):
        s.begin_signin("http://localhost:1/auth/callback", email="not an email", team=12126)
    with pytest.raises(ValueError):
        s.begin_signin("http://localhost:1/auth/callback", email="a@b.co", team=0)


def test_expired_token_is_refreshed_and_a_dead_refresh_signs_out(tmp_path, fake):
    lib = make_lib(tmp_path)
    signed_in(lib, expires_at=time.time() - 5)
    s = sync(lib, fake)
    assert s._token() == "A2" and settings.load(lib.data)["net_session"]["access_token"] == "A2"
    signed_in(lib, expires_at=time.time() - 5, refresh_token="dead")
    assert s._token() is None and not s.signed_in()                 # signed out cleanly, no crash
    assert "net_sync" not in settings.load(lib.data)


def test_network_down_during_refresh_keeps_the_sign_in(tmp_path, fake):
    lib = make_lib(tmp_path)
    signed_in(lib, expires_at=time.time() - 5)
    s = Sync(lib, "http://127.0.0.1:1", "PUBLIC")
    assert s._token() is None and s.signed_in()


def test_status_never_contains_a_token(tmp_path, fake):
    lib = make_lib(tmp_path)
    signed_in(lib)
    assert "A1" not in json.dumps(sync(lib, fake).status()) and "R1" not in json.dumps(sync(lib, fake).status())
