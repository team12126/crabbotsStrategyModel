"""The Supabase rules in network/sql, run against a real Postgres: who sees what, who may write, how bundles rank.
Needs `pip install pgserver psycopg2-binary`; skipped where they are missing."""
import tempfile
import uuid
from pathlib import Path

import pytest

pgserver = pytest.importorskip("pgserver")
psycopg2 = pytest.importorskip("psycopg2")
import psycopg2.extras
psycopg2.extras.register_uuid()

SQL = Path(__file__).resolve().parents[1] / "network" / "sql"
SHA = "a" * 64


@pytest.fixture(scope="module")
def db():
    server = pgserver.get_server(tempfile.mkdtemp())
    conn = psycopg2.connect(server.get_uri())
    conn.autocommit = True
    cur = conn.cursor()
    for f in [Path(__file__).with_name("network_stub.sql"), *sorted(SQL.glob("0*.sql"))]:
        cur.execute(f.read_text(encoding="utf-8"))
    yield conn
    conn.close()
    server.cleanup()


class Db:
    """Run statements as the database owner (fixtures) or as a signed-in user, like the app's public key does."""
    def __init__(self, conn):
        self.cur = conn.cursor()

    def admin(self, sql, *args):
        self.cur.execute("reset role")
        self.cur.execute("select set_config('request.jwt.claim.sub', '', false)")
        self.cur.execute(sql, args)
        return self.cur.fetchall() if self.cur.description else None

    def user(self, uid, sql, *args):
        self.admin("select 1")
        self.cur.execute("select set_config('request.jwt.claim.sub', %s, false)", (str(uid),))
        self.cur.execute("set role authenticated")
        try:
            self.cur.execute(sql, args)
            return self.cur.fetchall() if self.cur.description else None
        finally:
            self.cur.execute("reset role")

    def person(self, team=None, role="member"):
        uid = self.admin("insert into auth.users default values returning id")[0][0]
        if team:
            self.user(uid, "select request_access(%s, 'x')", team)
            if role == "admin":
                self.admin("update profiles set role='admin' where user_id=%s", uid)
        return uid

    def bundle(self, uid, team, key, pipeline="p1", quality=0.9, status="accepted", age_h=0):
        i = uuid.uuid4()
        self.admin("insert into bundles (id, match_key, user_id, team_number, pipeline, schema_version, app_version, quality,"
                   " bytes, sha256, storage_path, status, created_at) values (%s,%s,%s,%s,%s,1,'1',%s,5000,%s,%s,%s,"
                   " now() - make_interval(hours => %s))", i, key, uid, team, pipeline, quality, uuid.uuid4().hex * 2,
                   f"2026/e/{key}/{i}.zip", status, age_h)
        return i


@pytest.fixture
def d(db):
    out = Db(db)
    out.admin("truncate bundles, profiles, teams, matches, pipelines, audit, storage.objects cascade")
    return out


def test_only_approved_teams_read_shared_data(d):
    admin, sam, stranger = d.person(12126, "admin"), d.person(12126), d.person(401)
    d.bundle(admin, 12126, "2026a_qm1")
    assert d.user(sam, "select count(*) from best_bundles") == [(0,)]                # pending team: nothing
    d.user(admin, "select set_team_status(12126, 'approved')")
    assert d.user(sam, "select count(*) from best_bundles") == [(1,)]                # the whole team gets in at once
    assert d.user(stranger, "select count(*) from best_bundles") == [(0,)]           # another pending team
    d.user(admin, "select set_team_status(12126, 'blocked')")
    assert d.user(sam, "select count(*) from best_bundles") == [(0,)]                # blocked: bundles hidden
    d.user(admin, "select set_team_status(12126, 'approved')")
    assert d.user(sam, "select count(*) from best_bundles") == [(1,)]                # and back
    assert [r[0] for r in d.admin("select action from audit order by id")] == ["team_approved", "team_blocked", "team_approved"]


def test_nobody_but_admins_changes_status(d):
    admin, sam = d.person(12126, "admin"), d.person(12126)
    with pytest.raises(Exception, match="admins only"):
        d.user(sam, "select set_team_status(12126, 'approved')")
    b = d.bundle(sam, 12126, "2026a_qm1", status="pending")
    d.admin("update teams set status='approved'")
    d.user(sam, "update bundles set status='accepted' where id=%s", b)               # row security: changes nothing
    assert d.admin("select status from bundles")[0][0] == "pending"
    d.user(admin, "update bundles set status='accepted' where id=%s", b)
    assert d.admin("select status from bundles")[0][0] == "accepted"


def test_upload_rules(d):
    sam = d.person(12126)
    d.admin("update teams set status='approved'")
    path = lambda i: f"2026/e/2026a_qm1/{i}.zip"
    cols = "id, match_key, team_number, pipeline, schema_version, app_version, quality, bytes, sha256, storage_path"
    row = lambda i, sha, **kw: (i, "2026a_qm1", kw.get("team", 12126), "p", 1, "1", 0.5, 5000, sha, kw.get("path", path(i)))
    marks = ", ".join(["%s"] * 10)
    ins = lambda col="", val="": f"insert into bundles ({cols}{col}) values ({marks}{val})"
    i = uuid.uuid4()
    d.user(sam, ins(), *row(i, SHA))                                          # own row; user_id is auth.uid()
    assert d.admin("select status, user_id from bundles")[0] == ("pending", sam)
    j = uuid.uuid4()
    with pytest.raises(Exception):                                                     # naming another user, or a status
        d.user(sam, ins(", user_id", ", gen_random_uuid()"), *row(j, "b" * 64))
    with pytest.raises(Exception):
        d.user(sam, ins(", status", ", 'accepted'"), *row(j, "c" * 64))
    with pytest.raises(Exception):
        d.user(sam, ins(), *row(j, "d" * 64, path="2026/e/other/x.zip"))      # a path that is not its own
    with pytest.raises(Exception):
        d.user(sam, ins(), *row(j, "e" * 64, team=401))                       # another team's number
    pending = d.person(401)
    with pytest.raises(Exception):
        d.user(pending, ins(), *row(j, "f" * 64, team=401))                   # a team not approved yet


def test_ranking_generation_then_quality_then_newer(d):
    a = d.person(12126)
    d.admin("update teams set status='approved'")
    d.admin("insert into pipelines values ('old', 1), ('new', 2)")
    d.bundle(a, 12126, "2026a_qm1", "old", 0.99)
    winner = d.bundle(a, 12126, "2026a_qm1", "new", 0.50)                              # newer pipeline beats higher quality
    d.bundle(a, 12126, "2026a_qm2", "new", 0.70, age_h=5)
    q = d.bundle(a, 12126, "2026a_qm2", "new", 0.80, age_h=9)                          # higher quality beats newer
    d.bundle(a, 12126, "2026a_qm3", "new", 0.80, age_h=9)
    t = d.bundle(a, 12126, "2026a_qm3", "new", 0.80, age_h=1)                          # tie goes to newer
    d.bundle(a, 12126, "2026a_qm3", "new", 0.99, status="rejected")                    # rejected never shows
    got = {r[0]: r[1] for r in d.user(a, "select match_key, id from best_bundles")}
    assert got == {"2026a_qm1": winner, "2026a_qm2": q, "2026a_qm3": t}


def test_files_only_for_accepted_bundles_of_approved_teams(d):
    admin, sam, stranger = d.person(12126, "admin"), d.person(12126), d.person(401)
    d.admin("update teams set status='approved' where number=12126")
    b = d.bundle(admin, 12126, "2026a_qm1", status="pending")
    path = d.admin("select storage_path from bundles")[0][0]
    d.admin("insert into storage.objects (bucket_id, name) values ('bundles', %s)", path)
    q = "select count(*) from storage.objects where bucket_id='bundles'"
    assert d.user(sam, q) == [(0,)] and d.user(admin, q) == [(1,)]                    # pending: only the owner/admin
    d.admin("update bundles set status='accepted' where id=%s", b)
    assert d.user(sam, q) == [(1,)] and d.user(stranger, q) == [(0,)]


def test_signup_reuses_team_and_cannot_hop(d):
    one, two = d.person(), d.person()
    assert d.user(one, "select request_access(12126, 'a')") == [("pending",)]
    assert d.user(two, "select request_access(12126, 'b')") == [("pending",)]
    assert d.admin("select count(*) from teams") == [(1,)]
    d.user(one, "select request_access(401, 'a')")                                     # asking for another team
    assert d.admin("select team_number from profiles where user_id=%s", one) == [(12126,)]
    assert d.user(one, "select count(*) from profiles") == [(1,)]                      # sees only itself


# ---- 005: the server check (database half) ------------------------------------------------------------------------
def _review(d, bundle, sha=SHA, red=(1, 2, 3), blue=(4, 5, 6), as_service=True):
    d.admin("select 1")
    d.cur.execute("set role service_role" if as_service else "set role authenticated")
    try:
        d.cur.execute("select review_bundle(%s, %s, %s, %s)", (bundle, sha, list(red), list(blue)))
        return d.cur.fetchone()[0]
    finally:
        d.cur.execute("reset role")


def _pending(d):
    sam = d.person(12126)
    d.admin("update teams set status='approved'")
    d.admin("insert into matches values ('2026a_qm1', '2026a', 2026, '{3,2,1}', '{4,5,6}')")      # order does not matter
    b = d.bundle(sam, 12126, "2026a_qm1", status="pending")
    d.admin("update bundles set sha256 = %s", SHA)
    return sam, b


def test_good_bundle_is_accepted_and_visible(d):
    sam, b = _pending(d)
    assert _review(d, b) == "accepted"
    assert d.user(sam, "select count(*) from best_bundles") == [(1,)]
    assert d.admin("select action from audit")[0][0] == "bundle_accepted"


@pytest.mark.parametrize("kw, why", [
    ({"sha": "b" * 64}, "hash"),
    ({"red": (1, 2, 9)}, "real match"),
    ({"blue": (4, 5)}, "three teams"),
])
def test_bad_bundles_are_rejected_with_a_reason(d, kw, why):
    sam, b = _pending(d)
    assert _review(d, b, **kw) == "rejected"
    status, reason = d.admin("select status, reject_reason from bundles")[0]
    assert status == "rejected" and why in reason
    assert d.user(sam, "select count(*) from best_bundles") == [(0,)]


def test_unknown_schema_version_is_rejected(d):
    sam, b = _pending(d)
    d.admin("update bundles set schema_version = 2")
    assert _review(d, b) == "rejected" and "schema" in d.admin("select reject_reason from bundles")[0][0]


def test_unlisted_match_waits_and_a_decided_bundle_is_left_alone(d):
    sam, b = _pending(d)
    d.admin("delete from matches")
    assert _review(d, b) == "pending" and d.admin("select status from bundles")[0][0] == "pending"
    d.admin("update bundles set status = 'rejected', reject_reason = 'admin said no'")
    assert _review(d, b) == "rejected" and d.admin("select reject_reason from bundles")[0][0] == "admin said no"


def test_only_the_service_key_can_review(d):
    sam, b = _pending(d)
    with pytest.raises(Exception, match="permission denied"):
        _review(d, b, as_service=False)
    d.admin("select 1")
    assert d.admin("select status from bundles")[0][0] == "pending"
    with pytest.raises(Exception, match="permission denied"):
        d.user(sam, "select review_bundle(%s, %s, '{1,2,3}', '{4,5,6}')", b, SHA)
