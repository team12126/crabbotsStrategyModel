"""How sharing meets the rest of the app: the job queue, the library, the local server and the wording."""
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from app import bundle, settings
from app.jobs import Jobs
from app.server import make_server
from app.sync import Sync
from app.test_bundle import KEY, _run
from app.test_sync import make_lib, manifest, signed_in

ROOT = Path(__file__).resolve().parents[1]


def _jobs(tmp_path, pulled=()):
    lib = SimpleNamespace(data=tmp_path, run_dir=lambda m: tmp_path / m, calibrated=lambda e: True,
                          pulled=lambda m: m in pulled, label=lambda m: m)
    return Jobs(lib)


def _wait(cond, s=5.0):
    end = time.time() + s
    while time.time() < end and not cond():
        time.sleep(0.02)
    return cond()


def test_a_finished_job_tells_sharing_and_a_broken_hook_changes_nothing(tmp_path):
    jobs = _jobs(tmp_path)
    jobs._run = lambda job: setattr(job, "state", "done")
    seen = []
    jobs.on_done = seen.append
    jobs.add([KEY], False, False)
    assert _wait(lambda: seen == [KEY])
    jobs.clear_finished()

    def boom(_):
        raise RuntimeError("sharing broke")
    jobs.on_done = boom
    jobs.add(["2026test_qm2"], False, False)
    assert _wait(lambda: jobs.items and jobs.items[0].ended) and jobs.items[0].state == "done"
    jobs.shutdown()


def test_video_only_and_failed_jobs_do_not_share(tmp_path):
    jobs = _jobs(tmp_path)
    jobs._run = lambda job: setattr(job, "state", "failed")
    seen = []
    jobs.on_done = seen.append
    jobs.add([KEY], False, False)
    assert _wait(lambda: jobs.items[0].ended)
    jobs.clear_finished()
    jobs._run = lambda job: setattr(job, "state", "done")
    jobs.add(["2026test_qm2"], False, True, video_only=True)
    assert _wait(lambda: jobs.items[0].ended) and seen == []
    jobs.shutdown()


def test_add_skips_a_match_someone_shared_unless_asked_for_the_thorough_pass(tmp_path):
    jobs = _jobs(tmp_path, pulled=(KEY,))
    jobs._run = lambda job: setattr(job, "state", "done")
    assert jobs.add([KEY], False, False) == []
    assert len(jobs.add([KEY], True, False)) == 1                    # asking for the thorough pass is asking to redo it
    jobs.shutdown()


def test_library_marks_shared_matches(tmp_path):
    lib = make_lib(tmp_path)
    zf = tmp_path / "b.zip"
    bundle.export(_run(tmp_path / "src"), zf)
    manifest(lib)
    assert lib.matches("2026test")[0]["online"] is False and lib.online_keys() == set()
    (lib.data / "app").mkdir()
    (lib.data / "app" / "network_index.json").write_text(json.dumps([KEY]))
    row = lib.matches("2026test")[0]
    assert row["online"] and not row["done"] and not row["pulled"]      # downloadable
    bundle.unpack(zf, lib.runs)
    row = lib.matches("2026test")[0]
    assert row["done"] and row["pulled"] and not row["online"]          # have it, nothing to download
    info = lib.info(KEY)
    assert info["pulled"] and not info["video"] and not info["camera"]  # so the screen hides both


def test_a_local_run_is_not_marked_shared(tmp_path):
    lib = make_lib(tmp_path)
    _run(lib.runs)
    assert not lib.pulled(KEY) and not lib.info(KEY)["pulled"] and not lib.pulled("2026test_qm9")


def _serve(tmp_path, net):
    lib = make_lib(tmp_path)
    server = make_server(lib, SimpleNamespace(), 0, None, net)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return lib, server, f"http://127.0.0.1:{server.server_port}"


def _post(base, body):
    req = urllib.request.Request(base + "/api/network", json.dumps(body).encode(), {"X-Scout": "1", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_server_routes_for_sharing(tmp_path):
    lib = make_lib(tmp_path)
    net = Sync(lib, "http://127.0.0.1:1", "PUBLIC")
    _, server, base = _serve(tmp_path, net)
    signed_in(lib)
    st = json.loads(urllib.request.urlopen(base + "/api/network").read())
    assert st["signed_in"] and "A1" not in json.dumps(st) and "R1" not in json.dumps(st)
    assert _post(base, {"action": "set", "net_sync": False, "net_share": True})[1]["share"] is True
    assert settings.load(lib.data).get("net_sync") is None
    assert _post(base, {"action": "nope"})[0] == 400
    req = urllib.request.Request(base + "/api/network", b"{}", {"Content-Type": "application/json"})      # no X-Scout header
    try:
        urllib.request.urlopen(req)
        raise AssertionError("should refuse")
    except urllib.error.HTTPError as e:
        assert e.code == 403
    assert not _post(base, {"action": "signout"})[1]["signed_in"] and "net_session" not in settings.load(lib.data)
    server.shutdown()


def test_callback_without_a_started_sign_in_stores_nothing(tmp_path):
    net = Sync(make_lib(tmp_path), "http://127.0.0.1:1", "PUBLIC")
    lib, server, base = _serve(tmp_path, net)
    page = urllib.request.urlopen(base + "/auth/callback?code=<script>x</script>").read().decode()
    assert "did not work" in page and "<script>" not in page and not net.signed_in()
    server.shutdown()


def test_without_sharing_the_routes_are_harmless(tmp_path):
    _, server, base = _serve(tmp_path, None)
    assert json.loads(urllib.request.urlopen(base + "/api/network").read())["signed_in"] is False
    assert _post(base, {"action": "signin"})[0] == 400
    try:
        urllib.request.urlopen(base + "/auth/callback?code=x")
    except urllib.error.HTTPError as e:
        assert e.code == 404
    server.shutdown()


def test_sharing_is_off_until_chosen_and_wording_is_honest():
    assert not settings.load(Path("/nonexistent")).get("net_share")
    ui = (ROOT / "app" / "ui.html").read_text(encoding="utf-8")
    for f in ("app/ui.html", "app/README.md", "README.md", "packaging/README-WINDOWS.txt"):
        assert "nothing is uploaded" not in (ROOT / f).read_text(encoding="utf-8").lower(), f
    assert "VIDEOS NEVER LEAVE IT" in ui and 'id="net-share"' in ui


def test_no_secret_key_ships_in_the_app_or_the_admin_page():
    for f in [*(ROOT / "app").glob("*.py"), ROOT / "app" / "ui.html", ROOT / "network" / "admin" / "index.html"]:
        text = f.read_text(encoding="utf-8")
        if f.name == "test_network_app.py":
            continue
        assert "eyJ" not in text and "service_role" not in text and "sb_secret" not in text, f
    assert "sb_publishable_" in (ROOT / "app" / "sync.py").read_text(encoding="utf-8")
