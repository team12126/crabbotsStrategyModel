"""The app's own logic: movement summaries, what it accepts as a match, and how it serves video."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.library import HZ, MATCH_KEY, Library, auto_path, hotspots, label_of, match_order, moving, segments, trips
from app.server import byte_range, clean
from frctrack.calibration.field import load_field


def test_labels_and_keys():
    assert label_of("2026cur_qm8") == "Qual 8"
    assert label_of("2026arc_f1m2") == "Final 1-2"
    assert MATCH_KEY.fullmatch("2025cmptx_sf11m1")
    for bad in ("../..", "2026cur_qm8/..", "2026cur", "2026cur_qm8 --out x"):
        assert not MATCH_KEY.fullmatch(bad)


def test_segments_split_at_holes_and_jumps():
    t = np.array([0, 0.2, 0.4, 3.0, 3.2, 3.4])
    xy = np.array([[0, 0], [0.1, 0], [0.2, 0], [0.3, 0], [0.4, 0], [9, 0]], float)
    assert [(s.start, s.stop) for s in segments(t, xy)] == [(0, 3), (3, 5)]


def test_one_drive_between_two_favourite_spots():
    t = np.arange(150) / HZ                                   # 10 s standing, 10 s driving 10 m, 10 s standing
    x = np.r_[np.full(50, 1.0), np.linspace(1, 11, 50), np.full(50, 11.0)]
    xy = np.c_[x, np.full(150, 4.0)]
    go = moving(t, xy)
    drives = trips(xy, go)
    assert len(drives) == 1 and drives[0][-1, 0] - drives[0][0, 0] > 8
    spots = hotspots(xy[~go], 16.5, 8.0)
    assert sorted(round(s["x"]) for s in spots) == [1, 11]
    assert hotspots(np.zeros((0, 2)), 16.5, 8.0) == []


def test_video_ranges():
    assert byte_range(None, 100) is None
    assert byte_range("bytes=10-19", 100) == (10, 19)
    assert byte_range("bytes=90-", 100) == (90, 99)
    assert byte_range("bytes=-5", 100) == (95, 99)
    with pytest.raises(ValueError):
        byte_range("bytes=200-", 100)


def test_numbers_browsers_refuse_become_null():
    assert clean({"a": float("nan"), "b": [1.5, float("inf")]}) == {"a": None, "b": [1.5, None]}


def test_autonomous_path_and_its_time_marks():
    t = np.arange(150) / HZ                                   # drives 6 m in 6 s, then stays
    xy = np.c_[np.clip(2 + t, 2, 8), np.full(150, 3.0)]
    a = auto_path(t, xy, 20.0)
    assert a["start"] == [2.0, 3.0] and 5.0 < a["distance_m"] < 6.5 and a["seen_s"] == 20.0
    assert [m["s"] for m in a["marks"]] == [5, 10, 15, 20] and a["marks"][0]["x"] == 7.0
    assert len(a["parts"]) == 1
    holed = auto_path(t[(t < 8) | (t > 12)], xy[(t < 8) | (t > 12)], 20.0)
    assert len(holed["parts"]) == 2                           # a gap is not drawn across
    assert auto_path(t[t > 6], xy[t > 6], 20.0)["start"] is None
    assert auto_path(t[:5], xy[:5], 20.0)["parts"] == []


def test_matches_sort_in_playing_order():
    keys = ["2026cur_sf1m1", "2026cur_qm10", "2026cur_qm9", "2026arc_f1m2"]
    assert sorted(keys, key=match_order) == ["2026arc_f1m2", "2026cur_qm9", "2026cur_qm10", "2026cur_sf1m1"]


def test_score_from_the_stream_counter_in_the_summary_and_rankings(tmp_path):
    field = load_field(Path(__file__).resolve().parents[1] / "config" / "fields", 2026, "2026.yaml")
    key = "2026test_qm1"
    run = tmp_path / key
    run.mkdir(parents=True)
    t = np.arange(0, 60, 0.1)
    pd.DataFrame({"frame": np.arange(len(t)), "match_time_s": t, "team": 111, "alliance": "red",
                  "x_m": 13.0 + np.sin(t), "y_m": 2.0, "pos_source": 0}).to_parquet(run / "tracks.parquet")
    (run / "run_meta.json").write_text(json.dumps({"space": "field", "schedule": {"red": [111, 2, 3], "blue": [4, 5, 6]},
                                                   "clock": {"auto_s": 20.0}}))
    lib = Library.__new__(Library)
    lib.runs, lib.fields, lib._cache, lib.auto_s = tmp_path, {2026: field}, {}, {2026: 20.0}
    assert lib.match_summary(key)["score"] is None                       # nothing read from the stream
    (run / "scores.csv").write_text("match_time_s,red,blue\n0,0,0\n8,10,0\n20,15,12\n40,35,12\n150,80,95\n")
    score = lib.match_summary(key)["score"]
    assert (score["red"], score["blue"]) == (80, 95) and score["auto"] == {"red": 15, "blue": 12}
    parts = {p["name"]: (p["red"], p["blue"]) for p in score["parts"]}
    assert parts["Auto"] == (15, 12) and parts["Shift 1"] == (20, 0) and parts["End game"] == (45, 83)
    assert sum(p["red"] for p in score["parts"]) == 80 and score["changes"]["blue"][-1] == 95
    lib.data = tmp_path                                                  # rankings and their spreadsheet
    ranks = lib.rankings(2026, "2026test")
    by = {r["team"]: r for r in ranks["teams"]}
    assert ranks["events"] == [{"key": "2026test", "matches": 1}] and len(by) == 6 and ranks["teams"][0]["team"] == 4
    assert (by[4]["points"], by[4]["auto"], by[4]["against"], by[4]["wins"], by[4]["won"]) == (95.0, 12.0, 80.0, 1, 1.0)
    assert (by[111]["points"], by[111]["losses"], by[111]["won"]) == (80.0, 1, 0.0)
    assert by[4]["distance_m"] is None and by[111]["distance_m"] > 0     # not followed: no figures made up
    sheet = lib.export_rankings(2026, "2026test").read_text().splitlines()
    assert sheet[0].startswith("team,matches,share_of_match_followed") and len(sheet) == 7
    auto = lib.movement(111, 2026, when="Auto")                          # one part of the match, one driver station
    later = lib.movement(111, 2026, when="Shift 1")
    assert auto["phases"][0] == "Auto" and auto["phases"][-1] == "End game" and later["matches"] == [key]
    assert np.isclose(np.sum(auto["heat"]), 20.0) and np.isclose(np.sum(later["heat"]), 25.0)
    assert lib.movement(111, 2026, station=1)["matches"] == [key] and lib.movement(111, 2026, station=2)["matches"] == []
    assert lib.movement(111, 2026, when="no such part")["when"] == ""


def test_own_video_start_time_and_path(tmp_path):
    from app.server import own_video, start_seconds

    assert start_seconds("") is None and start_seconds("  ") is None
    assert (start_seconds("65"), start_seconds("1:05"), start_seconds("12:00"), start_seconds("7.5")) == (65, 65, 720, 7.5)
    for bad in ("abc", "1:75", "-3", "1:2:3"):
        with pytest.raises(ValueError):
            start_seconds(bad)
    f = tmp_path / "my match.MOV"
    f.write_bytes(b"x")
    assert own_video(f' "{f}" ') == str(f)                    # pasted with quotes, as Windows copies a path
    (tmp_path / "notes.txt").write_text("x")
    for bad in ("", "match.mp4", str(tmp_path / "missing.mp4"), str(tmp_path / "notes.txt")):
        with pytest.raises(ValueError):
            own_video(bad)


def test_own_video_job_steps(tmp_path):
    from types import SimpleNamespace

    from app.jobs import Job, Jobs, failure_reason

    jobs = Jobs.__new__(Jobs)
    jobs.lib = SimpleNamespace(run_dir=lambda m: tmp_path / m, calibrated=lambda e: True,
                               cfg=SimpleNamespace(calibration=SimpleNamespace(keypoints="v3b")))
    job = Job(1, "2026test_qm1", False, True, source="C:/x.mov", start_s=12.0)
    assert jobs._commands(job, "add")[0][1] == ["add-video", "--match", "2026test_qm1", "--video", "C:/x.mov"]
    camera = jobs._commands(job, "camera")[0][1]
    assert camera[camera.index("--t") + 1] == "65"            # well into the match that starts at 12 s
    assert camera[camera.index("--keypoints") + 1] == "v3b"   # the camera model comes from the config
    track = jobs._commands(job, "track")[0][1]
    assert track[track.index("--match-start-s") + 1] == "12"
    assert "--match-start-s" not in jobs._commands(Job(2, "2026test_qm1", False, True), "track")[0][1]
    assert "enter when the match starts" in failure_reason("SystemExit: cannot read the match clock (x)", "track")


# ---- the home page, search, health, settings, first start --------------------------------------------------------
def _library(tmp_path, matches=("2026test_qm1", "2026test_qm2")):
    """A library over a folder with two finished matches and a small event list."""
    import sqlite3

    field = load_field(Path(__file__).resolve().parents[1] / "config" / "fields", 2026, "2026.yaml")
    con = sqlite3.connect(tmp_path / "manifest.db")
    con.execute("CREATE TABLE events(event_key TEXT PRIMARY KEY, year INT, name TEXT, start_date TEXT)")
    con.execute("CREATE TABLE matches(match_key TEXT PRIMARY KEY, event_key TEXT, comp_level TEXT, set_number INT, "
                "match_number INT, red_teams TEXT, blue_teams TEXT, video_id TEXT)")
    con.execute("INSERT INTO events VALUES ('2026test', 2026, 'Test Regional', '2026-03-01')")
    for i in range(1, 5):
        con.execute("INSERT INTO matches VALUES (?, '2026test', 'qm', 1, ?, '[111,2,3]', '[4,5,6]', 'vid')", (f"2026test_qm{i}", i))
    con.commit()
    con.close()
    t = np.arange(0, 60, 0.1)
    for n, key in enumerate(matches):
        run = tmp_path / key
        run.mkdir(parents=True)
        pd.DataFrame({"frame": np.arange(len(t)), "match_time_s": t, "team": 111, "alliance": "red",
                      "x_m": 13.0 + np.sin(t), "y_m": 2.0, "pos_source": 0}).to_parquet(run / "tracks.parquet")
        (run / "run_meta.json").write_text(json.dumps({"space": "field", "schedule": {"red": [111, 2, 3], "blue": [4, 5, 6]},
                                                       "clock": {"auto_s": 20.0}, "calibrated_frac": (0.95, 0.65)[n]}))
    lib = Library.__new__(Library)
    lib.runs, lib.fields, lib._cache, lib.auto_s, lib.data, lib.root = tmp_path, {2026: field}, {}, {2026: 20.0}, tmp_path, tmp_path
    return lib


def test_home_page_numbers_per_event_and_per_match(tmp_path):
    lib = _library(tmp_path)
    o = lib.overview()
    assert (o["matches"], o["events"], o["teams"], o["seasons"]) == (2, 1, 6, [2026])
    (e,) = o["event_list"]
    assert (e["key"], e["name"], e["processed"], e["total"], e["camera_ready"]) == ("2026test", "Test Regional", 2, 4, False)
    assert e["placed"] == 0.8                                  # the mean of 0.95 and 0.65
    q = {x["key"]: x for x in lib.quality()}
    assert q["2026test_qm1"]["followed"] == round(1 / 6, 3)    # one of six robots followed all the time; none of the others
    assert q["2026test_qm2"]["placed"] == 0.65 and not q["2026test_qm1"]["score_read"]


def test_home_page_still_works_without_an_event_list(tmp_path):
    lib = _library(tmp_path)
    (tmp_path / "manifest.db").unlink()
    (e,) = lib.overview()["event_list"]
    assert e["name"] == "2026test" and e["total"] is None      # shown by its code, no figure made up
    assert lib.search("test")["events"] == []


def test_search_finds_teams_matches_and_events(tmp_path):
    lib = _library(tmp_path)
    r = lib.search("11")
    assert [(t["team"], t["season"], t["matches"]) for t in r["teams"]] == [(111, 2026, 2)]
    assert [m["key"] for m in lib.search("qual 2")["matches"]] == ["2026test_qm2"]
    assert [e["key"] for e in lib.search("regional")["events"]] == ["2026test"]
    assert lib.search("  ") == {"teams": [], "matches": [], "events": []}
    assert lib.search("zzz") == {"teams": [], "matches": [], "events": []}


def test_health_names_what_is_missing(tmp_path):
    from types import SimpleNamespace as NS

    from app import health

    cfg = NS(detection=NS(weights="vH2+vA0", person_model="person/best.pt"), calibration=NS(keypoints="v3b"),
             identity=NS(ocr_model="v6", appearance_model="v2"))
    lib = NS(data=tmp_path, cfg=cfg)
    for rel in ("detector/vH2/best.pt", "detector/vA0/best.pt", "person/best.pt", "keypoints/v3b/best.pt", "appearance/v2/best.pt"):
        f = tmp_path / "models" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    got = {c["id"]: c for c in health.checks(lib, "RTX 5080")}
    assert got["detector-vH2"]["ok"] and got["camera-model"]["ok"] and got["gpu"]["detail"] == "RTX 5080"
    assert not got["bumper-reader"]["ok"] and got["bumper-reader"]["level"] == "needed"
    assert not got["manifest"]["ok"] and got["manifest"]["level"] == "advised"
    (tmp_path / "models" / "ocr" / "v6").mkdir(parents=True)
    (tmp_path / "models" / "ocr" / "v6" / "model.safetensors").write_bytes(b"x")
    assert {c["id"]: c for c in health.checks(lib, "")}["bumper-reader"]["ok"]
    assert not {c["id"]: c for c in health.checks(lib, "")}["gpu"]["ok"]


def test_settings_are_kept_in_the_data_folder_and_the_key_is_never_shown(tmp_path, monkeypatch):
    from app import settings

    monkeypatch.delenv("TBA_API_KEY", raising=False)
    assert settings.load(tmp_path) == {} and settings.tba_key(tmp_path) == ""
    settings.save(tmp_path, tba_key="abcdefghijklmnopqrstuvwx")
    assert settings.tba_key(tmp_path) == "abcdefghijklmnopqrstuvwx"
    assert settings.mask("abcdefghijklmnopqrstuvwx") == "…uvwx" and "abcdefgh" not in settings.mask("abcdefghijklmnopqrstuvwx")
    settings.save(tmp_path, tba_key=None)
    assert settings.load(tmp_path) == {}
    monkeypatch.delenv("SCOUT_LAUNCHER_FILE", raising=False)
    with pytest.raises(ValueError):                           # a development checkout takes its folder from config.yaml
        settings.set_data_folder(str(tmp_path / "elsewhere"))
    monkeypatch.setenv("SCOUT_LAUNCHER_FILE", str(tmp_path / "launcher" / "location.json"))
    assert settings.set_data_folder(str(tmp_path / "elsewhere")) == tmp_path / "elsewhere"
    assert json.loads((tmp_path / "launcher" / "location.json").read_text()) == {"data": str(tmp_path / "elsewhere")}
    with pytest.raises(ValueError):
        settings.set_data_folder("relative/path")


def test_first_start_copies_the_models_in_once(tmp_path):
    from app.seed import Seeder, pending

    root, data = tmp_path / "program", tmp_path / "data"
    (root / "seed" / "models" / "ocr" / "v6").mkdir(parents=True)
    (root / "seed" / "models" / "ocr" / "v6" / "model.safetensors").write_bytes(b"x" * 3000)
    (root / "seed" / "manifest.db").write_bytes(b"db")
    assert pending(tmp_path / "nothing", data) == []          # a development checkout has no seed
    s = Seeder(root, data)
    assert not s.finished and s.total == 3002
    s.start()
    s._thread.join(5)
    assert s.state()["done"] and s.state()["share"] == 1.0 and (data / "manifest.db").read_bytes() == b"db"
    assert (data / "models" / "ocr" / "v6" / "model.safetensors").stat().st_size == 3000
    assert Seeder(root, data).finished                        # the second start has nothing left to copy
    (data / "models" / "ocr" / "v6" / "model.safetensors").write_bytes(b"torn")     # a half-copied file is copied again
    assert [d.name for _, d, _ in pending(root, data)] == ["model.safetensors"]
    (data / "manifest.db").write_bytes(b"changed by a download")    # ... but never the event list the program has changed
    assert [d.name for _, d, _ in pending(root, data)] == ["model.safetensors"]


def test_server_answers_the_new_screens_and_refuses_odd_asset_names(tmp_path):
    import threading
    import urllib.error
    import urllib.request

    from app.server import make_server

    lib = _library(tmp_path)
    server = make_server(lib, jobs=None, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        def get(path):
            with urllib.request.urlopen(base + path, timeout=10) as r:
                return r.status, r.headers.get("Content-Type"), r.read()

        assert json.loads(get("/api/setup")[2])["done"] is True
        assert json.loads(get("/api/search?q=111")[2])["teams"][0]["team"] == 111
        assert len(json.loads(get("/api/quality")[2])) == 2
        status, kind, body = get("/assets/brand.png")
        assert (status, kind) == (200, "image/png") and body[:4] == b"\x89PNG"
        assert get("/assets/mark.png")[0] == 200
        assert b"Crabbots Scout" in get("/")[2]
        for bad in ("/assets/../server.py", "/assets/nothing.svg", "/assets/%2e%2e/ui.html"):
            with pytest.raises(urllib.error.HTTPError) as e:
                get(bad)
            assert e.value.code == 404
    finally:
        server.shutdown()


def test_the_logo_file_becomes_the_sidebar_logo_the_crab_and_the_icon(tmp_path):
    """A logo on a white ground, as it is handed over: the ground goes transparent, the eyes stay white, the crab is cut out."""
    import importlib.util

    from PIL import Image

    spec = importlib.util.spec_from_file_location("make_icon", Path(__file__).resolve().parents[1] / "scripts" / "make_icon.py")
    make_icon = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_icon)
    logo = Image.new("RGB", (480, 80), "white")
    crab = make_icon.drawn_picture(70)
    logo.paste(crab, (10, 5), crab)
    for i in range(4):                                         # four "letters" to the right of the crab
        letter = Image.new("RGB", (30, 40), make_icon.ORANGE)
        logo.paste(letter, (120 + 60 * i, 20))
    src = tmp_path / "logo.png"
    logo.save(src)
    assets = tmp_path / "assets"
    make_icon.from_logo(src, assets, tmp_path / "icon.ico")
    brand, mark = Image.open(assets / "brand.png"), Image.open(assets / "mark.png")
    assert brand.mode == "RGBA" and brand.getpixel((0, 0))[3] == 0                     # the ground is gone
    assert brand.width > 300 and brand.height < 80                                     # trimmed to the logo
    assert mark.size == (256, 256) and mark.getpixel((0, 0))[3] == 0
    orange = [mark.getpixel((x, y)) for x in range(0, 256, 8) for y in range(0, 256, 8) if mark.getpixel((x, y))[3] == 255]
    assert orange and sum(1 for p in orange if p[:3] == (255, 95, 0)) > 0.5 * len(orange)
    assert any(p[:3] == (255, 255, 255) for p in orange)                               # the eyes are still white
    from scipy import ndimage
    assert ndimage.label(np.asarray(mark)[..., 3] > 128)[1] <= 3                       # the crab (and its eyes), not four letters
    assert Image.open(tmp_path / "icon.ico").size[0] >= 16
    make_icon.from_drawing(assets, tmp_path / "icon.ico")
    assert not (assets / "brand.png").exists() and (assets / "mark.svg").read_text().startswith("<svg")


# ---- a video the user uploads: any video, a name they give, teams only if they know them -------------------------------
def test_an_upload_is_its_own_event_under_the_name_the_user_gave(tmp_path):
    lib = _library(tmp_path)
    key = lib.new_upload(2026, "  Practice   match 3 ", [], [])
    assert MATCH_KEY.fullmatch(key) and key.startswith("2026u") and key != lib.new_upload(2026, "x", [], [])
    assert lib.own(key)["name"] == "Practice match 3" and lib.label(key) == "Practice match 3"
    assert lib.label("2026test_qm1") == "Qual 1"               # a match of the directory keeps its usual label
    for name, year, red, blue in (("", 2026, [], []), ("x" * 81, 2026, [], []), ("a", 1999, [], []),
                                  ("a", 2026, [1, 2, 3], []), ("a", 2026, [1, 2, 3], [3, 4, 5]),
                                  ("a", 2026, [1, 2, 3], [4, 5, 100000])):
        with pytest.raises(ValueError):
            lib.new_upload(year, name, red, blue)


def test_an_upload_has_the_teams_that_were_typed_and_none_is_made_up_for_one_without(tmp_path):
    import pytest

    from frctrack.identity.schedule import get_schedule

    lib = _library(tmp_path)
    bare = lib.new_upload(2026, "Practice 3", [], [])
    named = lib.new_upload(2026, "Houston Qual 12", [254, 1114, 118], [971, 148, 1678])
    s = get_schedule(named, None, None, tmp_path)
    assert (s.red, s.blue) == ((254, 1114, 118), (971, 148, 1678))
    with pytest.raises(KeyError):              # its teams are read from the scoreboard first; never guessed
        get_schedule(bare, None, None, tmp_path)
    assert lib.label(bare) == "Practice 3" and lib.own(bare)["name"] == "Practice 3"


def test_the_upload_endpoint_takes_a_file_a_year_and_a_name(tmp_path):
    import threading
    import urllib.error
    import urllib.request

    from app.server import make_server

    class Jobs:
        added = []

        def add_own(self, key, source, start, thorough, video):
            self.added.append((key, source, start, thorough, video))
            return [7]

    lib = _library(tmp_path)
    jobs = Jobs()
    server = make_server(lib, jobs=jobs, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    video = tmp_path / "stream.mp4"
    video.write_bytes(b"x")

    def post(body):
        req = urllib.request.Request(base + "/api/upload", json.dumps(body).encode(), {"X-Scout": "1", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        status, out = post({"year": 2026, "name": "Practice 3", "path": str(video), "start": "1:05", "red": ["", "", ""],
                            "blue": ["", "", ""], "thorough": True, "video": False})
        assert status == 200 and out["added"] == [7] and MATCH_KEY.fullmatch(out["key"])
        assert jobs.added == [(out["key"], str(video), 65.0, True, False)]
        status, out = post({"year": 2026, "name": "With teams", "path": str(video), "red": ["254", "1114", "118"],
                            "blue": ["971", "148", "1678"]})
        assert status == 200 and lib.own(out["key"])["red"] == [254, 1114, 118]
        for bad in ({"year": 2026, "name": "", "path": str(video)}, {"year": 2026, "name": "x", "path": str(tmp_path / "no.mp4")},
                    {"year": 2026, "name": "x", "path": str(video), "red": ["1", "2", "3"], "blue": ["", "", ""]},
                    {"year": 2026, "name": "x", "path": str(video), "red": ["a", "2", "3"], "blue": ["4", "5", "6"]}):
            assert post(bad)[0] == 400
        assert len(jobs.added) == 2                                # nothing was queued for the refused ones
    finally:
        server.shutdown()


def test_an_upload_without_teams_first_has_its_teams_read_from_the_scoreboard(tmp_path):
    import itertools
    import threading

    from app.jobs import Jobs

    lib = _library(tmp_path)
    jobs = Jobs.__new__(Jobs)                     # the queue's list and lock only: no worker thread
    jobs.lib, jobs.items, jobs._wake, jobs._ids = lib, [], threading.Condition(), itertools.count(1)
    bare = lib.new_upload(2026, "No teams given", [], [])
    typed = lib.new_upload(2026, "Teams given", [254, 1114, 118], [971, 148, 1678])
    jobs.add_own(bare, "a.mp4", None, False, False)
    jobs.add_own(typed, "b.mp4", None, False, False)
    plans = {j.match: j.plan for j in jobs.items}
    assert plans[bare] == ["add", "teams", "camera", "track"]
    assert plans[typed] == ["add", "camera", "track"]
    label, args = jobs._commands(jobs.items[0], "teams")[0]
    assert args[:3] == ["read-teams", "--match", bare]
    jobs.add_own("2026test_qm1", "c.mp4", None, False, False)       # a match picked from the event list: teams come from its schedule
    assert jobs.items[-1].plan == ["add", "camera", "track"]
    assert {e["key"] for e in lib.events(2026, every=True)} >= {e["key"] for e in lib.events(2026)}


def test_a_teams_autonomous_is_drawn_as_it_was_played(tmp_path):
    field = load_field(Path(__file__).resolve().parents[1] / "config" / "fields", 2026, "2026.yaml")
    key = "2026test_qm1"
    run = tmp_path / key
    run.mkdir(parents=True)
    t = np.arange(0, 60, 0.1)
    pd.DataFrame({"frame": np.arange(len(t)), "match_time_s": t, "team": 111, "alliance": "red",
                  "x_m": 13.0 - 4.0 * np.minimum(t, 5) / 5, "y_m": 2.0, "pos_source": 0}).to_parquet(run / "tracks.parquet")
    (run / "run_meta.json").write_text(json.dumps({"space": "field", "schedule": {"red": [111, 2, 3], "blue": [4, 5, 6]},
                                                   "clock": {"auto_s": 20.0}}))
    lib = Library.__new__(Library)
    lib.runs, lib.fields, lib._cache, lib.auto_s, lib.data, lib.root = tmp_path, {2026: field}, {}, {2026: 20.0}, tmp_path, tmp_path
    got = lib.autonomous(111, 2026)
    mine = got["runs"][0]
    assert mine["alliance"] == "red" and np.allclose(mine["start"], [13.0, 2.0], atol=0.1)      # on the red side, as in the video
    assert mine["parts"][-1][-1][0] < mine["start"][0]                                             # it drove toward the middle
    assert np.allclose(got["routines"][0]["sides"]["red"][0], [13.0, 2.0], atol=0.2)               # the routine is shown where it was driven


def test_the_data_can_be_saved_as_plain_files_for_ones_own_charts(tmp_path):
    lib = _library(tmp_path)
    key = "2026test_qm1"
    (tmp_path / key / "scores.csv").write_text("match_time_s,red,blue\n0,0,0\n30,12,5\n")
    folder = lib.export_match(key)
    assert sorted(p.name for p in folder.iterdir()) == ["README.txt", "autonomous.csv", "positions.csv", "score.csv", "teams.csv"]
    pos = pd.read_csv(folder / "positions.csv")
    assert list(pos.columns) == ["match", "time_s", "team", "alliance", "x_m", "y_m"] and set(pos["team"]) == {111}
    assert pos["time_s"].is_monotonic_increasing and pos["x_m"].between(12, 14).all()          # as played: red robot on the red side
    assert list(pd.read_csv(folder / "score.csv").iloc[-1]) == [key, 30.0, 12, 5]
    assert pd.read_csv(folder / "teams.csv")["team"].tolist()[:1] == [111]
    assert "16.541" in (folder / "README.txt").read_text()                                      # the size of the field is written down
    both = lib.export_all()                                                                      # all matches in one set of files
    assert set(pd.read_csv(both / "positions.csv")["match"]) == {"2026test_qm1", "2026test_qm2"}
