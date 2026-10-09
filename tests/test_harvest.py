import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from frctrack.config import Config, HarvestConfig, PathsConfig, TbaConfig
from frctrack.harvest import download as dl
from frctrack.harvest.manifest import Manifest, parse_match, parse_youtube_key
from frctrack.harvest.select import pick_event_matches, select_matches
from frctrack.harvest.tba import TbaClient


def tba_match(key="2025casj_qm1", videos=(("youtube", "abcDEF123?t=45"),), level="qm", n=1):
    return {
        "key": key, "event_key": key.split("_")[0], "comp_level": level, "set_number": 1, "match_number": n,
        "alliances": {"red": {"team_keys": ["frc254", "frc1678", "frc9999B"], "score": 100},
                      "blue": {"team_keys": ["frc1", "frc2", "frc3"], "score": 90}},
        "videos": [{"type": t, "key": k} for t, k in videos],
        "time": 1700000000, "actual_time": 1700000100, "predicted_time": None, "post_result_time": 1700000300,
    }


@pytest.fixture
def cfg(tmp_path):
    return Config(paths=PathsConfig(data=tmp_path / "data", runs=tmp_path / "runs"),
                  harvest=HarvestConfig(workers=1, ytdlp=replace(HarvestConfig().ytdlp, sleep_s=(0, 0))))


@pytest.fixture
def manifest(cfg):
    m = Manifest(cfg.manifest_path)
    yield m
    m.close()


def test_parse_youtube_key():
    assert parse_youtube_key("abc") == ("abc", 0.0)
    assert parse_youtube_key("abc?t=45") == ("abc", 45.0)
    assert parse_youtube_key("abc#t=1m5s") == ("abc", 65.0)
    assert parse_youtube_key("abc?t=1h2m3s") == ("abc", 3723.0)


def test_parse_match():
    r = parse_match(tba_match())
    assert r["year"] == 2025 and r["event_key"] == "2025casj"
    assert json.loads(r["red_teams"]) == [254, 1678, 9999]
    assert json.loads(r["blue_teams"]) == [1, 2, 3]
    assert (r["video_id"], r["video_offset_s"]) == ("abcDEF123", 45.0)
    assert r["actual_time"] == 1700000100
    assert parse_match(tba_match(videos=(("tba", "x.mp4"),)))["video_id"] is None


def test_upsert_preserves_download_state(manifest):
    manifest.upsert_event({"key": "2025casj", "year": 2025, "event_type": 0})
    manifest.upsert_matches("2025casj", [tba_match(), tba_match("2025casj_qm2", videos=(), n=2)])
    rows = {r["match_key"]: r for r in manifest.query("SELECT * FROM matches")}
    assert rows["2025casj_qm1"]["download_status"] == "pending"
    assert rows["2025casj_qm2"]["download_status"] == "no_video"
    manifest.update_match("2025casj_qm1", download_status="frames_done", frames_extracted=10)
    manifest.upsert_matches("2025casj", [tba_match(), tba_match("2025casj_qm2", n=2)])
    rows = {r["match_key"]: r for r in manifest.query("SELECT * FROM matches")}
    assert rows["2025casj_qm1"]["download_status"] == "frames_done"
    assert rows["2025casj_qm1"]["frames_extracted"] == 10
    assert rows["2025casj_qm2"]["download_status"] == "pending"   # gained a video
    assert manifest.query("SELECT matches_crawled FROM events")[0][0] == 1


class FakeResp:
    def __init__(self, status, body=None, etag=None):
        self.status_code, self._body, self.headers = status, body, {"ETag": etag} if etag else {}

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses, self.headers, self.calls = list(responses), {}, []

    def get(self, url, headers=None, timeout=None):
        self.calls.append(headers or {})
        return self.responses.pop(0)


def test_tba_cache_and_etag(tmp_path):
    s = FakeSession([FakeResp(200, [1, 2], etag='"e1"'), FakeResp(304), FakeResp(503), FakeResp(200, [3], etag='"e2"')])
    c = TbaClient(TbaConfig(req_per_s=1000, backoff_s=0.0), tmp_path, "key", session=s)
    assert c.get("/x") == [1, 2]
    assert c.get("/x") == [1, 2] and len(s.calls) == 1          # cached forever by default
    assert c.get("/x", max_age_s=0) == [1, 2]                  # revalidated -> 304
    assert s.calls[1] == {"If-None-Match": '"e1"'}
    assert c.get("/x", max_age_s=0) == [3]                     # 503 retried, then new body
    assert s.headers["X-TBA-Auth-Key"] == "key"


def test_pick_event_matches_spreads_quals_and_playoffs():
    rows = [{"match_key": f"e_qm{i}", "comp_level": "qm", "set_number": 1, "match_number": i} for i in range(1, 61)]
    rows += [{"match_key": f"e_sf{i}m1", "comp_level": "sf", "set_number": i, "match_number": 1} for i in range(1, 14)]
    picked = pick_event_matches(rows, HarvestConfig(max_matches_per_event=6, playoff_share=0.34))
    assert len(picked) == 6
    assert sum(k.startswith("e_qm") for k in picked) == 4
    assert picked[0] == "e_qm1" and "e_qm60" in picked


def _seed(manifest, n_events=3, n=10, year=2025):
    for e in range(n_events):
        ek = f"{year}ev{e}"
        manifest.upsert_event({"key": ek, "year": year, "event_type": 0})
        manifest.upsert_matches(ek, [tba_match(f"{ek}_qm{i}", videos=(("youtube", f"v{e}x{i}"),), n=i)
                                     for i in range(1, n + 1)])


def test_select_is_deterministic(manifest, cfg):
    _seed(manifest)
    hc = replace(cfg.harvest, years=(2025, 2025), max_events_per_season=2)
    a = select_matches(manifest, hc)
    sel_a = {r[0] for r in manifest.query("SELECT match_key FROM matches WHERE selected=1")}
    b = select_matches(manifest, hc)
    sel_b = {r[0] for r in manifest.query("SELECT match_key FROM matches WHERE selected=1")}
    assert a == b == {2025: 12} and sel_a == sel_b


@pytest.fixture
def fake_download(monkeypatch):
    calls = []

    def fetch(video_id, out_stem, cfg, offset_s=0.0, max_duration_s=0):
        calls.append(video_id)
        p = Path(str(out_stem) + ".mp4")
        p.write_bytes(b"x" * 100)
        return p, {}

    def extract(video, out_dir, fps, q, t_from=None, t_to=None):
        out_dir.mkdir(parents=True, exist_ok=True)
        import cv2
        for i in range(3):
            cv2.imwrite(str(out_dir / f"{i:06d}.jpg"), (np.random.rand(72, 128, 3) * 255).astype(np.uint8))
        return sorted(out_dir.glob("*.jpg"))

    monkeypatch.setattr(dl, "fetch_video", fetch)
    monkeypatch.setattr(dl, "extract_frames", extract)
    monkeypatch.setattr(dl, "probe", lambda v: {"width": 1280, "height": 720, "fps": 30.0, "duration": 160.0})
    return calls


def test_resume_skips_done_and_cleans_interrupted(manifest, cfg, fake_download):
    _seed(manifest, n_events=1, n=3)
    keys = ["2025ev0_qm1", "2025ev0_qm2", "2025ev0_qm3"]
    manifest.update_match(keys[0], download_status="frames_done")
    manifest.update_match(keys[1], download_status="downloading")      # simulated crash mid-download
    partial = dl.frames_dir(cfg.data, 2025, "2025ev0", keys[1])
    partial.mkdir(parents=True)
    (partial / "stale.jpg").write_bytes(b"")
    results = dl.Harvester(cfg, manifest).run(keys)
    assert sorted(r.match_key for r in results) == keys[1:]
    assert fake_download == ["v0x2", "v0x3"]
    assert not (partial / "stale.jpg").exists()
    rows = {r["match_key"]: r for r in manifest.query("SELECT * FROM matches")}
    assert all(rows[k]["download_status"] == "frames_done" for k in keys)
    assert rows[keys[1]]["frames_extracted"] == 3 and rows[keys[1]]["quality_tier"] in ("tier_a", "tier_c")
    assert len(manifest.query("SELECT * FROM frames WHERE match_key=?", (keys[1],))) == 3
    fake_download.clear()
    assert dl.Harvester(cfg, manifest).run(keys) == [] and fake_download == []
    assert not list((cfg.data / ".cache" / "downloads").glob("*"))      # videos deleted (frames_only)


def test_budget_stops_downloads(manifest, cfg, fake_download):
    _seed(manifest, n_events=1, n=3)
    cfg = replace(cfg, harvest=replace(cfg.harvest, storage_budget_gb=0.0))
    results = dl.Harvester(cfg, manifest).run(["2025ev0_qm1", "2025ev0_qm2"])
    assert {r.status for r in results} == {"skipped_budget"} and fake_download == []


def test_keep_video_moves_file(manifest, cfg, fake_download):
    _seed(manifest, n_events=1, n=1)
    manifest.update_match("2025ev0_qm1", keep_video=1)
    [r] = dl.Harvester(cfg, manifest).run(["2025ev0_qm1"])
    assert r.status == "kept"
    assert dl.kept_video(cfg.data, "2025ev0_qm1").name == "2025ev0_qm1.mp4"


def test_bot_check_does_not_consume_attempts(manifest, cfg, monkeypatch):
    _seed(manifest, n_events=1, n=2)

    def blocked(*a, **k):
        raise RuntimeError("ERROR: [youtube] abc: Sign in to confirm you're not a bot. Use --cookies")

    monkeypatch.setattr(dl, "fetch_video", blocked)
    h = dl.Harvester(cfg, manifest)
    results = h.run(["2025ev0_qm1", "2025ev0_qm2"])
    assert h.bot_blocked.is_set()
    assert [r.status for r in results] == ["bot_check"]          # stops feeding after the first block
    rows = {r["match_key"]: r for r in manifest.query("SELECT * FROM matches")}
    assert rows["2025ev0_qm1"]["download_status"] == "pending" and rows["2025ev0_qm1"]["attempts"] == 0
