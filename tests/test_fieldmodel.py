"""The real field in the 3D replay: fetching a season's model once, serving it, and telling the page about it."""
import io
import json
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

from frctrack.calibration.field import load_field
from frctrack.output import fieldmodel, viewer

FIELDS = Path(__file__).resolve().parents[1] / "config" / "fields"


class _Reply:
    def __init__(self, data: bytes):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _archive(prefix: str = "Field3d_2025FRCFieldWeldedV3/") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(prefix + "model.glb", b"glTF-the-field")
        z.writestr(prefix + "config.json", json.dumps({"rotations": [{"axis": "x", "degrees": 90}]}))
        z.writestr(prefix + "model_0.glb", b"a game piece")           # not needed: not kept
    return buf.getvalue()


def test_a_season_is_fetched_once_and_only_the_model_and_its_config_are_kept(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(fieldmodel.urllib.request, "urlopen", lambda url, timeout=0: calls.append(url) or _Reply(_archive()))
    assert not fieldmodel.has(tmp_path, 2025)
    assert fieldmodel.fetch(tmp_path, 2025)
    assert calls == [fieldmodel.BASE + "Field3d_2025FRCFieldWeldedV3.zip"]
    assert sorted(p.name for p in fieldmodel.folder(tmp_path, 2025).iterdir()) == ["config.json", "model.glb"]
    assert (fieldmodel.folder(tmp_path, 2025) / "model.glb").read_bytes() == b"glTF-the-field"
    assert fieldmodel.fetch(tmp_path, 2025) and len(calls) == 1                  # there already: no second download


def test_a_missing_connection_or_a_torn_archive_is_no_model_and_leaves_nothing(tmp_path, monkeypatch):
    def offline(url, timeout=0):
        raise OSError("offline")

    monkeypatch.setattr(fieldmodel.urllib.request, "urlopen", offline)
    assert not fieldmodel.fetch(tmp_path, 2026)
    assert fieldmodel.path_for(tmp_path, 2026, "model.glb") is None
    monkeypatch.setattr(fieldmodel.urllib.request, "urlopen", lambda url, timeout=0: _Reply(b"not a zip at all"))
    assert not fieldmodel.fetch(tmp_path, 2026)
    assert not fieldmodel.has(tmp_path, 2026)
    monkeypatch.setattr(fieldmodel.urllib.request, "urlopen", lambda url, timeout=0: _Reply(_zip_without_config()))
    assert not fieldmodel.fetch(tmp_path, 2026)                                   # a model without its config is no model
    assert not fieldmodel.has(tmp_path, 2026)


def _zip_without_config() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x/model.glb", b"only the model")
    return buf.getvalue()


def test_only_known_seasons_and_the_two_files_are_handed_out(tmp_path):
    folder = fieldmodel.folder(tmp_path, 2025)
    folder.mkdir(parents=True)
    (folder / "model.glb").write_bytes(b"m")
    (folder / "config.json").write_bytes(b"{}")
    assert fieldmodel.path_for(tmp_path, 2025, "model.glb", download=False) == folder / "model.glb"
    for year, name in ((2025, "../../secret"), (2025, "model_0.glb"), (2025, ""), (1999, "model.glb")):
        assert fieldmodel.path_for(tmp_path, year, name, download=False) is None


def test_the_page_is_told_where_each_seasons_model_is_only_when_it_is_served():
    field = load_field(FIELDS.parent, 2026, "fields/2026.yaml")
    with_url = viewer.field_models({2026: field}, None, "/field/")["2026"]
    assert with_url["model"] == "/field/2026/" and with_url["turn"] == fieldmodel.TURN and with_url["boxes"]
    assert "model" not in viewer.field_models({2026: field}, None)["2026"]         # a standalone file has only the shapes


def test_the_page_carries_the_loaders_for_the_model(tmp_path):
    for name, _ in viewer.THREE_JS:
        (tmp_path / name).write_text(f"/* {name} */", encoding="utf-8")
    html = viewer.page({}, tmp_path)
    assert "GLTFLoader-r128.js" in html and "BufferGeometryUtils-r128.js" in html
    assert html.count("<script>") >= len(viewer.THREE_JS)


def test_the_app_serves_the_model_files_and_nothing_else(tmp_path, monkeypatch):
    from app.server import make_server
    from app.test_app import _library

    lib = _library(tmp_path)
    folder = fieldmodel.folder(lib.data / ".cache" / "web", 2025)
    folder.mkdir(parents=True)
    (folder / "model.glb").write_bytes(b"glTF-the-field")
    (folder / "config.json").write_text("{}")
    monkeypatch.setattr(fieldmodel, "fetch", lambda cache, year, timeout=60.0: False)      # no connection
    server = make_server(lib, jobs=None, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(base + "/field/2025/model.glb", timeout=10) as r:
            assert (r.status, r.headers.get("Content-Type"), r.read()) == (200, "model/gltf-binary", b"glTF-the-field")
        with urllib.request.urlopen(base + "/field/2025/config.json", timeout=10) as r:
            assert r.headers.get("Content-Type") == "application/json"
        for bad in ("/field/2026/model.glb", "/field/2025/..%2f..%2fmanifest.db", "/field/abc/model.glb", "/field/2025/model_0.glb"):
            with pytest.raises(urllib.error.HTTPError) as e:        # not there and no connection / not a model file
                urllib.request.urlopen(base + bad, timeout=10)
            assert e.value.code == 404
    finally:
        server.shutdown()


def test_the_command_line_viewer_serves_the_model_files_too(tmp_path):
    import socket
    import time

    cache, runs = tmp_path / "web", tmp_path / "runs"
    folder = fieldmodel.folder(cache, 2026)
    folder.mkdir(parents=True)
    (folder / "model.glb").write_bytes(b"glTF-2026")
    (folder / "config.json").write_text("{}")
    runs.mkdir()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    threading.Thread(target=viewer.serve, args=("<html></html>", runs, port, False, None, cache), daemon=True).start()
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/field/2026/model.glb", timeout=2) as r:
                assert (r.status, r.read()) == (200, b"glTF-2026")
            break
        except urllib.error.URLError:
            time.sleep(0.1)
    else:
        pytest.fail("the viewer did not start")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/field/2026/..%2fpasswd", timeout=5)
    assert e.value.code == 404
