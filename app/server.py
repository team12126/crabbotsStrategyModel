"""The app's local server: the screens, the data they ask for, videos and replays. Listens on this computer only."""
from __future__ import annotations

import html
import json
import math
import os
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from app import __version__, health, settings
from app.jobs import NO_WINDOW, Jobs
from app.library import EVENT_KEY, MATCH_KEY, Library
from frctrack.calibration.reference import load_references
from frctrack.ingest.importing import SUFFIXES
from frctrack.output import camera_check, fieldmodel

UI = Path(__file__).with_name("ui.html")
ASSETS = Path(__file__).with_name("assets")
ASSET_TYPES = {".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon", ".jpg": "image/jpeg"}

# The 3D replay in the app's own look: black ground, hairlines, the Crabbots orange for the app's accents and the
# same red and blue as the annotated video for the two alliances.
REPLAY_ROBOTS = ("const COL = { red: 0xff5a5a, blue: 0x4c8dff };", "const COL = { red: 0xe62828, blue: 0x1e78e6 };")
REPLAY_STYLE = """<style>
:root { --ground:#000; --panel:#070707; --panel2:#111; --line:#262626; --ink:#f2f2f2; --muted:#8a8a8a;
  --blue:#1e78e6; --red:#e62828; --amber:#ff5f00; }
.transport #match, .transport label.ctl { display: none; }   /* the app chooses the match */
* { border-radius: 0 !important; }                              /* square corners, like everything else here */
</style>"""


def clean(o):
    """NaN and infinity become null: browsers refuse them in JSON."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def gpu_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=5, creationflags=NO_WINDOW)
        return out.stdout.strip().splitlines()[0].replace("NVIDIA GeForce ", "") if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError, IndexError):
        return ""


# The system's own "open file" window, in a process of its own so it cannot stall the server.
PICKER = r"""
Add-Type -AssemblyName System.Windows.Forms
$f = New-Object System.Windows.Forms.Form -Property @{TopMost = $true; ShowInTaskbar = $false; Opacity = 0}
$d = New-Object System.Windows.Forms.OpenFileDialog
$d.Title = 'Choose the match video'
$d.Filter = 'Video|' + $env:SCOUT_SUFFIXES + '|All files|*.*'
$f.Show(); $f.Activate()
if ($d.ShowDialog($f) -eq 'OK') { [Console]::OutputEncoding = [Text.Encoding]::UTF8; [Console]::Write($d.FileName) }
$f.Close()
"""


def pick_file() -> str:
    env = {**os.environ, "SCOUT_SUFFIXES": ";".join("*" + s for s in SUFFIXES)}
    out = subprocess.run(["powershell", "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-Command", PICKER],
                         capture_output=True, creationflags=NO_WINDOW, env=env)
    return out.stdout.decode("utf-8", errors="replace").strip()


def start_seconds(text: str) -> float | None:
    """"1:05" or "65" -> 65.0; empty -> None (read the clock from the video)."""
    text = (text or "").strip()
    if not text:
        return None
    if not re.fullmatch(r"(\d{1,3}:[0-5]?\d|\d{1,5})(\.\d+)?", text):
        raise ValueError("Write the time as minutes:seconds, like 1:05, or leave it empty.")
    minutes, _, seconds = text.rpartition(":")
    return 60.0 * int(minutes or 0) + float(seconds)


def _bad_teams():
    raise ValueError("Team numbers are digits only.")


def own_video(path: str) -> str:
    """The full path of a video file the user named, or a ValueError saying what is wrong with it."""
    f = Path((path or "").strip().strip('"'))
    if not f.is_absolute() or not f.is_file():
        raise ValueError("No file there. Press Browse, or paste the file's full path.")
    if f.suffix.lower() not in SUFFIXES:
        raise ValueError(f"That is not a video file this can read ({', '.join(SUFFIXES)}).")
    return str(f)


def replay_page(lib: Library, key: str) -> str:
    from frctrack.output import corrections, recording
    from frctrack.output.viewer import field_models, page

    rec = corrections.apply_recording(recording.load(lib.run_dir(key) / "analytics" / "recording.json"),
                                      corrections.load(lib.run_dir(key)))
    html = page(field_models(lib.fields, lib.cfg.paths.brain, "/field/"), lib.data / ".cache" / "web", [rec], False)
    return html.replace(*REPLAY_ROBOTS).replace("</head>", REPLAY_STYLE + "</head>", 1)


def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """The first and last byte asked for, or None for the whole file. Raises ValueError if out of the file."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if not m or not (m[1] or m[2]):
        return None
    if m[1]:
        start, end = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
    else:
        start, end = max(0, size - int(m[2])), size - 1
    if start > end or start >= size:
        raise ValueError("range outside the file")
    return start, end


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):          # a window that closes mid-request is not an error
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def settings_view(lib: Library) -> dict:
    key = settings.tba_key(lib.data)
    return {"version": __version__, "data": str(lib.data), "runs": str(lib.runs), "tba_key": settings.mask(key),
            "tba_from_app": bool(settings.load(lib.data).get("tba_key")), "can_move_data": settings.launcher_file() is not None,
            "seasons": lib.seasons(), "program": str(lib.root)}


OPENABLE = {"data": lambda lib: lib.data, "runs": lambda lib: lib.runs, "exports": lambda lib: lib.data / "exports",
            "logs": lambda lib: lib.data / "app" / "logs", "program": lambda lib: lib.root}


def make_server(lib: Library, jobs: Jobs, port: int = 0, seeder=None, net=None) -> ThreadingHTTPServer:
    gpu = gpu_name()

    def get(path: str, q: dict):
        if path == "/api/setup":
            return seeder.state() if seeder else {"done": True, "error": "", "share": 1.0}
        if path == "/api/overview":
            return {**lib.overview(), "gpu": gpu, "version": __version__}
        if path == "/api/health":
            checks = health.checks(lib, gpu)
            return {"checks": checks, "ready": all(c["ok"] for c in checks if c["level"] == "needed")}
        if path == "/api/quality":
            return lib.quality()
        if path == "/api/search":
            return lib.search(q.get("q", ""))
        if path == "/api/settings":
            return settings_view(lib)
        if path == "/api/network":
            return net.status() if net else {"signed_in": False, "unavailable": True}
        if path == "/api/seasons":
            return lib.seasons()
        if path == "/api/events":
            return lib.events(int(q["year"]))
        if path == "/api/matches":
            if not EVENT_KEY.fullmatch(q["event"]):
                raise ValueError("not an event")
            return lib.matches(q["event"])
        if path == "/api/results":
            return lib.results()
        if path == "/api/match":
            return lib.match_summary(q["key"])
        if path == "/api/teams":
            return lib.teams(int(q["season"]))
        if path == "/api/team":
            match = q.get("match") or None
            station = int(q.get("station") or 0)
            if station not in (0, 1, 2, 3):
                raise ValueError("not a driver station")
            return lib.movement(int(q["team"]), int(q["season"]), match, q.get("when", ""), station)
        if path == "/api/auto":
            return lib.autonomous(int(q["team"]), int(q["season"]))
        if path == "/api/auto_match":
            return lib.match_autonomous(q["key"])
        if path == "/api/rankings":
            event = q.get("event") or None
            if event and not EVENT_KEY.fullmatch(event):
                raise ValueError("not an event")
            return lib.rankings(int(q["season"]), event)
        if path == "/api/jobs":
            return jobs.snapshot()
        if path == "/api/log":
            return {"text": jobs.log(int(q["id"]))}
        raise FileNotFoundError(path)

    def network(body: dict):
        """Sign in or out, the two switches, sync now. The sign-in address always comes back to this server."""
        if net is None:
            raise ValueError("Sharing is not available in this copy of the app.")
        act = body.get("action")
        if act == "signin":
            redirect = f"http://localhost:{server.server_port}/auth/callback"
            url = net.begin_signin(redirect, str(body.get("email", "")).strip(), int(body.get("team") or 0), str(body.get("provider", "")))
            return {"open": url, **net.status()}
        if act == "signout":
            net.sign_out()
        elif act == "set":
            settings.save(lib.data, **{k: bool(body[k]) or None for k in ("net_sync", "net_share") if k in body})
            net.sync_now()
        elif act == "sync":
            net.sync_now()
        else:
            raise ValueError("unknown action")
        return net.status()

    def post(path: str, body: dict):
        if path == "/api/run":
            return {"added": jobs.add(list(body["matches"]), bool(body.get("thorough")), bool(body.get("video")))}
        if path == "/api/video":
            return {"added": jobs.add([body["match"]], False, True, video_only=True)}
        if path == "/api/pick_file":
            return {"path": pick_file()}
        if path == "/api/import":
            return {"added": jobs.add_own(body["match"], own_video(body.get("path", "")), start_seconds(body.get("start", "")),
                                          bool(body.get("thorough")), bool(body.get("video")))}
        if path == "/api/upload":
            def numbers(side) -> list[int]:
                text = [str(t).strip() for t in (body.get(side) or [])]
                return [int(t) for t in text if t] if all(t.isdigit() for t in text if t) else _bad_teams()
            red, blue = numbers("red"), numbers("blue")
            source = own_video(body.get("path", ""))
            start = start_seconds(body.get("start", ""))
            key = lib.new_upload(int(body["year"]), str(body.get("name", "")), red, blue)
            return {"added": jobs.add_own(key, source, start, bool(body.get("thorough")), bool(body.get("video"))), "key": key}
        if path == "/api/fix":
            return {"fixes": lib.fix(body["key"], int(body["a"]), int(body["b"]), start_seconds(body.get("from", "")),
                                     start_seconds(body.get("to", "")))}
        if path == "/api/unfix":
            return {"fixes": lib.unfix(body["key"], int(body["index"]))}
        if path == "/api/settings":
            if "tba_key" in body:
                key = str(body["tba_key"] or "").strip()
                if key and not re.fullmatch(r"[A-Za-z0-9]{20,80}", key):
                    raise ValueError("That does not look like a Blue Alliance key: it is about 64 letters and numbers.")
                settings.save(lib.data, tba_key=key or None)
            if "data_dir" in body:
                settings.set_data_folder(str(body["data_dir"]))
            return settings_view(lib)
        if path == "/api/network":
            return network(body)
        if path == "/api/open":
            where = OPENABLE.get(body.get("what"))
            if where is None:
                raise ValueError("not a folder the app opens")
            folder = where(lib)
            folder.mkdir(parents=True, exist_ok=True)
            os.startfile(folder)                     # noqa: S606  (one of the app's own folders, in Explorer)
            return {}
        if path == "/api/cancel":
            jobs.cancel(int(body["id"]))
            return {}
        if path == "/api/clear":
            jobs.clear_finished()
            return {}
        if path == "/api/export":
            event = body.get("event") or None
            if event and not EVENT_KEY.fullmatch(event):
                raise ValueError("not an event")
            f = lib.export_rankings(int(body["season"]), event)
            os.startfile(f.parent)                   # noqa: S606  (the app's own exports folder, in Explorer)
            return {"file": str(f)}
        if path == "/api/export_data":                     # every number of a match (or of all) as files, for a team's own tools
            key = body.get("key") or None
            if key and not MATCH_KEY.fullmatch(key):
                raise ValueError("not a match")
            f = lib.export_match(key) if key else lib.export_all()
            os.startfile(f)                          # noqa: S606  (the app's own exports folder, in Explorer)
            return {"folder": str(f)}
        if path == "/api/folder":
            folder = lib.run_dir(body["key"])
            if not folder.is_dir():
                raise FileNotFoundError(str(folder))
            os.startfile(folder)                     # noqa: S606  (a folder inside the runs directory, in Explorer)
            return {}
        raise FileNotFoundError(path)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _local(self) -> bool:
            if self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost"):
                return True
            self._send(403, b"this computer only", "text/plain")
            return False

        def _send(self, status: int, data: bytes, ctype: str):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, status: int, o):
            self._send(status, json.dumps(clean(o), allow_nan=False).encode(), "application/json")

        def _answer(self, make):
            try:
                self._json(200, make())
            except FileNotFoundError:
                self._json(404, {"error": "not found"})
            except (KeyError, ValueError) as e:
                self._json(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001  (shown on screen instead of a dead page)
                self._json(500, {"error": f"{type(e).__name__}: {e}"})

        def _video(self, f: Path):
            size = f.stat().st_size
            try:
                wanted = byte_range(self.headers.get("Range"), size)
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = wanted or (0, size - 1)
            self.send_response(206 if wanted else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if wanted:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with open(f, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = fh.read(min(left, 1 << 18))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def do_GET(self):
            if not self._local():
                return
            url = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    self._send(200, UI.read_bytes(), "text/html; charset=utf-8")
                elif url.path.startswith("/assets/"):
                    f = ASSETS / url.path[len("/assets/"):]
                    if f.parent == ASSETS and f.is_file() and f.suffix in ASSET_TYPES:
                        self._send(200, f.read_bytes(), ASSET_TYPES[f.suffix])
                    else:
                        self._send(404, b"no such file", "text/plain")
                elif url.path == "/auth/callback":           # the browser comes back here after signing in
                    if net is None:
                        self._send(404, b"no such page", "text/plain")
                    else:
                        try:
                            net.finish_signin(q.get("code", ""))
                            net.sync_now()
                            msg = "Signed in. You can close this tab and go back to Crabbots Scout."
                        except (ValueError, OSError) as e:
                            msg = f"Sign-in did not work: {e}"
                        self._send(200, f"<body style='background:#000;color:#ddd;font:16px sans-serif;padding:40px'>{html.escape(msg)}</body>".encode("utf-8"),
                                   "text/html; charset=utf-8")
                elif url.path == "/video":
                    f = lib.run_dir(q.get("key", "")) / "annotated.mp4"
                    if f.exists():
                        self._video(f)
                    else:
                        self._send(404, b"no video", "text/plain")
                elif url.path == "/camera":
                    try:
                        key = q.get("key", "")
                        views = {r.name: r.region for r in load_references(lib.data, key.split("_")[0])}
                        self._send(200, camera_check.jpeg(lib.run_dir(key), lib.fields[int(key[:4])], views), "image/jpeg")
                    except (OSError, KeyError, ValueError) as e:
                        self._send(404, str(e).encode("utf-8"), "text/plain; charset=utf-8")
                elif url.path.startswith("/field/"):         # the real field models of the 3D replay (fetched once)
                    year, _, name = url.path[len("/field/"):].partition("/")
                    f = fieldmodel.path_for(lib.data / ".cache" / "web", int(year), name) if year.isdigit() else None
                    if f is not None:
                        self._send(200, f.read_bytes(), fieldmodel.TYPES[name])
                    else:
                        self._send(404, b"no such field model", "text/plain")
                elif url.path == "/replay":
                    try:
                        page = replay_page(lib, q.get("key", ""))
                    except (OSError, ValueError) as e:
                        page = f"<body style='background:#000;color:#aaa;font:14px sans-serif'>No replay: {type(e).__name__}</body>"
                    self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
                else:
                    self._answer(lambda: get(url.path, q))
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass                                  # the window moved on before the file was sent

        def do_POST(self):
            if not self._local():
                return
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.headers.get("X-Scout") != "1":    # a header no other web page can send here without permission
                self._json(403, {"error": "not from the app"})
                return
            self._answer(lambda: post(urlsplit(self.path).path, json.loads(body or b"{}")))

    server = Server(("127.0.0.1", port), Handler)
    return server
