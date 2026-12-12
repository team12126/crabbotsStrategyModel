"""The app's local server: the screens, the data they ask for, videos and replays. Listens on this computer only."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from app.jobs import NO_WINDOW, Jobs
from app.library import EVENT_KEY, Library
from frctrack.calibration.reference import load_references
from frctrack.ingest.importing import SUFFIXES
from frctrack.output import camera_check

UI = Path(__file__).with_name("ui.html")

# The 3D replay in black and white: the red alliance light, the blue alliance dark.
REPLAY_ROBOTS = ("const COL = { red: 0xff5a5a, blue: 0x4c8dff };", "const COL = { red: 0xf4f4f4, blue: 0x4a4a4a };")
REPLAY_STYLE = """<style>
html { filter: grayscale(1); }
:root { --ground:#000; --panel:#0a0a0a; --panel2:#121212; --line:#2b2b2b; --ink:#f2f2f2; --muted:#8c8c8c;
  --blue:#9b9b9b; --red:#ffffff; --amber:#ffffff; }
.mono-key { position: fixed; right: 312px; top: 78px; z-index: 6; font: 11px Consolas, monospace; letter-spacing: .08em;
  color: #cfcfcf; border: 1px solid #2b2b2b; background: #000; padding: 4px 8px; pointer-events: none; }
.transport #match, .transport label.ctl { display: none; }   /* the app chooses the match */
</style>"""
REPLAY_KEY = '<div class="mono-key">LIGHT = RED ALLIANCE &nbsp; DARK = BLUE ALLIANCE</div>'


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
PICKER = """
import sys, tkinter, tkinter.filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)
path = tkinter.filedialog.askopenfilename(title="Choose the match video",
    filetypes=[("Video", " ".join("*" + s for s in sys.argv[1:])), ("All files", "*.*")])
sys.stdout.buffer.write(path.encode("utf-8"))
"""


def pick_file() -> str:
    python = Path(sys.executable)
    if python.name.lower() == "pythonw.exe":
        python = python.with_name("python.exe")
    out = subprocess.run([str(python), "-c", PICKER, *SUFFIXES], capture_output=True, creationflags=NO_WINDOW)
    return out.stdout.decode("utf-8", errors="replace")


def start_seconds(text: str) -> float | None:
    """"1:05" or "65" -> 65.0; empty -> None (read the clock from the video)."""
    text = (text or "").strip()
    if not text:
        return None
    if not re.fullmatch(r"(\d{1,3}:[0-5]?\d|\d{1,5})(\.\d+)?", text):
        raise ValueError("Write the time as minutes:seconds, like 1:05, or leave it empty.")
    minutes, _, seconds = text.rpartition(":")
    return 60.0 * int(minutes or 0) + float(seconds)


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
    html = page(field_models(lib.fields, lib.cfg.paths.brain), lib.data / ".cache" / "web", [rec], False)
    html = html.replace(*REPLAY_ROBOTS).replace("</head>", REPLAY_STYLE + "</head>", 1)
    i = html.rfind("</body>")
    return html[:i] + REPLAY_KEY + html[i:]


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


def make_server(lib: Library, jobs: Jobs, port: int = 0) -> ThreadingHTTPServer:
    gpu = gpu_name()

    def get(path: str, q: dict):
        if path == "/api/overview":
            return {**lib.overview(), "gpu": gpu}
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
        if path == "/api/fix":
            return {"fixes": lib.fix(body["key"], int(body["a"]), int(body["b"]), start_seconds(body.get("from", "")),
                                     start_seconds(body.get("to", "")))}
        if path == "/api/unfix":
            return {"fixes": lib.unfix(body["key"], int(body["index"]))}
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
