"""Crabbots Scout, the desktop app.

    python -m app                          open the app in its own window
    python -m app --no-window --port 8770  only serve it (e.g. to reach it from another computer over SSH)
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

TITLE = "Crabbots Scout"
PROJECT = Path(__file__).resolve().parents[1]


def _ask(text: str) -> bool:
    if os.name != "nt":
        return True
    import ctypes

    return ctypes.windll.user32.MessageBoxW(0, text, TITLE, 0x4 | 0x30 | 0x40000) == 6      # yes/no, on top


def _window(url: str, jobs, profile: Path) -> None:
    os.environ.setdefault("WEBVIEW2_USER_DATA_FOLDER", str(profile))
    try:
        import webview
    except ImportError:                       # without pywebview: a browser window with no tabs or address bar
        browser = shutil.which("chrome") or shutil.which("msedge") or next(
            (p for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                         r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe") if Path(p).exists()), None)
        if browser is None:
            raise SystemExit("install pywebview (pip install pywebview) to open the app window")
        while True:
            subprocess.run([browser, f"--app={url}", f"--user-data-dir={profile}", "--window-size=1440,900",
                            "--no-first-run", "--no-default-browser-check"], check=False)     # until the window closes
            if not jobs.busy() or not _ask("A match is still being processed.\n\nYes: open the window again and "
                                           "keep going.\nNo: close the app and stop processing."):
                return
    window = webview.create_window(TITLE, url, width=1440, height=900, min_size=(1100, 700),
                                   background_color="#000000")

    def closing():
        return not jobs.busy() or _ask("A match is still being processed.\nClose the app and stop it?")

    window.events.closing += closing
    webview.start(storage_path=str(profile))


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m app", description=TITLE)
    p.add_argument("--config", type=Path, default=PROJECT / "config.yaml")
    p.add_argument("--port", type=int, default=0, help="default: any free port")
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()

    from frctrack import env
    from app.jobs import Jobs
    from app.library import Library
    from app.server import make_server

    library = Library(a.config)
    home = library.data / "app"
    home.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None:                    # started without a console (the desktop shortcut)
        sys.stdout = sys.stderr = open(home / "app.log", "a", encoding="utf-8", buffering=1)
    env.setup(library.data)                   # model and download caches stay with the data
    jobs = Jobs(library)
    server = make_server(library, jobs, a.port)
    url = f"http://127.0.0.1:{server.server_port}/"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        if a.no_window:
            print(f"{TITLE} at {url} (Ctrl+C to stop)", flush=True)
            threading.Event().wait()
        else:
            _window(url, jobs, home / "window")
    except KeyboardInterrupt:
        pass
    finally:
        jobs.shutdown()
        server.shutdown()


if __name__ == "__main__":
    main()
