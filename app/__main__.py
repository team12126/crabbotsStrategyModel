"""Crabbots Scout, the desktop app.

    python -m app                          open the app in its own window
    python -m app --no-window --port 8770  only serve it (e.g. to reach it from another computer over SSH)

The installed program (packaging/) starts this through its launcher, which sets FRCTRACK_DATA / FRCTRACK_RUNS to the
user's data folder; the first start copies the models from `seed/` into it (app/seed.py).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

TITLE = "Crabbots Scout"
PROJECT = Path(__file__).resolve().parents[1]


def _ask(text: str) -> bool:
    if os.name != "nt":
        return True
    import ctypes

    return ctypes.windll.user32.MessageBoxW(0, text, TITLE, 0x4 | 0x30 | 0x40000) == 6      # yes/no, on top


def _browser() -> str | None:
    """An installed Chrome or Edge (every Windows 10 and 11 has Edge): the app window is one of them with no tabs."""
    found = shutil.which("chrome") or shutil.which("msedge")
    if found:
        return found
    local = os.environ.get("LOCALAPPDATA", "")
    roots = [os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), os.environ.get("ProgramFiles", r"C:\Program Files"), local]
    for sub in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
        for root in roots:
            if root and (Path(root) / sub).is_file():
                return str(Path(root) / sub)
    return None


def _window(url: str, jobs, profile: Path) -> None:
    os.environ.setdefault("WEBVIEW2_USER_DATA_FOLDER", str(profile))
    try:
        import webview
    except ImportError:                       # without pywebview: a browser window with no tabs or address bar
        browser = _browser()
        if browser is None:
            raise SystemExit("Microsoft Edge or Google Chrome is needed to show the app window. Install one of them "
                             "(Edge comes with Windows 10 and 11), or run `python -m app --no-window` and open the "
                             "address it prints in any browser.")
        while True:
            started = time.monotonic()
            subprocess.run([browser, f"--app={url}", f"--user-data-dir={profile}", "--window-size=1440,900",
                            "--no-first-run", "--no-default-browser-check"], check=False)     # until the window closes
            if time.monotonic() - started < 10:    # the browser handed the window to another process and returned at once
                print(f"{TITLE} is running at {url} (Ctrl+C to stop)", flush=True)
                threading.Event().wait()           # keep serving: stopping now would leave that window without a program
            if not jobs.busy() or not _ask("A match is still being processed.\n\nYes: open the window again and "
                                           "keep going.\nNo: close the app and stop processing."):
                return
    window = webview.create_window(TITLE, url, width=1440, height=900, min_size=(1100, 700),
                                   background_color="#000000")

    def closing():
        return not jobs.busy() or _ask("A match is still being processed.\nClose the app and stop it?")

    window.events.closing += closing
    webview.start(storage_path=str(profile))


def _log_to(path: Path) -> None:
    """Started without a console (the desktop shortcut): everything the program prints goes to app.log."""
    if sys.stdout is None or sys.stderr is None:
        sys.stdout = sys.stderr = open(path, "a", encoding="utf-8", buffering=1)


def _early_log() -> Path:
    """Where to write before the library is open (an installed program's launcher says where the data folder is)."""
    data = Path(os.environ.get("FRCTRACK_DATA") or PROJECT / "data")
    try:
        (data / "app").mkdir(parents=True, exist_ok=True)
    except OSError:
        data = Path(os.environ.get("TEMP") or ".")
    return data / "app" / "app.log"


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m app", description=TITLE)
    p.add_argument("--config", type=Path, default=PROJECT / "config.yaml")
    p.add_argument("--port", type=int, default=0, help="default: any free port")
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args()

    from frctrack import env
    from app.jobs import Jobs
    from app.library import Library
    from app.seed import Seeder
    from app.sync import Sync
    from app.server import make_server

    library = Library(a.config)
    home = library.data / "app"
    home.mkdir(parents=True, exist_ok=True)
    _log_to(home / "app.log")
    env.setup(library.data)                   # model and download caches stay with the data
    seeder = Seeder(PROJECT, library.data)    # an installed program copies its models into the data folder, once
    seeder.start()
    jobs = Jobs(library)
    net = Sync(library)                       # sharing matches: idle until the user signs in and turns it on
    jobs.on_done = net.notify_done
    server = make_server(library, jobs, a.port, seeder, net)
    net.start()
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
        net.stop()
        jobs.shutdown()
        server.shutdown()


def run() -> None:
    """main(), and whatever stops it goes to app.log (the launcher shows the end of that file)."""
    if sys.stdout is None or sys.stderr is None:          # no console: the log file exists before anything can fail
        _log_to(_early_log())
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        raise SystemExit(1)


if __name__ == "__main__":
    run()
