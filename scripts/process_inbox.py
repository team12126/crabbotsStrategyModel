"""Queue every video in a folder as an upload, like the app's Upload page, and wait until the queue is empty.
    python scripts/process_inbox.py <folder> [--limit N]   (set FRCTRACK_DATA and FRCTRACK_RUNS like the installed app)"""
import argparse
import time
from pathlib import Path

from app.jobs import Jobs
from app.library import Library

p = argparse.ArgumentParser()
p.add_argument("folder", type=Path)
p.add_argument("--limit", type=int, default=0)
a = p.parse_args()

lib = Library(Path(__file__).resolve().parents[1] / "config.yaml")
jobs = Jobs(lib)
videos = sorted(a.folder.glob("*.mp4"))[: a.limit or None]
for v in videos:
    key = lib.new_upload(2026, v.stem, [], [])       # teams are read from the scoreboard
    jobs.add_own(key, str(v), None, False, False)
    print("queued", key, v.name, flush=True)
while jobs.busy():
    for j in jobs.snapshot():
        if j["state"] == "running":
            print(time.strftime("%H:%M:%S"), j["match"], j["step"], f"{j['progress']:.0%}" if "progress" in j else "", flush=True)
    time.sleep(60)
for j in jobs.snapshot():
    print(j["match"], j["state"], j.get("error") or "")
jobs.shutdown()
