"""The processing queue: one match at a time, each step a normal `frctrack` command in its own process."""
from __future__ import annotations

import itertools
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from app import settings
from app.library import Library
from frctrack.harvest.download import kept_video

# What each step usually takes on an RTX 5080, seconds: for the progress bar and the time left.
TYPICAL_S = {"download": 60, "add": 60, "teams": 40, "camera": 90, "track": 480, "thorough": 820, "video": 150}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class Job:
    id: int
    match: str
    thorough: bool
    video: bool
    video_only: bool = False
    source: str = ""               # the user's own video file, if that is what is to be processed
    start_s: float | None = None    # when the match starts in it, if the user said
    state: str = "waiting"          # waiting, running, done, failed, cancelled
    step: str = ""
    error: str = ""
    started: float = 0.0
    ended: float = 0.0
    plan: list = field(default_factory=list)      # the step kinds still counted for the progress bar
    at: int = 0
    step_started: float = 0.0


def failure_reason(log: str, kind: str) -> str:
    """One plain sentence from a step's output."""
    if "cannot read the match clock" in log:
        return ("The match clock could not be read from this video. If it has no scoreboard, use your file again "
                "and enter when the match starts.")
    if "cannot read the team numbers" in log:
        return ("The team numbers could not be read from this video's scoreboard. Add the video again and type the six "
                "teams under \"Team numbers\".")
    if "no steady view of the field" in log:
        return ("This video has no steady view of the whole field: the broadcast moves or switches cameras, "
                "so robots cannot be tracked from it.")
    if kind == "camera":
        return "Automatic camera setup failed for this event. It needs field points marked by hand once."
    if "bot check" in log.lower() or "sign in to confirm" in log.lower():
        return "YouTube refused the download for now. Try again later."
    if "TBA_API_KEY" in log:
        return "No Blue Alliance API key is set, and this match is not in the local list."
    if "out of memory" in log.lower():
        return "The graphics card ran out of memory. Close other programs that use it and try again."
    lines = [ln.strip() for ln in log.splitlines() if ln.strip() and "warning" not in ln.lower()]
    return lines[-1][:240] if lines else "The step failed without a message."


class Jobs:
    def __init__(self, library: Library):
        self.lib = library
        self.items: list[Job] = []
        self.logs = library.data / "app" / "logs"
        self.tmp = library.data / "app" / "tmp"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self._ids = itertools.count(int(time.time()))
        self._wake = threading.Condition()
        self._proc: subprocess.Popen | None = None
        self._closed = False
        self.on_done = None                  # called with the match key when a job finishes well (app/sync.py hooks in here)
        threading.Thread(target=self._work, daemon=True).start()

    # ---- what the screens ask for -------------------------------------------------------------------------------
    def add(self, matches: list[str], thorough: bool, video: bool, video_only: bool = False) -> list[int]:
        added = []
        with self._wake:
            busy = {j.match for j in self.items if j.state in ("waiting", "running")}
            for m in matches:
                self.lib.run_dir(m)                          # refuses anything that is not a match key
                if m in busy or (not (thorough or video_only) and self.lib.pulled(m)):
                    continue                                 # already being done, or someone shared it (thorough = redo it better)
                job = Job(next(self._ids), m, thorough, video, video_only, plan=self._plan(m, thorough, video, video_only))
                self.items.append(job)
                busy.add(m)
                added.append(job.id)
            self._wake.notify_all()
        return added

    def add_own(self, match: str, source: str, start_s: float | None, thorough: bool, video: bool) -> list[int]:
        """Process the user's own video file as this match."""
        with self._wake:
            self.lib.run_dir(match)
            if any(j.match == match and j.state in ("waiting", "running") for j in self.items):
                return []
            job = Job(next(self._ids), match, thorough, video, source=source, start_s=start_s)
            rec = self.lib.own(match)
            # a match with a real key has its six teams from the schedule; only a made-up upload may need them read
            given = rec is None or (len(rec.get("red") or []) == 3 and len(rec.get("blue") or []) == 3)
            job.plan = ["add"] + ([] if given else ["teams"]) + ["camera", "thorough" if thorough else "track"] + (["video"] if video else [])
            self.items.append(job)
            self._wake.notify_all()
        return [job.id]

    def cancel(self, job_id: int) -> None:
        with self._wake:
            for j in self.items:
                if j.id == job_id and j.state in ("waiting", "running"):
                    was, j.state, j.ended = j.state, "cancelled", time.time()
                    if was == "running":
                        self._kill()

    def clear_finished(self) -> None:
        with self._wake:
            self.items = [j for j in self.items if j.state in ("waiting", "running")]

    def busy(self) -> bool:
        return any(j.state in ("waiting", "running") for j in self.items)

    def snapshot(self) -> list[dict]:
        now = time.time()
        out, ahead = [], 0.0
        for j in list(self.items):
            progress, left = 0.0, 0.0
            if j.state == "running":
                progress, left = self._progress(j, now)
                ahead += left
            elif j.state == "waiting":
                ahead += sum(TYPICAL_S[k] for k in j.plan)
                left = ahead
            elif j.state == "done":
                progress = 1.0
            out.append({"id": j.id, "match": j.match, "label": self.lib.label(j.match), "event": j.match.split("_")[0],
                        "state": j.state, "step": j.step, "error": j.error, "progress": round(progress, 3),
                        "left_s": int(left), "thorough": j.thorough, "video": j.video, "video_only": j.video_only,
                        "took_s": int(j.ended - j.started) if j.ended and j.started else 0})
        return out

    def log(self, job_id: int, lines: int = 200) -> str:
        f = self.logs / f"{int(job_id)}.log"
        if not f.exists():
            return ""
        text = f.read_bytes()[-60_000:].decode("utf-8", errors="replace")
        return "\n".join(text.splitlines()[-lines:])

    def shutdown(self) -> None:
        with self._wake:
            self._closed = True
            for j in self.items:
                if j.state in ("waiting", "running"):
                    j.state = "cancelled"
            self._kill()
            self._wake.notify_all()

    # ---- the work -----------------------------------------------------------------------------------------------
    def _plan(self, match: str, thorough: bool, video: bool, video_only: bool) -> list[str]:
        if video_only:
            return ["video"]
        plan = []
        if kept_video(self.lib.data, match) is None:
            plan.append("download")
        if not self.lib.calibrated(match.split("_")[0]):
            plan.append("camera")
        plan.append("thorough" if thorough else "track")
        if video:
            plan.append("video")
        return plan

    def _commands(self, job: Job, kind: str) -> list[tuple[str, list[str]]]:
        """(what to show, frctrack arguments) for one kind of step."""
        event = job.match.split("_")[0]
        if kind == "download":
            return [("Downloading the video", ["keep", "--matches", job.match])]
        if kind == "add":
            return [("Reading your video", ["add-video", "--match", job.match, "--video", job.source])]
        if kind == "teams":
            start = [] if job.start_s is None else ["--match-start-s", f"{job.start_s:g}"]
            return [("Reading the team numbers", ["read-teams", "--match", job.match, *start])]
        if kind == "camera":
            at = "60" if job.start_s is None else f"{job.start_s + 53:.0f}"      # a moment well into the match
            return [("Setting up the camera", ["calibrate", "--match", job.match, "--t", at, "--keypoints", self.lib.cfg.calibration.keypoints]),
                    ("Refining the camera", ["refine-calibration", "--events", event])]
        if kind == "video":
            return [("Making the annotated video", ["render", "--run", str(self.lib.run_dir(job.match))])]
        start = [] if job.start_s is None else ["--match-start-s", f"{job.start_s:g}"]
        return [("Tracking robots", ["run", "--match", job.match, "--no-render", *start,
                                     "--set", f"detection.tta={'true' if kind == 'thorough' else 'false'}"])]

    def _progress(self, j: Job, now: float) -> tuple[float, float]:
        total = sum(TYPICAL_S[k] for k in j.plan) or 1
        done = sum(TYPICAL_S[k] for k in j.plan[:j.at])
        kind = j.plan[min(j.at, len(j.plan) - 1)]
        elapsed = now - j.step_started if j.step_started else 0.0
        share = min(0.97, elapsed / TYPICAL_S[kind])
        if kind in ("track", "thorough"):
            found = re.findall(r"progress (\d+)/(\d+)", self.log(j.id, 40))
            if found:
                a, b = map(int, found[-1])
                share = min(0.97, a / b) if b else share
        left = TYPICAL_S[kind] * (1 - share) + sum(TYPICAL_S[k] for k in j.plan[j.at + 1:])
        return (done + share * TYPICAL_S[kind]) / total, left

    def _kill(self) -> None:
        p = self._proc
        if p is None or p.poll() is not None:
            return
        if os.name == "nt":            # the step and everything it started (ffmpeg, data loaders)
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, creationflags=NO_WINDOW)
        else:
            p.kill()

    def _argv(self, args: list[str]) -> list[str]:
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        return [str(python), "-m", "frctrack", args[0], "--config", str(self.lib.config), *args[1:]]

    def _step(self, job: Job, label: str, args: list[str], log) -> bool:
        job.step = label
        log.write(f"\n=== {label}: frctrack {' '.join(args)}\n".encode())
        log.flush()
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
               "TMP": str(self.tmp), "TEMP": str(self.tmp)}
        key = settings.tba_key(self.lib.data)          # the key typed into Settings reaches the step
        if key:
            env["TBA_API_KEY"] = key
        with self._wake:
            if job.state != "running":
                return False
            self._proc = subprocess.Popen(self._argv(args), cwd=self.lib.root, env=env, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        code = self._proc.wait()
        return code == 0

    def _work(self) -> None:
        while True:
            with self._wake:
                job = next((j for j in self.items if j.state == "waiting"), None)
                while job is None and not self._closed:
                    self._wake.wait(1.0)
                    job = next((j for j in self.items if j.state == "waiting"), None)
                if self._closed:
                    return
                job.state, job.started = "running", time.time()
            try:
                self._run(job)
            except Exception as e:  # noqa: BLE001  (a broken job must not stop the queue)
                job.state, job.error = "failed", f"{type(e).__name__}: {e}"
            job.ended = time.time()
            if job.state == "done" and not job.video_only and self.on_done:
                try:
                    self.on_done(job.match)       # sharing: queues the upload, never makes the job wait for it
                except Exception:  # noqa: BLE001
                    pass

    def _run(self, job: Job) -> None:
        path = self.logs / f"{job.id}.log"
        with open(path, "wb") as log:
            for i, kind in enumerate(job.plan):
                job.at, job.step_started = i, time.time()
                for label, args in self._commands(job, kind):
                    ok = self._step(job, label, args, log)
                    if job.state != "running":
                        return
                    # `keep` reports success even when nothing arrived; the refit may find too few tags to change.
                    if kind == "download":
                        ok = kept_video(self.lib.data, job.match) is not None
                    if label == "Refining the camera":
                        ok = True
                    # a camera already set up for the event may fit the user's video too
                    if label == "Setting up the camera" and job.source and self.lib.calibrated(job.match.split("_")[0]):
                        ok = True
                    if not ok:
                        job.state, job.error = "failed", failure_reason(self.log(job.id), kind)
                        return
        job.state, job.step = "done", ""
