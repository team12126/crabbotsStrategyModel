"""Download match videos with yt-dlp, sample frames with ffmpeg, then delete or keep the video."""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import yt_dlp
from tqdm import tqdm

from frctrack.config import Config
from frctrack.harvest.manifest import DONE_STATUSES, Manifest
from frctrack.harvest.quality import median, sharpness, tier_from_resolution

log = logging.getLogger(__name__)

MAX_DURATION_S = 15 * 60   # longer videos without a TBA offset are livestreams; skipped
CLIP_AFTER_OFFSET_S = 240  # with a TBA offset, keep [offset-10, offset+240]
BOT_CHECK = "confirm you"                 # "Sign in to confirm you're not a bot": IP rate-limited, not the video
PERMANENT_ERRORS = ("private video", "video unavailable", "too_long", "not available", "members-only",
                    "removed", "account associated", "copyright", "sign in to confirm your age")


@dataclass
class MatchResult:
    match_key: str
    status: str
    frames: int = 0
    bytes: int = 0
    error: str | None = None


def _rate(s: str) -> int:
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    return int(float(s[:-1]) * mult[s[-1].upper()]) if s[-1].upper() in mult else int(s)


def frames_dir(data: Path, year: int, event_key: str, match_key: str) -> Path:
    return data / "frames" / str(year) / event_key / match_key


def videos_dir(data: Path, year: int, event_key: str) -> Path:
    return data / "videos" / str(year) / event_key


def kept_video(data: Path, match_key: str) -> Path | None:
    hits = sorted((data / "videos" / match_key[:4]).glob(f"*/{match_key}.*"))
    return hits[0] if hits else None


def fetch_video(video_id: str, out_stem: Path, cfg: Config, offset_s: float = 0.0,
                max_duration_s: float = MAX_DURATION_S) -> tuple[Path, dict]:
    """Download one YouTube video (video stream only). Returns (path, info)."""
    y = cfg.harvest.ytdlp
    opts = {
        "format": y.format,
        "outtmpl": str(out_stem) + ".%(ext)s",
        "ratelimit": _rate(y.limit_rate),
        "retries": y.retries,
        "fragment_retries": y.retries,
        "sleep_interval": y.sleep_s[0],
        "max_sleep_interval": y.sleep_s[1],
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "cachedir": str(cfg.data / ".cache" / "yt-dlp"),
    }
    if offset_s > 0:
        opts["download_ranges"] = yt_dlp.utils.download_range_func(
            None, [(max(0.0, offset_s - 10), offset_s + CLIP_AFTER_OFFSET_S)])
        opts["force_keyframes_at_cuts"] = False
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
        if offset_s <= 0 and (info.get("duration") or 0) > max_duration_s:
            raise RuntimeError(f"too_long: {info.get('duration')}s without offset")
        info = ydl.process_ie_result(info, download=True)
    files = [p for p in out_stem.parent.glob(out_stem.name + ".*") if p.suffix not in (".part", ".ytdl")]
    if not files:
        raise RuntimeError("yt-dlp produced no file")
    return files[0], info


def probe(video: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate:format=duration", "-of", "default=nw=1", str(video)],
        capture_output=True, text=True, check=True).stdout
    kv = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    num, _, den = kv.get("r_frame_rate", "0/1").partition("/")
    return {"width": int(kv["width"]), "height": int(kv["height"]),
            "fps": float(num) / float(den or 1), "duration": float(kv.get("duration", 0) or 0)}


def extract_frames(video: Path, out_dir: Path, fps: float, jpeg_q: int,
                   t_from: float | None = None, t_to: float | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if t_from is not None:
        cmd += ["-ss", f"{t_from:.3f}"]
    if t_to is not None:
        cmd += ["-to", f"{t_to:.3f}"]
    cmd += ["-i", str(video), "-vf", f"fps={fps}", "-q:v", str(jpeg_q), "-start_number", "0",
            str(out_dir / "%06d.jpg")]
    subprocess.run(cmd, check=True, capture_output=True)
    return sorted(out_dir.glob("*.jpg"))


class Harvester:
    def __init__(self, cfg: Config, manifest: Manifest):
        self.cfg = cfg
        self.m = manifest
        self.tmp = cfg.data / ".cache" / "downloads"
        self.budget = int(cfg.harvest.storage_budget_gb * (1 << 30))
        self._inflight = 0
        self._lock = threading.Lock()
        self.bot_blocked = threading.Event()

    def _clean_partial(self, key: str) -> None:
        r = self.m.query("SELECT year, event_key FROM matches WHERE match_key=?", (key,))[0]
        shutil.rmtree(frames_dir(self.cfg.data, r["year"], r["event_key"], key), ignore_errors=True)
        for p in self.tmp.glob(f"{key}.*"):
            p.unlink(missing_ok=True)

    def run(self, keys: list[str]) -> list[MatchResult]:
        for key in self.m.reset_interrupted():
            self._clean_partial(key)
        self.tmp.mkdir(parents=True, exist_ok=True)
        placeholders = ",".join("?" * len(keys))
        rows = {r["match_key"]: r for r in self.m.query(
            f"SELECT * FROM matches WHERE match_key IN ({placeholders})", keys)} if keys else {}
        todo = [k for k in keys if k in rows and rows[k]["download_status"] not in (*DONE_STATUSES, "no_video")
                and rows[k]["attempts"] < self.cfg.harvest.max_attempts]
        results: list[MatchResult] = []
        stop = threading.Event()
        with ThreadPoolExecutor(self.cfg.harvest.workers) as pool, tqdm(total=len(todo), unit="match") as bar:
            futures = {}
            it = iter(todo)

            def submit_next() -> None:
                if self.bot_blocked.is_set():
                    return                       # stop feeding work; run() returns and the caller cools down
                for key in it:
                    if self.m.bytes_used() + self._inflight >= self.budget:
                        stop.set()
                        self.m.update_match(key, download_status="skipped_budget")
                        results.append(MatchResult(key, "skipped_budget"))
                        continue
                    futures[pool.submit(self.process, rows[key])] = key
                    return

            for _ in range(self.cfg.harvest.workers):
                submit_next()
            while futures:
                fut = next(as_completed(futures))
                futures.pop(fut)
                results.append(fut.result())
                bar.update(1)
                submit_next()
        if stop.is_set():
            used = self.m.bytes_used() / (1 << 30)
            log.warning("storage budget reached: %.1f GB used of %.1f GB", used, self.cfg.harvest.storage_budget_gb)
        return results

    def process(self, row) -> MatchResult:
        key, year, ek = row["match_key"], row["year"], row["event_key"]
        self.m.update_match(key, download_status="downloading", attempts=row["attempts"] + 1)
        est = 150 << 20
        with self._lock:
            self._inflight += est
        video = None
        try:
            video, info = fetch_video(row["video_id"], self.tmp / key, self.cfg, row["video_offset_s"] or 0.0)
            status, n, nbytes = ingest_video(self.cfg, self.m, row, video, (row["video_offset_s"] or 0) > 0)
            if status == "kept":
                video = None
            return MatchResult(key, status, n, nbytes)
        except Exception as e:  # noqa: BLE001 - any failure marks the match failed and moves on
            msg = str(e).splitlines()[0][:300] if str(e) else type(e).__name__
            log.warning("%s failed: %s", key, msg)
            self._clean_partial(key)
            if BOT_CHECK in msg and "bot" in msg:
                # Not the video's fault: undo the attempt and signal a cool-down.
                self.m.update_match(key, download_status="pending", attempts=row["attempts"], last_error=msg)
                self.bot_blocked.set()
                return MatchResult(key, "bot_check", error=msg)
            permanent = any(p in msg.lower() for p in PERMANENT_ERRORS)
            self.m.update_match(key, download_status="failed", last_error=msg,
                                **({"attempts": self.cfg.harvest.max_attempts} if permanent else {}))
            return MatchResult(key, "failed", error=msg)
        finally:
            if video is not None:
                video.unlink(missing_ok=True)
            with self._lock:
                self._inflight -= est


def ingest_video(cfg: Config, m: Manifest, row, video: Path, clipped: bool, keep_source: bool = False) -> tuple[str, int, int]:
    """Frames (and, for keep_video matches, the full video) from a downloaded match video; updates the
    manifest. `clipped`: the file starts 10 s before the match's video offset (yt-dlp range download);
    otherwise frame times are the file's own. Returns (status, n_frames, bytes)."""
    key, year, ek = row["match_key"], row["year"], row["event_key"]
    meta = probe(video)
    fdir = frames_dir(cfg.data, year, ek, key)
    shutil.rmtree(fdir, ignore_errors=True)
    off = row["video_offset_s"] or 0.0
    t_from = None if clipped or off <= 0 else max(0.0, off - 10)
    t_to = None if clipped or off <= 0 else off + CLIP_AFTER_OFFSET_S
    frames = extract_frames(video, fdir, cfg.harvest.sample_fps, cfg.harvest.jpeg_quality, t_from, t_to)
    sharp = [sharpness(p) for p in frames]
    t0 = max(0.0, off - 10) if off > 0 else 0.0
    m.replace_frames(key, [(i, t0 + i / cfg.harvest.sample_fps, str(p.relative_to(cfg.data)), s)
                           for i, (p, s) in enumerate(zip(frames, sharp))])
    nbytes = sum(p.stat().st_size for p in frames)
    status = "frames_done"
    if row["keep_video"] and cfg.harvest.keep_full_video.enabled:
        dst = videos_dir(cfg.data, year, ek) / f"{key}{video.suffix}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copy2 if keep_source else shutil.move)(str(video), dst)
        nbytes += dst.stat().st_size
        status = "kept"
    med = median(sharp) if sharp else 0.0
    m.update_match(
        key, download_status=status, frames_extracted=len(frames), bytes_on_disk=nbytes,
        resolution_w=meta["width"], resolution_h=meta["height"], fps=meta["fps"],
        duration_s=meta["duration"], sharpness=med,
        quality_tier=tier_from_resolution(meta["height"], med, cfg.quality),
        tier_source="resolution", last_error=None)
    return status, len(frames), nbytes
