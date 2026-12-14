"""A video file of your own, made into what the pipeline expects of a match video: H.264 in an .mp4, 720 rows,
a steady frame rate of at most 60, upright. The thresholds that are in pixels were set on such videos."""
from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

HEIGHT = 720
MAX_FPS = 60
SUFFIXES = (".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".flv", ".wmv")


def probe(source: Path) -> dict:
    """width, height, codec, fps, whether the rate is steady and whether the picture is stored turned."""
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed to read your own videos, and it was not found")
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(source)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    streams = json.loads(out.stdout or "{}").get("streams") if out.returncode == 0 else None
    if not streams:
        raise SystemExit(f"not a video file: {source}")
    s = streams[0]
    rate = lambda text: float(Fraction(text)) if text and not text.endswith("/0") else 0.0  # noqa: E731
    average, nominal = rate(s.get("avg_frame_rate")), rate(s.get("r_frame_rate"))
    turned = any(float(d.get("rotation", 0)) % 360 for d in s.get("side_data_list", []))
    return {"width": int(s["width"]), "height": int(s["height"]), "codec": s.get("codec_name"),
            "fps": average or nominal or 30.0, "steady": not nominal or not average or abs(nominal - average) <= 0.01 * average,
            "turned": turned, "suffix": source.suffix.lower()}


def conversion(info: dict) -> list[str] | None:
    """The ffmpeg output settings that make the video suitable; None when it can be copied as it is."""
    if (info["height"] == HEIGHT and info["codec"] == "h264" and info["suffix"] == ".mp4" and info["steady"]
            and info["fps"] <= MAX_FPS + 1 and not info["turned"]):
        return None
    fps = min(MAX_FPS, max(1, round(info["fps"])))
    return ["-map", "0:v:0", "-vf", f"scale=-2:{HEIGHT}:flags=lanczos,format=yuv420p", "-r", str(fps),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-an", "-movflags", "+faststart"]


def import_video(source: Path, dest: Path) -> str:
    """Write `dest` from `source` (which is left as it is) and say in a few words what was done."""
    if not source.is_file():
        raise SystemExit(f"no such file: {source}")
    info = probe(source)
    settings = conversion(info)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.parent / f"_{dest.stem}.importing.mp4"      # a name that is not mistaken for the match's video
    if settings is None:
        shutil.copyfile(source, part)
        done = "copied as it is"
    else:
        run = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(source), *settings, str(part)],
                             capture_output=True, text=True, encoding="utf-8", errors="replace")
        if run.returncode:
            part.unlink(missing_ok=True)
            raise SystemExit(f"ffmpeg could not convert the video: {run.stderr.strip()[-300:]}")
        done = f"converted from {info['width']}x{info['height']} {info['codec']} at {info['fps']:.2f} frames a second"
    part.replace(dest)
    return done
