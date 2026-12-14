"""`season-check`: is a game ready for tracking? A few of its matches say, before any tracking is run, whether each
game-dependent step works: the field file, the match clock, the stream's score counter against the official final
score, and the camera set-up. Every finding that fails comes with what to change.

The live counter does not show points that are added after the buzzer (end-of-match scoring, fouls), so its last
reading is below the official final score (on 2025 matches by 4 to 36 points, 68 to 96% of it). Equality is
therefore not expected; a counter read that is *above* the official score, or far below it, is a misread."""
from __future__ import annotations

import sqlite3
from pathlib import Path

VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm", ".mov")


def pick_matches(data: Path, year: int, n: int) -> list[str]:
    """Up to `n` matches with a video, spread over the events: the middle qualification match of each event
    first (the broadcast is settled by then), then the next one of each, and so on."""
    per_event: list[list[str]] = []
    for ev in sorted(p for p in (Path(data) / "videos" / str(year)).glob("*") if p.is_dir()):
        keys = sorted(f.stem for f in ev.iterdir() if f.suffix.lower() in VIDEO_SUFFIXES)
        qual = [k for k in keys if "_qm" in k] or keys
        if qual:
            mid = len(qual) // 2
            per_event.append(qual[mid:] + qual[:mid][::-1])
    picked: list[str] = []
    for round_ in range(max((len(e) for e in per_event), default=0)):
        for events in per_event:
            if round_ < len(events) and len(picked) < n:
                picked.append(events[round_])
    return picked


def official_score(data: Path, match: str) -> tuple[int, int] | None:
    """The final (red, blue) score of the manifest, None if it has none."""
    db = Path(data) / "manifest.db"
    if not db.exists():
        return None
    con = sqlite3.connect(db)
    try:
        row = con.execute("select red_score, blue_score from matches where match_key=?", (match,)).fetchone()
    finally:
        con.close()
    return (int(row[0]), int(row[1])) if row and row[0] is not None and row[1] is not None else None


MIN_SHARE = 0.5            # the counter at the buzzer is at least this share of the official score
OVER = 2                   # and at most this far above it (a foul can be taken back)


def plausible(stream: tuple[int, int], official: tuple[int, int]) -> bool:
    """Whether a counter reading fits the official score: below it by what is added after the buzzer, not above."""
    return all(s <= o + OVER and s >= MIN_SHARE * o for s, o in zip(stream, official))


def final_scores(reads) -> dict[str, int]:
    """The last score of each alliance, from read_scores' table of change points (match_time_s, red, blue)."""
    if reads is None or not len(reads):
        return {}
    last = reads.sort_values("match_time_s").iloc[-1]
    return {"red": int(last["red"]), "blue": int(last["blue"])}


def check_clock_and_score(cfg, season, match: str, video: Path, timer) -> dict:
    """The match clock and the stream counter's final score of one match, against the official score."""
    from frctrack.ingest.match_clock import ClockError, read_clock
    from frctrack.ingest.overlay_score import read_scores

    row = {"match": match, "official": official_score(cfg.data, match)}
    try:
        clock = read_clock(video, season, cfg.ingest.clock, timer)
    except ClockError as e:
        return {**row, "clock": None, "clock_problem": str(e), "stream": None, "plausible": None}
    row["clock"] = (round(clock.auto_start_s, 1), round(clock.end_s, 1))
    try:
        reads = read_scores(video, clock, timer, season.overlay_timer_rois)
    except Exception as e:  # noqa: BLE001 - a bad frame must not stop the check of the other matches
        return {**row, "stream": None, "plausible": None, "score_problem": f"{type(e).__name__}: {e}"[:160]}
    stream = final_scores(reads) if len(reads) else {}
    row["stream"] = (stream["red"], stream["blue"]) if {"red", "blue"} <= set(stream) else None
    row["plausible"] = None if row["stream"] is None or row["official"] is None else plausible(row["stream"], row["official"])
    return row


def check_camera(cfg, year: int, match: str, video: Path, field, model) -> dict:
    """Whether the camera of this match's event is stored, or can be set up now by the keypoint model."""
    from frctrack.calibration.keypoints import calibrate_video, steady_view
    from frctrack.calibration.reference import load_references
    from frctrack.ingest.video import VideoReader

    if load_references(cfg.data, match.split("_")[0]):
        return {"camera": "stored"}
    if model is None:
        return {"camera": "none", "why": "no keypoint model given"}
    if not any(str(n).startswith(f"{year}:") for n in getattr(model, "names", {}).values()):
        return {"camera": "none", "why": f"the keypoint model has no classes for {year}"}
    reader = VideoReader(video)
    t = min(60.0, reader.duration_s / 2)
    found = calibrate_video(model, reader, t, [], field)
    if found is None:
        return {"camera": "none", "why": "too few field points agree on a camera" if steady_view(reader, t)
                else "the broadcast has no steady view of the field"}
    (cam, rms, region, used), _, _ = found
    return {"camera": "set up", "points": len(used), "rms_px": round(float(rms), 2)}


def advice(year: int, rows: list[dict], problems: list[str]) -> list[str]:
    """What to change, from what the matches showed."""
    out = [f"field file: {p}" for p in problems]
    n = len(rows)
    if not n:
        return out + [f"no match of {year} has a video: `add-video` your own files or harvest some"]
    no_clock = [r for r in rows if r.get("clock") is None]
    if no_clock:
        first = f"first: {no_clock[0]['match']}: {no_clock[0].get('clock_problem')}"
        if len(no_clock) * 2 <= n:
            out.append(f"clock not read in {len(no_clock)} of {n} ({first}): those broadcasts use other graphics; run them with "
                       "`--match-start-s`, or add the overlay band they use to `overlay_timer_rois` if it is common")
        else:
            out.append(f"clock not read in {len(no_clock)} of {n}: check `overlay_timer_rois` (where the m:ss clock sits) and "
                       f"`auto_s`/`teleop_s` of {year} in seasons.yaml ({first})")
    unread = [r for r in rows if r.get("clock") and r.get("stream") is None]
    if unread:
        out.append(f"no score counter read in {len(unread)} of {n}: this broadcast's graphics differ; the score reader "
                   f"looks for the red and blue counters next to the clock, so check the overlay in {unread[0]['match']}")
    differ = [r for r in rows if r.get("plausible") is False]
    if differ:
        r = differ[0]
        out.append(f"stream score does not fit the official one in {len(differ)} of {n} (first: {r['match']} read "
                   f"{r['stream']}, official {r['official']}; the counter is expected to be a little below it): the digits are "
                   "being misread or the counter moved; look at the overlay of that match")
    cam = [r for r in rows if r.get("camera") == "none"]
    if cam:
        out.append(f"camera not set up in {len(cam)} of {n} ({cam[0].get('why')}): mark a few events by hand with "
                   f"`calibrate`, then `keypoint-dataset` and `train-keypoints` so the model learns {year}'s landmarks")
    return out


def check_season(cfg, year: int, season, field, field_file: Path, matches: list[str], timer, model=None,
                 camera: bool = True, say=print) -> dict:
    """Run the checks on `matches`; returns {rows, problems, advice}. `field_file` is the season's field yaml."""
    import yaml

    from frctrack.harvest.download import kept_video
    from frctrack.season import validate_field

    problems = validate_field(yaml.safe_load(Path(field_file).read_text(encoding="utf-8")) or {})
    rows = []
    for m in matches:
        video = kept_video(cfg.data, m)
        if video is None:
            say(f"{m}: no video")
            continue
        row = check_clock_and_score(cfg, season, m, video, timer)
        if camera:
            row.update(check_camera(cfg, year, m, video, field, model))
        say(format_row(row))
        rows.append(row)
    return {"rows": rows, "problems": problems, "advice": advice(year, rows, problems)}


def format_row(r: dict) -> str:
    clock = f"clock {r['clock'][0]:.0f}-{r['clock'][1]:.0f}s" if r.get("clock") else "clock NOT READ"
    if r.get("stream"):
        score = f"stream {r['stream'][0]}-{r['stream'][1]} official {r['official'][0]}-{r['official'][1]}" \
            if r.get("official") else f"stream {r['stream'][0]}-{r['stream'][1]} (no official score)"
        if r.get("official"):
            score += f" ({r['stream'][0] - r['official'][0]:+d}/{r['stream'][1] - r['official'][1]:+d})"
        score += "  ok" if r.get("plausible") else ("  IMPLAUSIBLE" if r.get("plausible") is False else "")
    else:
        score = "score NOT READ" if r.get("clock") else ""
    cam = ""
    if "camera" in r:
        cam = {"stored": "camera stored", "set up": f"camera set up ({r.get('points')} pts, rms {r.get('rms_px')} px)"}.get(
            r["camera"], f"camera NOT set up ({r.get('why')})")
    return f"{r['match']:<18} {clock:<22} {score:<48} {cam}".rstrip()


def summary(rows: list[dict]) -> str:
    n = len(rows)
    clock = sum(1 for r in rows if r.get("clock"))
    read = sum(1 for r in rows if r.get("stream"))
    with_official = [r for r in rows if r.get("plausible") is not None]
    fits = sum(1 for r in with_official if r["plausible"])
    cams = sum(1 for r in rows if r.get("camera") in ("stored", "set up"))
    cam = f", camera ready {cams}/{n}" if any("camera" in r for r in rows) else ""
    return (f"{n} matches: clock read {clock}, score counter read {read}, counter fits the official score "
            f"{fits}/{len(with_official)}{cam}")
