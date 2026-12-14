"""frctrack command line."""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from pathlib import Path

from frctrack import env
from frctrack.config import Config, load_config


def _years(s: str) -> range:
    a, _, b = s.partition("-")
    return range(int(a), int(b or a) + 1)


def _setup(args) -> Config:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    for item in getattr(args, "set", None) or []:
        cfg = _override(cfg, item)
    env.setup(cfg.data)
    for tool in ("ffmpeg", "ffprobe"):
        env.require_tool(tool)
    return cfg


def _match_json(cfg: Config, match_key: str) -> dict | None:
    """The Blue Alliance's match record (final score) for 3D replays; None when unavailable.

    An uploaded video has no record there, and a missing API key is never a reason to stop."""
    from frctrack.identity.schedule import own_record

    if own_record(cfg.data, match_key) is not None:
        return None
    try:
        return _tba(cfg).get(f"/match/{match_key}")
    except (Exception, SystemExit) as e:  # noqa: BLE001  (no API key, offline: the replay just has no score)
        logging.getLogger(__name__).warning("no TBA match record for %s: %s", match_key, e)
        return None


def _override(cfg: Config, item: str) -> Config:
    """`section.key=value` (value parsed as YAML), e.g. detection.conf_low=0.05."""
    import yaml

    path, _, raw = item.partition("=")
    section, key = path.split(".", 1)
    sub = getattr(cfg, section)
    if not hasattr(sub, key):
        raise SystemExit(f"--set: unknown key {path}")
    return dataclasses.replace(cfg, **{section: dataclasses.replace(sub, **{key: yaml.safe_load(raw)})})


def _tba(cfg: Config):
    from frctrack.harvest.tba import TbaClient

    return TbaClient(cfg.tba, cfg.data / "tba_cache", env.tba_api_key())


class _LazyTba:
    """The Blue Alliance client, built only when something is actually asked of it, so a machine without
    an API key can still process any match it has the teams of."""

    def __init__(self, cfg: Config):
        self._cfg, self._client = cfg, None

    def get(self, *args, **kwargs):
        if self._client is None:
            self._client = _tba(self._cfg)
        return self._client.get(*args, **kwargs)


def year_report(manifest) -> str:
    import pandas as pd

    df = pd.DataFrame([dict(r) for r in manifest.query(
        """SELECT m.year,
                  COUNT(DISTINCT m.event_key) AS events,
                  COUNT(*) AS matches,
                  SUM(m.video_id IS NOT NULL) AS with_video,
                  SUM(m.selected) AS selected,
                  SUM(m.download_status IN ('frames_done','kept')) AS done,
                  SUM(m.download_status='failed') AS failed,
                  SUM(m.frames_extracted) AS frames,
                  ROUND(SUM(m.bytes_on_disk)/1073741824.0, 2) AS gb
           FROM matches m GROUP BY m.year ORDER BY m.year""")])
    return df.to_string(index=False)


def cmd_harvest(args) -> None:
    from frctrack.harvest.download import Harvester
    from frctrack.harvest.manifest import Manifest
    from frctrack.harvest.select import pilot_keys, select_matches
    from frctrack.harvest.tba import crawl

    cfg = _setup(args)
    env.require_tool("deno")
    client = _tba(cfg)
    manifest = Manifest(cfg.manifest_path)
    status = client.get("/status", max_age_s=cfg.tba.current_season_max_age_s)
    years = args.years or range(cfg.harvest.years[0], cfg.harvest.years[1] + 1)
    crawl(client, manifest, years, status["current_season"])
    select_matches(manifest, cfg.harvest)
    if not args.crawl_only:
        if args.pilot:
            keys = pilot_keys(manifest, cfg.harvest)
        else:
            keys = [r[0] for r in manifest.query(
                "SELECT match_key FROM matches WHERE selected=1 AND year BETWEEN ? AND ? "
                "ORDER BY keep_video DESC, year DESC, match_key", (years[0], years[-1]))]
        import time

        harvester = Harvester(cfg, manifest)
        cooldown = cfg.harvest.bot_cooldown_s
        attempt = 0
        while attempt < cfg.harvest.max_attempts:            # later passes retry transient failures
            harvester.bot_blocked.clear()
            results = harvester.run(keys)
            by: dict[str, int] = {}
            for r in results:
                by[r.status] = by.get(r.status, 0) + 1
            logging.info("harvest pass %d: %s", attempt + 1, by)
            if harvester.bot_blocked.is_set():
                logging.warning("YouTube bot check: cooling down %.0f min", cooldown / 60)
                time.sleep(cooldown)
                cooldown = min(cooldown * 2, cfg.harvest.bot_cooldown_max_s)
                continue                                     # a cool-down does not use up a pass
            cooldown = cfg.harvest.bot_cooldown_s
            attempt += 1
            if not by.get("failed") or by.get("skipped_budget"):
                break
    print(year_report(manifest))


def cmd_new_season(args) -> None:
    """Add a game: its field file from the WPILib AprilTag layout json, and its entry in seasons.yaml."""
    from frctrack.season import new_season

    out = new_season(args.config.resolve().parent / "config", args.year, args.layout, like=args.like,
                     game=args.game or "", length=args.length_m, width=args.width_m, auto_s=args.auto_s,
                     teleop_s=args.teleop_s, keypoints_like=args.keypoints_like, force=args.force)
    print(f"{args.year}: {out['tags']} tags -> {out['field']}; season entry (broadcast conventions of {out['like']}) "
          f"in {out['seasons']}")
    if out["structures"]:
        print(f"found {out['structures']} structure(s) from the tag poses: written as obstacles, corners as landmarks")
    for p in out["problems"]:
        print("!", p)
    for n in out["notes"]:
        print("note:", n)
    print("next: edit the zones in the field file, then `season-check --year", args.year, "`")


def cmd_season_check(args) -> None:
    """Is a game ready? Clock, stream score and camera set-up on a few of its matches, with what to change."""
    from frctrack.ingest.match_clock import TimerReader
    from frctrack.season_check import check_season, pick_matches, summary

    cfg = _setup(args)
    season = _seasons(args)[args.year]
    field = _field(args, args.year)
    matches = args.matches.split(",") if args.matches else pick_matches(cfg.data, args.year, args.n)
    model = None
    if not args.no_camera:
        from ultralytics import YOLO

        path = cfg.data / "models" / "keypoints" / (args.keypoints or cfg.calibration.keypoints) / "best.pt"
        model = YOLO(str(path)) if path.exists() else None
    out = check_season(cfg, args.year, season, field, args.config.resolve().parent / "config" / season.field, matches,
                       TimerReader(cfg.data / ".cache" / "easyocr", gpu=not args.cpu), model, camera=not args.no_camera)
    print(summary(out["rows"]))
    for line in out["advice"]:
        print("!", line)
    if not out["advice"]:
        print("ready: nothing to change")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")


def cmd_add_video(args) -> None:
    """Use your own file as a match's video. A downloaded video is never replaced; a file added before is."""
    from frctrack.harvest.download import kept_video
    from frctrack.ingest.importing import import_video

    cfg = _setup(args)
    note = cfg.data / "app" / "own" / f"{args.match}.txt"          # which videos came from the user's own files
    have = kept_video(cfg.data, args.match)
    if have is not None and not note.exists():
        raise SystemExit(f"{args.match} already has a downloaded video: {have}")
    dest = have or cfg.data / "videos" / args.match[:4] / args.match.split("_")[0] / f"{args.match}.mp4"
    print(f"{args.match}: {import_video(args.video, dest)} -> {dest}")
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(str(args.video.resolve()), encoding="utf-8")


def cmd_read_teams(args) -> None:
    """The six teams of an uploaded video, read from the scoreboard of the broadcast, into its record."""
    from frctrack.harvest.download import kept_video
    from frctrack.harvest.manifest import Manifest
    from frctrack.identity.schedule import own_record, set_own_teams
    from frctrack.ingest.match_clock import TimerReader
    from frctrack.ingest.overlay_teams import read_teams
    from frctrack.run import match_clock

    cfg = _setup(args)
    record = own_record(cfg.data, args.match)
    if record is None:
        raise SystemExit(f"{args.match} is not an uploaded video")
    if len(record.get("red") or []) == 3 and len(record.get("blue") or []) == 3 and not args.force:
        print(f"{args.match}: the teams are given: {record['red']} vs {record['blue']}")
        return
    video = kept_video(cfg.data, args.match)
    if video is None:
        raise SystemExit(f"video not found for {args.match}")
    season = _seasons(args)[int(args.match[:4])]
    timer = TimerReader(cfg.data / ".cache" / "easyocr")
    clock = match_clock(cfg, season, video, args.match_start_s, timer)
    known: set[int] = set()
    try:
        for r in Manifest(cfg.manifest_path).query("SELECT red_teams, blue_teams FROM matches WHERE red_teams IS NOT NULL"):
            known.update(json.loads(r["red_teams"]) + json.loads(r["blue_teams"]))
    except Exception:  # noqa: BLE001  (no list of teams: every number is possible)
        known = set()
    found = read_teams(video, clock, timer, season.overlay_timer_rois, known or None) if season.overlay_timer_rois else None
    if found is None:
        raise SystemExit("cannot read the team numbers from the scoreboard")      # never a guess: the numbers are the point
    set_own_teams(cfg.data, args.match, found["red"], found["blue"], "scoreboard")
    print(f"{args.match}: teams from the scoreboard: red {found['red']} blue {found['blue']}")


def cmd_keep(args) -> None:
    """Download full videos (kept) for N qualification matches from distinct events; with
    --heldout they are appended to data/splits/heldout.yaml and never used for training."""
    import random

    import yaml

    from frctrack.harvest.download import Harvester
    from frctrack.harvest.manifest import Manifest

    cfg = _setup(args)
    env.require_tool("deno")
    manifest = Manifest(cfg.manifest_path)
    split = cfg.data / "splits" / "heldout.yaml"
    held = yaml.safe_load(split.read_text())["matches"] if split.exists() else []
    if args.matches:
        keys = args.matches
    else:
        rows = manifest.query(
            "SELECT match_key, event_key FROM matches WHERE year=? AND comp_level='qm' AND video_id IS NOT NULL "
            "AND download_status IN ('pending','failed') AND attempts < ? ORDER BY match_key",
            (args.year, cfg.harvest.max_attempts))
        used = {r[0] for r in manifest.query("SELECT DISTINCT event_key FROM matches WHERE download_status IN ('frames_done','kept')")}
        by_event: dict[str, list[str]] = {}
        for r in rows:
            if r["event_key"] not in used:
                by_event.setdefault(r["event_key"], []).append(r["match_key"])
        rng = random.Random(cfg.harvest.seed + args.year)
        events = rng.sample(sorted(by_event), min(len(by_event), args.n * 2))
        keys = [rng.choice(by_event[e]) for e in events]
    for k in keys:
        manifest.execute("UPDATE matches SET keep_video=1, selected=1, download_status='pending', attempts=0 "
                         "WHERE match_key=?", (k,))
    harvester = Harvester(cfg, manifest)
    kept: list[str] = []
    for _ in range(cfg.harvest.max_attempts):
        kept += [r.match_key for r in harvester.run([k for k in keys if k not in kept]) if r.status == "kept"]
        if len(kept) >= (len(keys) if args.matches else args.n):
            break
    kept = kept if args.matches else kept[:args.n]
    if args.heldout:
        split.parent.mkdir(parents=True, exist_ok=True)
        split.write_text(yaml.safe_dump({"matches": sorted(set(held) | set(kept))}))
    print("kept:", " ".join(kept))


def cmd_survey(args) -> None:
    from frctrack.harvest.manifest import Manifest
    from frctrack.harvest.survey import run_survey

    cfg = _setup(args)
    env.require_tool("deno")
    manifest = Manifest(cfg.manifest_path)
    years = args.years or range(cfg.harvest.years[0], cfg.harvest.years[1] + 1)
    print(run_survey(cfg, manifest, years))


def _seasons(args):
    from frctrack.config import load_seasons

    return load_seasons(args.config.resolve().parent / "config" / "seasons.yaml")


def _timer_reader(cfg: Config):
    from frctrack.ingest.match_clock import TimerReader

    return TimerReader(cfg.data / ".cache" / "easyocr")


def cmd_sample(args) -> None:
    from frctrack.harvest.download import kept_video
    from frctrack.ingest.match_clock import ClockError, read_clock
    from frctrack.ingest.sample_frames import export

    cfg = _setup(args)
    video = kept_video(cfg.data, args.match)
    if video is None:
        raise SystemExit(f"no kept video for {args.match}")
    season = _seasons(args)[int(args.match[:4])]
    try:
        clock = read_clock(video, season, cfg.ingest.clock, _timer_reader(cfg))
    except ClockError as e:
        logging.warning("match clock unavailable (%s); exporting the whole video", e)
        clock = None
    out = cfg.data / "labeling" / args.match
    frames = export(video, out, args.fps or cfg.harvest.sample_fps, clock)
    print(f"{len(frames)} frames -> {out}")


def cmd_autolabel(args) -> None:
    import csv

    from frctrack.detection.autolabel import run_round
    from frctrack.detection.dataset import label_dir
    from frctrack.detection.infer import Detector
    from frctrack.detection.train_detector import detector_weights
    from frctrack.harvest.manifest import Manifest
    from frctrack.ingest.sample_frames import clock_from_frames, pick_for_labeling

    cfg = _setup(args)
    manifest = Manifest(cfg.manifest_path)
    seasons = _seasons(args)
    reader = _timer_reader(cfg)
    detector = Detector(detector_weights(cfg, args.detector), cfg.detection, augment=args.tta) if args.detector else None
    if args.frames_from:
        # Reuse exactly the frames of an earlier round (e.g. to add detections to its labels).
        from frctrack.detection.dataset import collect

        rows = {(r["match_key"], r["frame_idx"]): cfg.data / r["path"] for r in manifest.query(
            "SELECT match_key, frame_idx, path FROM frames")}
        picked = [(mk, idx, rows[(mk, idx)]) for (mk, idx) in sorted(collect(cfg.data, [args.frames_from]))
                  if (mk, idx) in rows]
        order = run_round(cfg.data, picked, args.round, season_masks(seasons, args.year), detector, args.base, args.keep_conf)
        print(f"{len(order)} frames labeled into {label_dir(cfg.data, args.round)}")
        return
    from frctrack.detection.dataset import heldout_matches

    held = heldout_matches(cfg.data)
    if args.survey:
        # Season-survey frames (data/survey/<year>/frames/<match>/<nn>.jpg, every season): a video-frame
        # round, so images are copied next to the labels; each season with its own overlay masks.
        import shutil

        from frctrack.detection.dataset import image_dir

        n = 0
        for year in sorted(seasons):
            picked = []
            for img in sorted((cfg.data / "survey" / str(year) / "frames").glob("*/*.jpg")):
                mk = img.parent.name
                if mk in held:
                    continue
                dst = image_dir(cfg.data, args.round) / mk / f"{int(img.stem):06d}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copy2(img, dst)
                picked.append((mk, int(img.stem), dst))
            if picked:
                n += len(run_round(cfg.data, picked, args.round, seasons[year].overlay_masks, detector, args.base,
                                   args.keep_conf))
        print(f"{n} survey frames labeled into {label_dir(cfg.data, args.round)}")
        return
    matches = [r["match_key"] for r in manifest.query(
        "SELECT match_key FROM matches WHERE year=? AND download_status IN ('frames_done','kept') "
        "AND quality_tier IN ('tier_a','tier_b') ORDER BY match_key", (args.year,)) if r["match_key"] not in held]
    if args.new_only:            # matches with labels in no round yet (e.g. newly imported videos)
        labelled = {d.name for d in (cfg.data / "labels" / "detect").glob("*/*") if d.is_dir()}
        matches = [mk for mk in matches if mk not in labelled]
    season = seasons[args.year]
    picked = []
    for mk in matches:
        rows = manifest.query("SELECT frame_idx, video_t_s, path FROM frames WHERE match_key=? ORDER BY frame_idx", (mk,))
        if args.fast_pick:          # no clock OCR: the middle 80% of a match video is almost all match play
            clock, rows = None, rows[len(rows) // 10:len(rows) - len(rows) // 10]
        else:
            clock = clock_from_frames(cfg.data, rows, season, cfg.ingest.clock, reader, mk)
        sel = pick_for_labeling(rows, args.per_match, clock, seed=cfg.harvest.seed)
        picked += [(mk, r["frame_idx"], cfg.data / r["path"]) for r in sel]
        logging.info("%s: clock=%s, %d frames", mk, "yes" if clock else "no", len(sel))
    order = run_round(cfg.data, picked, args.round, season.overlay_masks, detector, args.base, args.keep_conf)
    with open(label_dir(cfg.data, args.round) / "review_order.csv", "w", newline="") as f:
        csv.writer(f).writerows([("match_key", "frame_idx", "uncertainty"), *order])
    print(f"{len(order)} frames labeled into {label_dir(cfg.data, args.round)}")


def season_masks(seasons, year: int):
    return seasons[year].overlay_masks


def cmd_eval_detector(args) -> None:
    from frctrack.detection.train_detector import detector_weights, evaluate
    from frctrack.harvest.manifest import Manifest

    cfg = _setup(args)
    out = evaluate(cfg, Manifest(cfg.manifest_path), detector_weights(cfg, args.weights), args.rounds)
    tag = "" if args.rounds == ["gold"] else "_" + "+".join(args.rounds)      # gold keeps its historical file name
    f = cfg.data / "models" / "detector" / args.weights / f"heldout_metrics{tag}.json"
    f.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def cmd_mine_temporal(args) -> None:
    import numpy as np

    from frctrack.calibration.reference import ReferenceCalibrator, load_references
    from frctrack.detection.infer import Detector
    from frctrack.detection.temporal import mine_video
    from frctrack.detection.train_detector import detector_weights
    from frctrack.detection.dataset import heldout_matches
    from frctrack.harvest.download import kept_video

    cfg = _setup(args)
    det = Detector(detector_weights(cfg, args.detector), cfg.detection, augment=True)
    held = heldout_matches(cfg.data)
    for m in args.matches:
        if m in held:
            print(f"skip held-out {m}")
            continue
        from frctrack.detection.dataset import label_dir

        if (label_dir(cfg.data, args.round) / m).exists():
            print(f"skip {m}: already mined")
            continue
        season = _seasons(args)[int(m[:4])]
        meta = json.loads((cfg.paths.runs / m / "run_meta.json").read_text())
        refs = load_references(cfg.data, m.split("_")[0])
        cal = ReferenceCalibrator(refs, cfg.calibration, season.overlay_masks) if refs else None

        def usable(f, im, boxes, cal=cal):
            if cal is None:
                return [True] * len(boxes)
            c = cal.update(im, False)
            g = np.array([[(b[0] + b[2]) / 2, b[3]] for b in boxes])
            return list(c.usable(g)) if c.valid else [False] * len(boxes)

        clk = meta["clock"]
        n = mine_video(Path(kept_video(cfg.data, m)), det, usable, args.round, cfg.data, m,
                       clk["auto_start_s"], clk["teleop_start_s"] + clk["teleop_s"], masks=season.overlay_masks)
        print(f"{m}: {n} frames")


def cmd_review_batch(args) -> None:
    from ultralytics import YOLO

    from frctrack.detection.dataset import heldout_matches
    from frctrack.detection.review import make_batch, pick_pool
    from frctrack.detection.train_detector import detector_weights
    from frctrack.harvest.manifest import Manifest

    cfg = _setup(args)
    held = heldout_matches(cfg.data)
    weights = {int(k): float(v) for k, v in (kv.split(":") for kv in args.years)}
    used: set[tuple[str, int]] = set()
    for f in (cfg.data / "review").glob("*/items.json"):          # never the same frame in two batches
        used |= {(it["match"], it["frame"]) for it in json.loads(f.read_text())}
    model = YOLO(str(detector_weights(cfg, args.detector)))
    other = YOLO(str(detector_weights(cfg, args.also))) if args.also else None
    if args.also:        # the detector's blind spots: frames where the other model confidently sees more robots
        from frctrack.detection.review import disagreement_pool

        frames = disagreement_pool(Manifest(cfg.manifest_path), cfg.data, model, other, held, args.n * 12, args.n * 2,
                                   args.seed, per_match=args.per_match)
    else:
        frames = pick_pool(Manifest(cfg.manifest_path), args.n * 2, args.seed, weights, held,
                           only=held if args.heldout else None, per_match=args.per_match)
    frames = [f for f in frames if (f[0], f[1]) not in used][:args.n]
    root = make_batch(cfg.data, args.name, frames, model, args.seed, 0.0 if args.heldout else args.seed_frac,
                      extra_model=other)
    print(f"{len(frames)} review images in {root / 'img'}")


def cmd_eval_recall(args) -> None:
    from ultralytics import YOLO

    from frctrack.detection.review import eval_recall
    from frctrack.detection.train_detector import detector_weights

    cfg = _setup(args)
    res = eval_recall(YOLO(str(detector_weights(cfg, args.weights))), cfg.data, args.round)
    f = cfg.data / "models" / "detector" / args.weights / f"recall_{args.round}.json"
    f.write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


def cmd_augment_round(args) -> None:
    from ultralytics import YOLO

    from frctrack.detection.review import augment_round
    from frctrack.detection.train_detector import detector_weights

    cfg = _setup(args)
    print(json.dumps(augment_round(cfg.data, args.round, YOLO(str(detector_weights(cfg, args.detector))), args.conf)))


def cmd_review_apply(args) -> None:
    from frctrack.detection.review import apply

    cfg = _setup(args)
    for name in args.names:
        print(name, json.dumps(apply(cfg.data, name, args.round)))


def cmd_mine_tracks(args) -> None:
    from frctrack.calibration.reference import load_references
    from frctrack.detection.dataset import heldout_matches
    from frctrack.detection.temporal import mine_confirmed
    from frctrack.harvest.download import kept_video

    cfg = _setup(args)
    held = heldout_matches(cfg.data)
    for run in map(Path, args.runs):
        if run.name in held:
            print(f"skip held-out {run.name}")
            continue
        regions = {r.name: r.region for r in load_references(cfg.data, run.name.split("_")[0])}
        avoid = frozenset(int(f.stem) for d in (cfg.data / "labels" / "detect").glob("rM*") if d.is_dir()
                          and d.name != args.round and not d.name.endswith("_images")
                          for f in (d / run.name).glob("*.txt"))
        n = mine_confirmed(run, Path(kept_video(cfg.data, run.name)), regions, args.round, cfg.data, args.per_match,
                           avoid=avoid)
        print(f"{run.name}: {n} frames")


def cmd_clean_labels(args) -> None:
    from frctrack.detection.autolabel import clean_round

    cfg = _setup(args)
    kept, removed = clean_round(cfg.data, args.src, args.dst, args.max_frac)
    print(f"{args.src} -> {args.dst}: kept {kept}, removed {removed} static boxes")


def cmd_train_detector(args) -> None:
    from frctrack.detection.train_detector import train
    from frctrack.harvest.manifest import Manifest

    cfg = _setup(args)
    if args.base or args.batch:          # a different base checkpoint (e.g. yolo11m.pt) or batch size
        cfg = dataclasses.replace(cfg, detection=dataclasses.replace(
            cfg.detection, model=args.base or cfg.detection.model, batch=args.batch or cfg.detection.batch))
    init = cfg.data / "models" / "detector" / args.init / "best.pt" if args.init else None
    if args.base and init is None:
        from frctrack.detection.train_detector import weights_path

        init = weights_path(cfg, cfg.detection.model)
    print(train(cfg, Manifest(cfg.manifest_path), args.stage, args.rounds, args.epochs, init, args.name))


def _field(args, year: int):
    from frctrack.calibration.field import load_field

    season = _seasons(args)[year]
    if season.field is None:
        raise SystemExit(f"no field geometry for {year}")
    return load_field(args.config.resolve().parent / "config", year, season.field)


def cmd_calibrate(args) -> None:
    import cv2
    import numpy as np

    from frctrack.calibration import manual
    from frctrack.harvest.download import kept_video
    from frctrack.ingest.video import VideoReader

    cfg = _setup(args)
    year = int(args.match[:4])
    field = _field(args, year)
    video = Path(args.video or kept_video(cfg.data, args.match))
    reader = VideoReader(video)
    frame = reader.frame_at(args.t)
    event_key = args.match.split("_")[0]
    name = args.name or f"{args.match}_t{int(args.t)}"
    auto = {}
    if args.keypoints:
        # Automatic: field keypoints predicted on frames around --t (static camera), camera fitted to them.
        from ultralytics import YOLO

        from frctrack.calibration.keypoints import calibrate_video, keypoint_names, steady_view
        from frctrack.calibration.reference import save_reference

        model = YOLO(str(cfg.data / "models" / "keypoints" / args.keypoints / "best.pt"))
        found = calibrate_video(model, reader, args.t, keypoint_names(_keypoint_fields(args)), field)
        if found is None:
            if not steady_view(reader, args.t):
                raise SystemExit("automatic calibration failed: this video has no steady view of the field")
            raise SystemExit("automatic calibration failed: too few field points agree on a camera; mark points by hand")
        (cam, rms, region, used), image, t = found
        frame = reader.frame_at(t)
        name = args.name or f"{args.match}_t{int(t)}"
        ref = save_reference(cfg.data, event_key, name, image, {k: v.tolist() for k, v in used.items()},
                             field.points3d, region, {}, cfg.calibration.max_reproj_px, fitted=(cam, rms))
    elif args.auto:
        from frctrack.calibration.tags import TagDetector, as_points, observe

        region = json.loads(args.points.read_text()).get("region") if args.points else None
        frames = [reader.frame_at(t).image for t in np.linspace(5, reader.duration_s - 5, args.frames)]
        obs = observe(frames, TagDetector(), set(field.apriltags), region)
        print("auto tags:", [(o.tag_id, o.n_frames, round(o.spread_px, 2)) for o in obs])
        auto = as_points(obs)
    if args.keypoints:
        pass
    elif args.points or auto:
        try:
            ref = manual.from_file(cfg.data, event_key, name, frame.image, field, args.points, auto,
                                   max_rms_px=cfg.calibration.max_reproj_px)
        except ValueError as e:
            raise SystemExit(f"calibration failed: {e}. Mark tag centres / landmarks in a --points file, "
                             "or run without --auto/--points for the interactive tool.")
    else:
        ref = manual.interactive(cfg.data, event_key, name, frame.image, field)
        if ref is None:
            return
    out = cfg.data / "calib" / event_key / f"{name}_overlay.jpg"
    cv2.imwrite(str(out), manual.overlay(frame.image, ref.floor_map, field))
    pts3d = field.points3d
    res = {k: round(float(np.linalg.norm(ref.camera.project(pts3d[k][None])[0] - np.asarray(v))), 1)
           for k, v in ref.points.items()}
    print("point residuals (px):", res)
    print(f"{name}: rms {ref.rms_px:.2f}px, k1 {ref.camera.k1:+.3f}, camera at {ref.camera.position().round(1)}; "
          f"overlay -> {out}")


def cmd_refine_calibration(args) -> None:
    """Refit each event reference to the field tags found by their expected appearance (tag_search.py),
    which includes the small ones on the end walls. The original file is kept as <name>.json.orig."""
    import numpy as np

    from frctrack.calibration.reference import calib_dir, load_references
    from frctrack.calibration.register import Registrar
    from frctrack.calibration.tag_search import median_view, refine
    from frctrack.ingest.video import VideoReader

    cfg = _setup(args)
    for ev in args.events or sorted(p.name for p in (cfg.data / "calib").iterdir() if p.is_dir()):
        year = int(ev[:4])
        videos = sorted((cfg.data / "videos" / str(year) / ev).glob("*.mp4"))
        refs = load_references(cfg.data, ev)
        if not videos or not refs:
            print(f"{ev}: skipped, no kept video or no reference")
            continue
        field = _field(args, year)
        for ref in refs:
            own = ref.name.rsplit("_t", 1)[0]
            reader = VideoReader(next((v for v in videos if v.stem == own), videos[0]))
            times = np.linspace(0.12, 0.88, args.frames) * reader.duration_s
            view = median_view([reader.frame_at(t).image for t in times], ref.image,
                               Registrar(ref.image, min_inliers=cfg.calibration.min_inliers))
            out = refine(view, ref.camera, field.apriltags, field.points3d, ref.region)
            if out is None:
                print(f"{ev} {ref.name}: kept as it is, too few tags found to refit")
                continue
            cam, rms, points = out
            off = [float(np.linalg.norm(ref.camera.project(field.points3d[k][None])[0] - v)) for k, v in points.items()]
            print(f"{ev} {ref.name}: {len(points)} tags. The stored camera was {np.median(off):.1f} px from them "
                  f"(worst {max(off):.1f}); refitted: rms {rms:.1f} px, k1 {cam.k1:+.3f}, principal point "
                  f"({cam.cx:.0f}, {cam.cy:.0f})")
            if args.dry_run:
                continue
            f = calib_dir(cfg.data, ev) / f"{ref.name}.json"
            backup = f.with_suffix(".json.orig")
            if not backup.exists():
                backup.write_bytes(f.read_bytes())
            d = json.loads(f.read_text())
            d.update(camera=cam.to_json(), rms_px=rms, points=points, lines={})
            f.write_text(json.dumps(d, indent=2))


def cmd_train_ocr(args) -> None:
    import pandas as pd

    from frctrack.detection.dataset import heldout_matches
    from frctrack.identity.train_ocr import train

    cfg = _setup(args)
    out = cfg.data / "models" / "ocr" / args.name
    from frctrack.identity.inherit_labels import load_labels

    crops = None if args.synth_only else load_labels(cfg.data / "labels" / "ocr", args.labels)
    init = cfg.data / "models" / "ocr" / args.init / "best.pt" if args.init else None
    print(train(out, cfg.data, crops, heldout_matches(cfg.data), epochs=args.epochs,
                synth_samples=0 if init else args.synth_samples, synth_epochs=args.synth_epochs, init=init,
                workers=args.workers))


def cmd_train_reader(args) -> None:
    from frctrack.detection.dataset import heldout_matches
    from frctrack.identity.train_trocr import train

    cfg = _setup(args)
    init = cfg.data / "models" / "ocr" / args.init if args.init else None
    out = train(cfg.data / "models" / "ocr" / args.name, cfg.data, heldout_matches(cfg.data), epochs=args.epochs,
                batch=args.batch, lr=args.lr, n_synth=args.synth, workers=args.workers, init=init)
    print(out["epochs"][-1])


def cmd_renumber(args) -> None:
    from frctrack.detection.dataset import heldout_matches
    from frctrack.identity.renumber import make
    from frctrack.identity.train_trocr import VAL_MATCHES

    cfg = _setup(args)
    skip = set(heldout_matches(cfg.data)) | set(VAL_MATCHES)
    print(make(cfg.data, cfg.data / "models" / "ocr" / args.checker / "best.pt", skip, workers=args.workers),
          "repainted crops")


def cmd_collect_robots(args) -> None:
    from frctrack.identity.robot_pictures import collect

    cfg = _setup(args)
    for run in args.runs:
        try:
            print(run, collect(Path(run), cfg.data / "crops" / "robots", cfg.identity), "pictures")
        except (OSError, KeyError, ValueError) as e:
            print(run, "skipped:", type(e).__name__, e)


def cmd_train_appearance(args) -> None:
    from frctrack.detection.dataset import eval_only_matches, heldout_matches
    from frctrack.harvest.manifest import Manifest
    from frctrack.identity.schedule import get_schedule
    from frctrack.identity.train_appearance import train

    cfg = _setup(args)
    skip = set(heldout_matches(cfg.data)) | eval_only_matches(cfg.data) | set(args.exclude)
    manifest, teams = Manifest(cfg.manifest_path), set()
    for match in sorted(skip):
        try:
            s = get_schedule(match, manifest)
        except KeyError:
            logging.getLogger(__name__).warning("%s is not in the manifest: its teams are not excluded", match)
            continue
        teams |= {int(t) for t in (*s.red, *s.blue)}
    print(train(cfg.data / "models" / "appearance" / args.name, cfg.data / "crops" / "robots", skip, teams,
                steps=args.steps, workers=args.workers))


def cmd_inherit(args) -> None:
    from frctrack.identity.inherit_labels import bootstrap_labels, inherit, load_labels, write_match_labels

    cfg = _setup(args)
    tags = {int(k): int(v) for k, v in (t.split("=") for t in args.tag)} if args.tag else None
    if args.easyocr:
        import easyocr

        from frctrack.identity.ocr import OcrModel

        reader = easyocr.Reader(["en"], gpu=True, model_storage_directory=str(cfg.data / ".cache" / "easyocr"), verbose=False)
        w = cfg.data / "models" / "ocr" / args.ocr / "best.pt" if args.ocr else None
        new = bootstrap_labels(Path(args.run), cfg.data, reader, OcrModel(w) if w and w.exists() else None)
    else:
        new = inherit(Path(args.run), args.min_confidence, tags=tags)
    labels = cfg.data / "labels" / "ocr"
    write_match_labels(labels, new, Path(args.run).name)
    table = load_labels(labels)
    print(f"{len(new)} crops labelled from {args.run}; {len(table)} crops from {table['match_key'].nunique()} matches")


def cmd_label_roles(args) -> None:
    from frctrack.analytics.label_roles import label

    cfg = _setup(args)
    runs = sorted(d for d in cfg.paths.runs.iterdir() if (d / "analytics" / "roles.csv").exists())
    n = label(runs, lambda m: _field(args, int(m[:4])), cfg.data / "labels" / "roles.csv", args.n)
    print(f"labelled {n} windows")


def cmd_train_roles(args) -> None:
    import pandas as pd

    from frctrack.analytics import roles
    from frctrack.analytics.interactions import proximity_events, resample

    cfg = _setup(args)
    labels = pd.read_csv(cfg.data / "labels" / "roles.csv")
    # Labels name a team's window; identities can change when a match is re-run, so labelled matches
    # are frozen at labelling time (labels/roles_runs/<match>/tracks.parquet). Features are recomputed.
    snap = cfg.data / "labels" / "roles_runs"
    feats, tls = [], {}
    for match, g in labels.groupby("match_key"):
        tl = tls[match] = resample(pd.read_parquet(snap / match / "tracks.parquet"), cfg.analytics.hz)
        w = roles.window_features(tl, _field(args, int(match[:4])),
                                  proximity_events(tl, cfg.analytics, same_alliance=False), cfg.roles)
        w["match_key"] = match
        feats.append(w.merge(g[["team", "t0", "role"]].rename(columns={"role": "label"}), on=["team", "t0"]))
    df = pd.concat(feats, ignore_index=True)
    out = {"v2": roles.train_v2(df, df["label"], df["match_key"], cfg.roles, cfg.data / "models" / "roles" / args.name)}
    if args.irl:
        # Optional Phase 10: max-entropy IRL reward weights as extra features; kept only if better.
        from frctrack.analytics.irl import FEATURE_NAMES, window_rewards

        parts = [window_rewards(tls[match], _field(args, int(match[:4])), g) for match, g in df.groupby("match_key")]
        df = df.join(pd.concat(parts))
        irl_cols = [f"irl_{n}" for n in FEATURE_NAMES]
        out["v2_irl"] = roles.train_v2(df, df["label"], df["match_key"], cfg.roles,
                                       cfg.data / "models" / "roles" / f"{args.name}_irl", extra=irl_cols)
        out["irl_kept"] = out["v2_irl"]["macro_f1_v2_cv"] > out["v2"]["macro_f1_v2_cv"]
    (cfg.data / "models" / "roles" / "comparison.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def cmd_validate_roles(args) -> None:
    import pandas as pd

    from frctrack.analytics.roles import validate_against_scores

    cfg = _setup(args)
    client = _tba(cfg)
    runs = []
    for d in sorted(cfg.paths.runs.iterdir()):
        f = d / "analytics" / "roles.csv"
        if f.exists():
            runs.append((d.name, pd.read_csv(f), client.get(f"/match/{d.name}")))
    out = validate_against_scores(runs)
    out["matches"] = [r[0] for r in runs]
    (cfg.paths.runs / "roles_validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def cmd_run(args) -> None:
    from frctrack.harvest.download import kept_video
    from frctrack.harvest.manifest import Manifest
    from frctrack.identity.schedule import get_schedule
    from frctrack.run import run_match

    from dataclasses import replace

    cfg = _setup(args)
    if args.ocr or args.ocr_min_quality is not None:
        ident = cfg.identity
        ident = replace(ident, ocr_model=args.ocr or ident.ocr_model,
                        ocr_min_quality=ident.ocr_min_quality if args.ocr_min_quality is None else args.ocr_min_quality)
        cfg = replace(cfg, identity=ident)
    runs = args.out or cfg.paths.runs
    video = args.video or kept_video(cfg.data, args.match)
    if video is None or not Path(video).exists():
        raise SystemExit(f"video not found for {args.match}; pass --video")
    year = int(args.match[:4])
    season = _seasons(args)[year]
    field = _field(args, year) if season.field else None
    schedule = get_schedule(args.match, Manifest(cfg.manifest_path), _LazyTba(cfg), cfg.data)
    meta = run_match(cfg, season, field, schedule, Path(video), runs / args.match,
                     args.match_start_s, render=not args.no_render, save_crops=args.save_crops,
                     detector_name=args.detector)
    meta["eval"] = evaluate_run(cfg, args, runs / args.match)
    if field is not None and meta["space"] == "field":
        from frctrack.analytics.report import analyze

        meta["analytics"] = analyze(cfg, field, runs / args.match, render_mp4=not args.no_render,
                                    match_json=_match_json(cfg, args.match))
    (runs / args.match / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def cmd_analyze(args) -> None:
    from frctrack.analytics.report import analyze

    cfg = _setup(args)
    run_dir = Path(args.run)
    print(json.dumps(analyze(cfg, _field(args, int(run_dir.name[:4])), run_dir, not args.no_mp4,
                             _match_json(cfg, run_dir.name)), indent=2))


def evaluate_run(cfg: Config, args, run_dir: Path) -> dict:
    """eval.json: sanity always; identity and position metrics when ground truth exists."""
    from frctrack.eval.mot import identity_metrics, load_gt
    from frctrack.eval.position import load_refs, position_errors
    from frctrack.eval.sanity import sanity
    from frctrack.output.writer import read_tracks

    match = run_dir.name
    tracks = read_tracks(run_dir)
    year = int(match[:4])
    out = {"match_key": match}
    if _seasons(args)[year].field and json.loads((run_dir / "run_meta.json").read_text())["space"] == "field":
        out["sanity"] = sanity(tracks, _field(args, year), cfg.calibration.field_margin_m)
    gt = cfg.data / "labels" / "gt_tracks" / f"{match}.csv"
    if gt.exists():
        out["identity"] = identity_metrics(tracks, load_gt(gt))
    refs = cfg.data / "labels" / "ref_points" / f"{match}.csv"
    if refs.exists():
        out["position"] = position_errors(tracks, load_refs(refs))
    (run_dir / "eval.json").write_text(json.dumps(out, indent=2))
    return out


def cmd_render(args) -> None:
    from frctrack.run import render_run

    cfg = _setup(args)
    print(render_run(cfg, Path(args.run)))


def cmd_reassign(args) -> None:
    """Re-solve a finished run's final identities from its tracklog.npz with the current identity
    config (no detection or OCR), rewrite tracks and re-evaluate."""
    import numpy as np
    import pandas as pd

    from frctrack.identity.tracklets import hide_unsure, load_log, solve_identities
    from frctrack.output.writer import read_tracks, write_tracks

    cfg = _setup(args)
    run_dir = Path(args.run)
    meta = json.loads((run_dir / "run_meta.json").read_text())
    log = load_log(run_dir / "tracklog.npz")
    tracklets, team_idx, conf, locked, tracklet_id = solve_identities(log, cfg.identity, meta["fps"])
    df = read_tracks(run_dir)
    rr, kk = df.groupby("frame").ngroup().to_numpy(), df["track_id"].to_numpy()
    if len(df) != log.n_frames * 6:
        raise RuntimeError(f"{run_dir}: tracks do not match tracklog.npz")
    ti = team_idx[rr, kk]
    teams = meta["schedule"]
    df["team"] = pd.array([teams[a][j] if j >= 0 else None for a, j in zip(df["alliance"], ti)], dtype="Int64")
    df["identity_confidence"] = np.where(ti >= 0, conf[rr, kk], 0.0)
    df["is_locked"] = locked[rr, kk] & (ti >= 0)
    df["tracklet"] = tracklet_id[rr, kk]
    from frctrack.tracking.smoother import fill_gaps

    space = cfg.tracking.field if meta.get("space") == "field" else cfg.tracking.pixel
    offline = meta.get("association") == "offline"
    gaps = cfg.tracking.offline if offline else cfg.tracking
    fill_gaps(df, space.max_speed, max_interp_s=gaps.max_interp_s, max_hold_s=gaps.max_hold_s,
              name_held_s=cfg.tracking.name_held_s, name_near_s=cfg.tracking.offline.name_near_s if offline else 0.0)
    hide_unsure(df, tracklets, cfg.identity.appearance_min_agree)
    write_tracks(df, run_dir)
    meta["n_tracklets"] = len(tracklets)
    meta["appearance_agreement"] = {t.alliance: round(t.agreement, 3) for t in tracklets}
    meta["eval"] = evaluate_run(cfg, args, run_dir)
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["eval"], indent=2))


def cmd_eval_calibration(args) -> None:
    """Leave-one-out calibration accuracy of every event reference -> data/calib/accuracy.json."""
    from frctrack.calibration.reference import load_references
    from frctrack.eval.calibration import loo_errors, summarize

    cfg = _setup(args)
    rows = []
    for ev in sorted(p.name for p in (cfg.data / "calib").iterdir() if p.is_dir()):
        field = _field(args, int(ev[:4]))
        for ref in load_references(cfg.data, ev):
            rows += [{"event": ev, **r} for r in loo_errors(ref, field.points3d)]
    out = {"overall": summarize(rows),
           "events": {ev: summarize([r for r in rows if r["event"] == ev]) for ev in sorted({r["event"] for r in rows})},
           "groups": rows}
    (cfg.data / "calib" / "accuracy.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("overall", "events")}, indent=2))


def _viewer_page(cfg, args, recordings=None, server=False) -> str:
    from frctrack.output.viewer import field_models, page

    fields = {y: _field(args, y) for y, sc in _seasons(args).items() if sc.field}
    models = field_models(fields, cfg.paths.brain, "/field/" if server else None)
    return page(models, cfg.data / ".cache" / "web", recordings, server)


def cmd_viewer(args) -> None:
    """Standalone visualizer HTML; recordings are opened or dropped in (or embedded with --runs)."""
    from frctrack.output import recording

    cfg = _setup(args)
    recs = [recording.load(r / "analytics" / "recording.json") for r in map(Path, args.runs or [])
            if (r / "analytics" / "recording.json").exists()]
    out = Path(args.out)
    out.write_text(_viewer_page(cfg, args, recs), encoding="utf-8")
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB, {len(recs)} embedded recordings)")


def cmd_serve(args) -> None:
    from frctrack.output.viewer import serve

    cfg = _setup(args)
    serve(_viewer_page(cfg, args, server=True), cfg.paths.runs, args.port, not args.no_browser, cfg.data / "profiles.json",
          cfg.data / ".cache" / "web")


def cmd_recordings(args) -> None:
    """(Re)write analytics/recording.json for runs from their existing outputs (no recomputation)."""
    import pandas as pd

    from frctrack.analytics import scouting
    from frctrack.analytics.interactions import resample
    from frctrack.output import recording

    cfg = _setup(args)
    for run in map(Path, args.runs):
        meta_f = run / "run_meta.json"
        if not (run / "tracks.parquet").exists() or json.loads(meta_f.read_text()).get("space") != "field":
            continue
        meta, a = json.loads(meta_f.read_text()), run / "analytics"
        field = _field(args, int(run.name[:4]))
        opt = lambda n: pd.read_csv(a / n) if (a / n).exists() else None  # noqa: E731
        roles_df = opt("roles.csv")
        tracks = pd.read_parquet(run / "tracks.parquet")
        scores = pd.read_csv(run / "scores.csv") if (run / "scores.csv").exists() else None
        scoring = (scouting.attribute_scoring(resample(tracks, cfg.analytics.hz), scores, field)
                   if scores is not None and tracks["team"].notna().any() else None)
        rec = recording.build(tracks, meta, field.length, field.width, cfg.analytics.hz, _match_json(cfg, run.name), scores,
                              opt("interactions.csv"), roles_df[["team", "t0", "t1", "role"]] if roles_df is not None else None,
                              scoring)
        a.mkdir(exist_ok=True)
        print(recording.write(rec, a / "recording.json"))


def cmd_download_list(args) -> None:
    """Videos still to harvest, for downloading elsewhere: CSV (match, URL, save-as name, start time) and a
    plain URL list. Newest seasons first; permanently unavailable videos are left out."""
    import csv

    from frctrack.harvest.manifest import Manifest

    cfg = _setup(args)
    m = Manifest(cfg.manifest_path)
    rows = m.query(f"SELECT match_key, year, event_key, video_id, video_offset_s, download_status, attempts, last_error "
                   f"FROM matches WHERE selected=1 AND download_status IN ({','.join('?' * len(_PENDING))}) "
                   f"ORDER BY year DESC, match_key", _PENDING)
    rows = [r for r in rows if not (r["download_status"] == "failed" and r["attempts"] >= cfg.harvest.max_attempts)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "download_list.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["match_key", "year", "event_key", "youtube_url", "save_as", "match_starts_at_s"])
        for r in rows:
            off = int(r["video_offset_s"] or 0)
            url = f"https://www.youtube.com/watch?v={r['video_id']}" + (f"&t={off}s" if off else "")
            w.writerow([r["match_key"], r["year"], r["event_key"], url, f"{r['match_key']}.mp4", off or ""])
    (out / "urls.txt").write_text("\n".join(f"https://www.youtube.com/watch?v={r['video_id']}" for r in rows) + "\n")
    print(f"{len(rows)} videos -> {out / 'download_list.csv'}, {out / 'urls.txt'}")


def cmd_import_videos(args) -> None:
    """Ingest match videos downloaded elsewhere. A file is matched by a match key or a YouTube video id
    anywhere in its name (e.g. '2024casj_qm12.mp4', 'Qualification 12 [dQw4w9WgXcQ].mp4'). Frames are
    extracted exactly as by the harvester. Each single-match file is also hard-linked to
    data/videos/<year>/<event>/<match_key>.<ext> (no extra disk space) so that `run` finds it."""
    import os
    import re
    import shutil

    from frctrack.harvest.download import ingest_video, videos_dir
    from frctrack.harvest.manifest import Manifest

    cfg = _setup(args)
    m = Manifest(cfg.manifest_path)
    rows = m.query("SELECT * FROM matches WHERE video_id IS NOT NULL")      # any crawled match, not only the selection
    by_key = {r["match_key"]: r for r in rows}
    by_vid: dict[str, list] = {}
    for r in rows:
        if r["video_id"]:
            by_vid.setdefault(r["video_id"], []).append(r)
    done = skipped = 0
    import time

    def link(r, f: Path) -> bool:
        if (r["video_offset_s"] or 0) > 0:             # a livestream: frames only, not a match video
            return False
        dst = videos_dir(cfg.data, r["year"], r["event_key"]) / f"{r['match_key']}{f.suffix.lower()}"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(f, dst)
            except OSError:
                shutil.copy2(f, dst)
        m.update_match(r["match_key"], keep_video=1, download_status="kept")
        return True

    root = Path(args.dir)
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() not in (".mp4", ".mkv", ".webm", ".mov") or not f.is_file():
            continue
        if root.resolve() == (cfg.data / "videos").resolve() and re.fullmatch(r"\d{4}", f.relative_to(root).parts[0]):
            continue                                     # data/videos/<year>/...: already organised
        if time.time() - f.stat().st_mtime < args.settled_s:       # still being written by a downloader
            continue
        hits = [by_key[k] for k in re.findall(r"\d{4}[a-z0-9]+_(?:qm|ef|qf|sf|f)\d+(?:m\d+)?", f.name.lower()) if k in by_key]
        if not hits:
            ids = {f.stem[i:i + 11] for i in range(max(0, len(f.stem) - 10))} & by_vid.keys()
            hits = [r for v in ids for r in by_vid[v]]
        if not hits:
            print(f"? {f.name}: no match key or known video id in the name")
            skipped += 1
            continue
        for r in hits:
            if r["download_status"] in ("frames_done", "kept") and not args.force:
                if r["download_status"] == "frames_done" and link(r, f):
                    print(f"{r['match_key']}: linked")
                continue
            try:
                if not r["selected"]:
                    m.update_match(r["match_key"], selected=1)
                status, n, _ = ingest_video(cfg, m, r, f, clipped=False, keep_source=True)
                if status != "kept" and link(r, f):
                    status = "kept"
                print(f"{r['match_key']}: {status}, {n} frames")
                done += 1
            except Exception as e:  # noqa: BLE001 - report and continue with the next file
                print(f"! {r['match_key']} ({f.name}): {e}")
    print(f"imported {done}, unmatched files {skipped}")


def cmd_scores(args) -> None:
    """Live scores (scores.csv) for finished runs from their videos' broadcast overlay."""
    from frctrack.harvest.download import kept_video
    from frctrack.ingest.match_clock import MatchClock, TimerReader
    from frctrack.run import live_scores

    cfg = _setup(args)
    timer = TimerReader(cfg.data / ".cache" / "easyocr", gpu=not args.cpu)
    for run in map(Path, args.runs):
        if not (run / "run_meta.json").exists() or ((run / "scores.csv").exists() and not args.force):
            continue
        c = json.loads((run / "run_meta.json").read_text())["clock"]
        video = kept_video(cfg.data, run.name)
        if video is None:
            continue
        timer.reset()
        n = live_scores(cfg, _seasons(args)[int(run.name[:4])], Path(video),
                        MatchClock(c["auto_start_s"], c["teleop_start_s"], c["auto_s"], c["teleop_s"]), run, timer)
        print(f"{run.name}: {n} score changes")


def _keypoint_fields(args) -> dict:
    return {y: _field(args, y) for y, sc in _seasons(args).items() if sc.field}


def cmd_keypoint_dataset(args) -> None:
    """YOLO pose dataset of field keypoints from the calibrated events' kept videos."""
    from frctrack.calibration.keypoints import build_dataset, keypoint_names
    from frctrack.harvest.download import kept_video
    from frctrack.harvest.manifest import Manifest

    cfg = _setup(args)
    fields = _keypoint_fields(args)
    seasons = _seasons(args)
    m = Manifest(cfg.manifest_path)
    from frctrack.detection.dataset import heldout_matches

    held_events = {k.split("_")[0] for k in heldout_matches(cfg.data)}      # test events: never trained on
    events = {}
    for d in sorted(p for p in (cfg.data / "calib").iterdir() if p.is_dir()):
        year = int(d.name[:4])
        if year not in fields or not any(d.glob("*.json")) or d.name in held_events:
            continue
        if (args.years or args.events) and year not in args.years and d.name not in args.events:
            continue
        keys = [r["match_key"] for r in m.query("SELECT match_key FROM matches WHERE event_key=? AND download_status='kept'",
                                               (d.name,))]
        video = next((v for k in keys if (v := kept_video(cfg.data, k)) is not None), None)
        if video is not None:
            events[d.name] = (Path(video), fields[year], seasons[year].overlay_masks)
    out = cfg.data / "datasets" / args.name
    import shutil

    shutil.rmtree(out, ignore_errors=True)
    print(build_dataset(cfg.data, out, events, keypoint_names(fields), set(args.val_events), args.every_s, cfg.calibration))


def cmd_train_keypoints(args) -> None:
    from ultralytics import YOLO

    from frctrack.detection.train_detector import weights_path

    cfg = _setup(args)
    out = cfg.data / "models" / "keypoints"
    workers = cfg.detection.workers if args.workers is None else args.workers
    if args.resume:                  # continue an interrupted run (e.g. with fewer data-loader workers)
        res = YOLO(str(out / "runs" / args.name / "weights" / "last.pt")).train(resume=True, workers=workers)
    else:
        model = YOLO(str(weights_path(cfg, args.base)))
        res = model.train(data=str(cfg.data / "datasets" / args.dataset / "data.yaml"), imgsz=args.imgsz,
                          batch=args.batch, epochs=args.epochs, workers=workers, amp=True, project=str(out / "runs"),
                          name=args.name, exist_ok=True, seed=0, fliplr=0.0, mosaic=0.0, hsv_h=0.0, degrees=0.0,
                          scale=0.25, translate=0.05, plots=False, verbose=False)
    import shutil

    dst = out / args.name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(res.save_dir) / "weights" / "best.pt", dst / "best.pt")
    print(dst / "best.pt")


def cmd_eval_keypoint_calibration(args) -> None:
    """Automatic calibration from predicted keypoints vs the manual calibration of the same events:
    floor points visible in the manual reference, pixel -> floor with the automatic camera (error in m)."""
    import numpy as np
    from ultralytics import YOLO

    from frctrack.calibration.keypoints import fit_from_keypoints, keypoint_names, predict
    from frctrack.calibration.reference import load_references

    cfg = _setup(args)
    fields = _keypoint_fields(args)
    names = keypoint_names(fields)
    model = YOLO(str(cfg.data / "models" / "keypoints" / args.weights / "best.pt"))
    rows = []
    for ev in args.events:
        year = int(ev[:4])
        field = fields[year]
        for ref in load_references(cfg.data, ev):
            h, w = ref.image.shape[:2]
            pts = predict(model, [ref.image], names, year)
            fit = fit_from_keypoints(pts, field, (w, h), ref.image)
            if fit is None:
                rows.append({"event": ev, "n_points": len(pts), "ok": False})
                continue
            cam, rms = fit[:2]
            g = np.array([[x, y] for x in np.arange(0.5, field.length, 1.0) for y in np.arange(0.5, field.width, 1.0)])
            px = ref.camera.floor_to_pixel(g)
            inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= ref.region[:, 1].min()) & (px[:, 1] < ref.region[:, 1].max())
            err = np.linalg.norm(cam.pixel_to_floor(px[inside]) - g[inside], axis=1)
            rows.append({"event": ev, "n_points": len(pts), "ok": True, "rms_px": round(rms, 2),
                         "median_m": round(float(np.median(err)), 3), "p90_m": round(float(np.percentile(err, 90)), 3)})
            print(rows[-1])
    ok = [r for r in rows if r.get("ok")]
    if ok:
        print({"events": len(rows), "calibrated": len(ok), "median_of_medians_m": float(np.median([r["median_m"] for r in ok])),
               "median_p90_m": float(np.median([r["p90_m"] for r in ok]))})


def cmd_profiles(args) -> None:
    """Team scouting profiles over all runs -> data/profiles.json (also served to the visualizer)."""
    from frctrack.analytics.scouting import build_profiles

    cfg = _setup(args)
    fields = {y: _field(args, y) for y, sc in _seasons(args).items() if sc.field}
    prof = build_profiles(sorted(p for p in cfg.paths.runs.iterdir() if (p / "tracks.parquet").exists()), fields,
                          cfg.analytics.hz)
    out = Path(args.out) if args.out else cfg.data / "profiles.json"
    out.write_text(json.dumps(prof, separators=(",", ":")))
    for t in prof["teams"][:10]:
        print(t["team"], len(t["matches"]), "matches", t["roles"], "pts/match", t["points_est_per_match"])
    print(f"{len(prof['teams'])} teams -> {out}")


def cmd_event(args) -> None:
    """Scout a whole event: download its match videos, calibrate automatically (field keypoints), track every
    match, then rebuild recordings' profiles. Resumable: each step skips what is already done."""
    import subprocess
    import sys

    from frctrack.calibration.reference import load_references
    from frctrack.harvest.download import BOT_CHECK, fetch_video, kept_video, videos_dir
    from frctrack.harvest.manifest import Manifest

    cfg = _setup(args)
    m = Manifest(cfg.manifest_path)
    rows = m.query("SELECT match_key, year, event_key, video_id, video_offset_s FROM matches WHERE event_key=? "
                   "AND video_id IS NOT NULL ORDER BY match_key", (args.event,))
    if args.quals_only:
        rows = [r for r in rows if "_qm" in r["match_key"]]
    if not rows:
        raise SystemExit(f"no matches with videos for {args.event} in the manifest (run 'harvest --crawl-only' first)")
    year = rows[0]["year"]
    print(f"{args.event}: {len(rows)} matches with video")
    if not args.skip_download:
        dst_dir = videos_dir(cfg.data, year, args.event)
        dst_dir.mkdir(parents=True, exist_ok=True)
        for r in rows:
            if kept_video(cfg.data, r["match_key"]) is not None:
                continue
            try:
                video, _ = fetch_video(r["video_id"], dst_dir / r["match_key"], cfg, r["video_offset_s"] or 0.0)
                m.update_match(r["match_key"], keep_video=1)
                print(f"downloaded {video.name}")
            except Exception as e:  # noqa: BLE001
                print(f"! {r['match_key']}: {str(e).splitlines()[0][:160]}")
                if BOT_CHECK in str(e):
                    raise SystemExit("YouTube bot check: re-run this command later (it resumes)") from e
    have = [r["match_key"] for r in rows if kept_video(cfg.data, r["match_key"]) is not None]
    py = [sys.executable, "-m", "frctrack"]
    if not load_references(cfg.data, args.event) and have:
        subprocess.run([*py, "calibrate", "--match", have[0], "--t", str(args.calib_t), "--keypoints",
                        args.keypoints or cfg.calibration.keypoints],
                       check=False)
        if load_references(cfg.data, args.event):           # the predicted points are rough: refit to the tags
            subprocess.run([*py, "refine-calibration", "--events", args.event], check=False)
    if not load_references(cfg.data, args.event):
        raise SystemExit(f"{args.event} is not calibrated: run 'calibrate' by hand, then re-run this command")
    for key in have:
        if (cfg.paths.runs / key / "tracks.parquet").exists():
            continue
        subprocess.run([*py, "run", "--match", key, "--no-render"], check=False)
    subprocess.run([*py, "profiles"], check=False)
    print(f"done: {sum((cfg.paths.runs / k / 'tracks.parquet').exists() for k in have)} of {len(rows)} matches tracked;"
          " view with 'frctrack serve'")


def cmd_export_trajectories(args) -> None:
    """All tracked robot trajectories as one table (parquet), e.g. driver demonstrations for brAIn."""
    from frctrack.analytics.scouting import trajectories

    cfg = _setup(args)
    fields = {y: _field(args, y) for y, sc in _seasons(args).items() if sc.field}
    df = trajectories(sorted(p for p in cfg.paths.runs.iterdir() if (p / "tracks.parquet").exists()), fields, cfg.analytics.hz)
    out = Path(args.out) if args.out else cfg.data / "trajectories.parquet"
    df.to_parquet(out, index=False)
    print(f"{len(df)} samples, {df['match_key'].nunique() if len(df) else 0} matches, "
          f"{df['team'].nunique() if len(df) else 0} teams -> {out}")


def cmd_eval(args) -> None:
    cfg = _setup(args)
    print(json.dumps(evaluate_run(cfg, args, Path(args.run)), indent=2))


def cmd_score_paths(args) -> None:
    """Score finished runs against full-match hand-tracked robot paths (see eval/paths.py)."""
    import pandas as pd

    from frctrack.eval.paths import load_paths, report, reported_on_robot, score_samples
    from frctrack.output.writer import read_tracks

    def positions(on: int, reported: int, slot_times: int) -> dict:
        return {"positions_reported": reported / max(1, slot_times), "reported_on_robot": on / max(1, reported)}

    cfg = _setup(args)
    runs = args.runs or cfg.paths.runs
    matches = args.matches or sorted(d.name for d in args.gt.iterdir() if d.is_dir())
    out, pooled, counts = {"matches": {}}, [], []
    for match in matches:
        if not (runs / match / "tracks.parquet").exists():
            print(f"! {match}: no run in {runs}")
            continue
        paths, tracks = load_paths(args.gt / match), read_tracks(runs / match)
        s = score_samples(paths, tracks, args.radius_m, args.step_s)
        counts.append(reported_on_robot(paths, tracks, args.radius_m, args.step_s))
        out["matches"][match] = report(s) | positions(*counts[-1])
        pooled.append(s.assign(match=match))
    if not pooled:
        raise SystemExit("nothing to score")
    out["all_matches"] = report(pd.concat(pooled, ignore_index=True)) | positions(*map(sum, zip(*counts)))
    text = json.dumps(out, indent=2)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    print(text)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="frctrack")
    sub = p.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("harvest", help="crawl TBA, select matches, download + sample frames")
    h.add_argument("--years", type=_years)
    h.add_argument("--pilot", action="store_true")
    h.add_argument("--crawl-only", action="store_true")
    h.set_defaults(func=cmd_harvest)

    s = sub.add_parser("survey", help="per-season contact sheets for config/seasons.yaml")
    s.add_argument("--years", type=_years)
    s.set_defaults(func=cmd_survey)

    k = sub.add_parser("keep", help="download full videos for N matches (optionally as held-out set)")
    k.add_argument("--year", type=int, default=2026)
    k.add_argument("--n", type=int, default=5)
    k.add_argument("--matches", nargs="*")
    k.add_argument("--heldout", action="store_true")
    k.set_defaults(func=cmd_keep)

    av = sub.add_parser("add-video", help="use your own video file for a match, made into the format the pipeline expects")
    av.add_argument("--match", required=True)
    av.add_argument("--video", type=Path, required=True)
    av.set_defaults(func=cmd_add_video)

    rt = sub.add_parser("read-teams", help="read the six teams of an uploaded video from the scoreboard of the broadcast")
    rt.add_argument("--match", required=True)
    rt.add_argument("--match-start-s", type=float, default=None)
    rt.add_argument("--force", action="store_true", help="read them even when the teams were given")
    rt.set_defaults(func=cmd_read_teams)

    ns = sub.add_parser("new-season", help="add a game: its field file from the WPILib AprilTag layout, and its season entry")
    ns.add_argument("--year", type=int, required=True)
    ns.add_argument("--layout", type=Path, required=True, help="WPILib AprilTag layout json of the game")
    ns.add_argument("--game", default="", help="the game's name (a comment in the field file)")
    ns.add_argument("--like", type=int, help="season whose broadcast conventions to start from (default: the newest with a field)")
    ns.add_argument("--keypoints-like", type=int, help="season whose trained corner/centre-line keypoints to reuse (default: --like)")
    ns.add_argument("--length-m", type=float)
    ns.add_argument("--width-m", type=float)
    ns.add_argument("--auto-s", type=float)
    ns.add_argument("--teleop-s", type=float)
    ns.add_argument("--force", action="store_true", help="replace an existing field file")
    ns.set_defaults(func=cmd_new_season)

    sc = sub.add_parser("season-check", help="is a game ready? clock, stream score and camera set-up on a few of its matches")
    sc.add_argument("--year", type=int, required=True)
    sc.add_argument("--matches", help="comma-separated match keys (default: --n spread over the events with a video)")
    sc.add_argument("--n", type=int, default=6)
    sc.add_argument("--keypoints", help="keypoint model to try the camera set-up with (default: calibration.keypoints)")
    sc.add_argument("--no-camera", action="store_true", help="skip the camera set-up check")
    sc.add_argument("--cpu", action="store_true", help="read the overlay on the CPU")
    sc.add_argument("--json", type=Path, help="write every row to this file")
    sc.set_defaults(func=cmd_season_check)

    sm = sub.add_parser("sample", help="export frames from a kept video for labeling")
    sm.add_argument("--match", required=True)
    sm.add_argument("--fps", type=float)
    sm.set_defaults(func=cmd_sample)

    a = sub.add_parser("autolabel", help="pre-annotate harvested frames (r0: zero-shot bootstrap)")
    a.add_argument("--round", required=True)
    a.add_argument("--year", type=int, help="season to label (harvested frames); not needed with --survey")
    a.add_argument("--survey", action="store_true", help="label the season-survey frames of every season")
    a.add_argument("--new-only", action="store_true", help="only matches without labels in any round")
    a.add_argument("--fast-pick", action="store_true", help="pick frames from the middle of the video without reading the clock")
    a.add_argument("--per-match", type=int, default=25)
    a.add_argument("--detector", help="data/models/detector/<name>: use a trained detector instead of the bootstrap")
    a.add_argument("--base", help="label round whose boxes are kept; detector boxes are added (self-training)")
    a.add_argument("--frames-from", help="label exactly the frames of this earlier round")
    a.add_argument("--tta", action="store_true", help="test-time augmentation for detector labels")
    a.add_argument("--keep-conf", type=float, default=0.5, help="detector confidence for a pseudo-label")
    a.set_defaults(func=cmd_autolabel)

    ed = sub.add_parser("eval-detector", help="mAP on the held-out matches' labels (fixed test set)")
    ed.add_argument("--weights", required=True)
    ed.add_argument("--rounds", nargs="+", default=["r0c"])
    ed.set_defaults(func=cmd_eval_detector)

    mt = sub.add_parser("mine-temporal", help="pseudo-labels from detector tubes over full videos")
    mt.add_argument("--round", required=True)
    mt.add_argument("--detector", default="v1")
    mt.add_argument("--matches", nargs="+", required=True)
    mt.set_defaults(func=cmd_mine_temporal)

    cl = sub.add_parser("clean-labels", help="drop boxes that are static across a match (field structures)")
    cl.add_argument("--src", required=True)
    cl.add_argument("--dst", required=True)
    cl.add_argument("--max-frac", type=float, default=0.3)
    cl.set_defaults(func=cmd_clean_labels)

    t = sub.add_parser("train-detector")
    t.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    t.add_argument("--rounds", nargs="+", required=True)
    t.add_argument("--epochs", type=int)
    t.add_argument("--init", help="start from data/models/detector/<init>/best.pt")
    t.add_argument("--name", help="output name (default: the stage; inference loads 'finetune')")
    t.add_argument("--base", help="base checkpoint instead of detection.model (e.g. yolo11m.pt); used when no --init")
    t.add_argument("--batch", type=int, help="batch size instead of detection.batch")
    t.set_defaults(func=cmd_train_detector)

    o = sub.add_parser("train-ocr", help="train the bumper-number CRNN (synthetic pretrain + real crops)")
    o.add_argument("--name", default="v1")
    o.add_argument("--init", help="start from data/models/ocr/<init>/best.pt (skips synthetic pretraining)")
    o.add_argument("--synth-only", action="store_true")
    o.add_argument("--synth-samples", type=int, default=200_000)
    o.add_argument("--synth-epochs", type=int, default=8)
    o.add_argument("--workers", type=int, default=2)
    o.add_argument("--labels", default="manual", choices=["manual", "matches"], help="label set under labels/ocr/")
    o.add_argument("--epochs", type=int, default=40)
    o.set_defaults(func=cmd_train_ocr)

    tr = sub.add_parser("train-reader", help="fine-tune the pretrained text reader on bumper crops")
    tr.add_argument("--name", default="v4")
    tr.add_argument("--init", help="continue from data/models/ocr/<init> instead of the pretrained reader")
    tr.add_argument("--epochs", type=int, default=5)
    tr.add_argument("--batch", type=int, default=24, help="24 fits a 16 GB GPU")
    tr.add_argument("--lr", type=float, default=4e-5)
    tr.add_argument("--synth", type=int, default=25_000, help="synthetic bumpers per epoch")
    tr.add_argument("--workers", type=int, default=6)
    tr.set_defaults(func=cmd_train_reader)

    rn = sub.add_parser("renumber-crops", help="paint new team numbers onto verified bumper crops (reader training)")
    rn.add_argument("--checker", default="v3", help="CRNN reader that must agree with each repainted crop")
    rn.add_argument("--workers", type=int, default=8)
    rn.set_defaults(func=cmd_renumber)

    cr = sub.add_parser("collect-robot-pictures", help="pictures of the robots in finished runs (appearance training)")
    cr.add_argument("--runs", nargs="+", required=True, help="run folders")
    cr.set_defaults(func=cmd_collect_robots)

    ta = sub.add_parser("train-appearance", help="train the model that tells robots apart by how they look")
    ta.add_argument("--name", default="v1")
    ta.add_argument("--exclude", nargs="*", default=[],
                    help="more matches to keep out, besides the held-out and eval-only ones")
    ta.add_argument("--steps", type=int, default=2500)
    ta.add_argument("--workers", type=int, default=6)
    ta.set_defaults(func=cmd_train_appearance)

    ih = sub.add_parser("inherit-ocr-labels", help="label a run's bumper crops from its decided identities")
    ih.add_argument("--run", required=True)
    ih.add_argument("--min-confidence", type=float, default=0.99)
    ih.add_argument("--tag", nargs="*", help="manual TRACK_ID=TEAM identifications")
    ih.add_argument("--easyocr", action="store_true", help="bootstrap: EasyOCR votes (+ --ocr CRNN evidence) per tracklet")
    ih.add_argument("--ocr", help="CRNN model name for the bootstrap (data/models/ocr/<name>)")
    ih.set_defaults(func=cmd_inherit)

    c = sub.add_parser("calibrate", help="make a calibration reference view (interactive or --points JSON)")
    c.add_argument("--match", required=True)
    c.add_argument("--t", type=float, required=True, help="video time of the reference frame (s)")
    c.add_argument("--video", type=Path)
    c.add_argument("--points", type=Path)
    c.add_argument("--auto", action="store_true", help="add AprilTag corners detected across the video")
    c.add_argument("--frames", type=int, default=40, help="frames sampled for --auto")
    c.add_argument("--name")
    c.add_argument("--keypoints", help="automatic: field keypoint model data/models/keypoints/<name>")
    c.set_defaults(func=cmd_calibrate)

    rc = sub.add_parser("refine-calibration", help="refit event calibrations to the tags found by appearance")
    rc.add_argument("--events", nargs="*", help="default: every calibrated event")
    rc.add_argument("--frames", type=int, default=40, help="frames sampled for the robot-free median view")
    rc.add_argument("--dry-run", action="store_true", help="report only")
    rc.set_defaults(func=cmd_refine_calibration)

    r = sub.add_parser("run", help="process one match video into runs/<match_key>/")
    r.add_argument("--video", type=Path)
    r.add_argument("--event")
    r.add_argument("--match", required=True)
    r.add_argument("--match-start-s", type=float)
    r.add_argument("--no-render", action="store_true")
    r.add_argument("--save-crops", action="store_true", help="save bumper crops for OCR training")
    r.add_argument("--detector", help="detector weights name (default: config detection.weights)")
    r.add_argument("--ocr", help="OCR model name (default: config identity.ocr_model)")
    r.add_argument("--ocr-min-quality", type=float, help="override identity.ocr_min_quality")
    r.add_argument("--out", type=Path, help="runs root for this run (default: config paths.runs), e.g. for experiments")
    r.set_defaults(func=cmd_run)

    an = sub.add_parser("analyze", help="field map, interactions and roles for a run directory")
    an.add_argument("--run", required=True)
    an.add_argument("--no-mp4", action="store_true")
    an.set_defaults(func=cmd_analyze)

    lr = sub.add_parser("label-roles", help="hand-label role windows (OpenCV window, keys o/d/s/i)")
    lr.add_argument("--n", type=int, default=50)
    lr.set_defaults(func=cmd_label_roles)

    tr = sub.add_parser("train-roles", help="train roles v2 (LightGBM) on data/labels/roles.csv")
    tr.add_argument("--name", default="v2")
    tr.add_argument("--irl", action="store_true", help="also train with IRL reward features (optional Phase 10)")
    tr.set_defaults(func=cmd_train_roles)

    vr = sub.add_parser("validate-roles", help="Spearman: alliance offensive time vs TBA teleop points over all runs")
    vr.set_defaults(func=cmd_validate_roles)

    rd = sub.add_parser("render", help="annotated video for a finished run")
    rd.add_argument("--run", required=True)
    rd.set_defaults(func=cmd_render)

    ec = sub.add_parser("eval-calibration", help="leave-one-out field-position error of the calibrations")
    ec.set_defaults(func=cmd_eval_calibration)
    rb = sub.add_parser("review-batch", help="candidate boxes + numbered review images for a frame pool")
    rb.add_argument("--name", required=True)
    rb.add_argument("--n", type=int, default=200)
    rb.add_argument("--seed", type=int, default=0)
    rb.add_argument("--years", nargs="+", default=["2026:0.45", "2025:0.3", "2024:0.15", "2023:0.07", "2022:0.03"])
    rb.add_argument("--per-match", type=int, default=3)
    rb.add_argument("--detector", default=None)
    rb.add_argument("--seed-frac", type=float, default=0.1, help="images with a planted error (reviewer check)")
    rb.add_argument("--heldout", action="store_true", help="frames of held-out matches only (test labels)")
    rb.add_argument("--also", default=None, help="second detector: use frames where it sees robots --detector misses")
    rb.set_defaults(func=cmd_review_batch)
    er = sub.add_parser("eval-recall", help="robot recall/precision on a reviewed round (IoU-tolerant)")
    er.add_argument("--weights", required=True)
    er.add_argument("--round", default="tT")
    er.set_defaults(func=cmd_eval_recall)
    ag = sub.add_parser("augment-round", help="add the detector's confident robots (insets) to a mined label round")
    ag.add_argument("--round", required=True)
    ag.add_argument("--detector", required=True)
    ag.add_argument("--conf", type=float, default=0.5)
    ag.set_defaults(func=cmd_augment_round)
    ra = sub.add_parser("review-apply", help="reviewed batches -> clean label round")
    ra.add_argument("--names", nargs="+", required=True)
    ra.add_argument("--round", required=True)
    ra.set_defaults(func=cmd_review_apply)
    mt = sub.add_parser("mine-tracks", help="label rounds from run frames where all six robots were tracked")
    mt.add_argument("--runs", nargs="+", required=True)
    mt.add_argument("--round", required=True)
    mt.add_argument("--per-match", type=int, default=40)
    mt.set_defaults(func=cmd_mine_tracks)
    vw = sub.add_parser("viewer", help="standalone match visualizer HTML (drop recording.json files in)")
    vw.add_argument("--out", default="viewer.html")
    vw.add_argument("--runs", nargs="*", help="embed these runs' recordings")
    vw.set_defaults(func=cmd_viewer)
    sv = sub.add_parser("serve", help="visualizer on localhost listing every run's recording")
    sv.add_argument("--port", type=int, default=8765)
    sv.add_argument("--no-browser", action="store_true")
    sv.set_defaults(func=cmd_serve)
    scp = sub.add_parser("scores", help="live scores (scores.csv) of finished runs from the broadcast overlay")
    scp.add_argument("--runs", nargs="+", required=True)
    scp.add_argument("--cpu", action="store_true", help="EasyOCR on the CPU (when the GPU is busy)")
    scp.add_argument("--force", action="store_true")
    scp.set_defaults(func=cmd_scores)
    evp = sub.add_parser("event", help="scout an event: download videos, auto-calibrate, track all matches, profiles")
    evp.add_argument("--event", required=True)
    evp.add_argument("--keypoints", help="field keypoint model for automatic calibration (default: calibration.keypoints)")
    evp.add_argument("--calib-t", type=float, default=60.0, help="video time used for the calibration frame")
    evp.add_argument("--quals-only", action="store_true")
    evp.add_argument("--skip-download", action="store_true")
    evp.set_defaults(func=cmd_event)
    et = sub.add_parser("export-trajectories", help="all tracked robot trajectories as one parquet table")
    et.add_argument("--out")
    et.set_defaults(func=cmd_export_trajectories)
    pf = sub.add_parser("profiles", help="team scouting profiles over all runs (data/profiles.json)")
    pf.add_argument("--out")
    pf.set_defaults(func=cmd_profiles)
    rc = sub.add_parser("recordings", help="write analytics/recording.json for runs from their outputs")
    rc.add_argument("--runs", nargs="+", required=True)
    rc.set_defaults(func=cmd_recordings)
    dl = sub.add_parser("download-list", help="videos still to harvest (CSV + URL list) for downloading elsewhere")
    dl.add_argument("--out", default="Y:/crabbotsAI/frctrack_data/download_list")
    dl.set_defaults(func=cmd_download_list)
    iv = sub.add_parser("import-videos", help="ingest match videos downloaded elsewhere (named by match key or video id)")
    iv.add_argument("--dir", required=True)
    iv.add_argument("--force", action="store_true", help="re-extract matches that already have frames")
    iv.add_argument("--settled-s", type=float, default=120.0, help="skip files modified more recently than this")
    iv.set_defaults(func=cmd_import_videos)
    kd = sub.add_parser("keypoint-dataset", help="field keypoint dataset (one class per point) from calibrated events")
    kd.add_argument("--name", default="keypoints")
    kd.add_argument("--every-s", type=float, default=2.0)
    kd.add_argument("--val-events", nargs="*", default=[])
    kd.add_argument("--years", type=int, nargs="*", default=[], help="only the calibrated events of these seasons (default: all)")
    kd.add_argument("--events", nargs="*", default=[], help="with --years: also these events; alone: only these events")
    kd.set_defaults(func=cmd_keypoint_dataset)
    tk = sub.add_parser("train-keypoints", help="train the field keypoint model (one detection class per point)")
    tk.add_argument("--dataset", default="keypoints")
    tk.add_argument("--name", default="v1")
    tk.add_argument("--base", default="yolo11s.pt")
    tk.add_argument("--imgsz", type=int, default=1280)
    tk.add_argument("--batch", type=int, default=8)
    tk.add_argument("--epochs", type=int, default=80)
    tk.add_argument("--resume", action="store_true")
    tk.add_argument("--workers", type=int, default=None)
    tk.set_defaults(func=cmd_train_keypoints)
    ek = sub.add_parser("eval-keypoint-calibration", help="automatic vs manual calibration on events")
    ek.add_argument("--weights", default="v1")
    ek.add_argument("--events", nargs="+", required=True)
    ek.set_defaults(func=cmd_eval_keypoint_calibration)
    ra = sub.add_parser("reassign", help="re-solve final identities of a run from its tracklog.npz")
    ra.add_argument("--run", required=True)
    ra.set_defaults(func=cmd_reassign)
    e = sub.add_parser("eval", help="metrics for a run directory")
    e.add_argument("--run", required=True)
    e.set_defaults(func=cmd_eval)

    sg = sub.add_parser("score-paths", help="score runs against full-match hand-tracked robot paths")
    sg.add_argument("--gt", type=Path, required=True, help="directory of <match_key>/<team>.json")
    sg.add_argument("--runs", type=Path, help="runs root (default: config paths.runs)")
    sg.add_argument("--matches", nargs="*")
    sg.add_argument("--radius-m", type=float, default=1.0)
    sg.add_argument("--step-s", type=float, default=0.25)
    sg.add_argument("--json", type=Path)
    sg.set_defaults(func=cmd_score_paths)

    for sp in sub.choices.values():
        sp.add_argument("--config", type=Path, default=Path("config.yaml"))
        sp.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE", help="override a config value")
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
