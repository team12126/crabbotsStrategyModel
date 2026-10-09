"""frctrack command line."""
from __future__ import annotations

import argparse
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
    env.setup(cfg.data)
    for tool in ("ffmpeg", "ffprobe"):
        env.require_tool(tool)
    return cfg


def _tba(cfg: Config):
    from frctrack.harvest.tba import TbaClient

    return TbaClient(cfg.tba, cfg.data / "tba_cache", env.tba_api_key())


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
        harvester = Harvester(cfg, manifest)
        for attempt in range(cfg.harvest.max_attempts):    # later passes retry transient failures
            results = harvester.run(keys)
            by: dict[str, int] = {}
            for r in results:
                by[r.status] = by.get(r.status, 0) + 1
            logging.info("harvest pass %d: %s", attempt + 1, by)
            if not by.get("failed") or by.get("skipped_budget"):
                break
    print(year_report(manifest))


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
    detector = Detector(detector_weights(cfg, args.detector), cfg.detection) if args.detector else None
    matches = [r["match_key"] for r in manifest.query(
        "SELECT match_key FROM matches WHERE year=? AND download_status IN ('frames_done','kept') "
        "AND quality_tier IN ('tier_a','tier_b') ORDER BY match_key", (args.year,))]
    season = seasons[args.year]
    picked = []
    for mk in matches:
        rows = manifest.query("SELECT frame_idx, video_t_s, path FROM frames WHERE match_key=? ORDER BY frame_idx", (mk,))
        clock = clock_from_frames(cfg.data, rows, season, cfg.ingest.clock, reader)
        sel = pick_for_labeling(rows, args.per_match, clock, seed=cfg.harvest.seed)
        picked += [(mk, r["frame_idx"], cfg.data / r["path"]) for r in sel]
        logging.info("%s: clock=%s, %d frames", mk, "yes" if clock else "no", len(sel))
    order = run_round(cfg.data, picked, args.round, season.overlay_masks, detector)
    with open(label_dir(cfg.data, args.round) / "review_order.csv", "w", newline="") as f:
        csv.writer(f).writerows([("match_key", "frame_idx", "uncertainty"), *order])
    print(f"{len(order)} frames labeled into {label_dir(cfg.data, args.round)}")


def cmd_train_detector(args) -> None:
    from frctrack.detection.train_detector import train
    from frctrack.harvest.manifest import Manifest

    cfg = _setup(args)
    print(train(cfg, Manifest(cfg.manifest_path), args.stage, args.rounds))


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

    sm = sub.add_parser("sample", help="export frames from a kept video for labeling")
    sm.add_argument("--match", required=True)
    sm.add_argument("--fps", type=float)
    sm.set_defaults(func=cmd_sample)

    a = sub.add_parser("autolabel", help="pre-annotate harvested frames (r0: zero-shot bootstrap)")
    a.add_argument("--round", required=True)
    a.add_argument("--year", type=int, required=True)
    a.add_argument("--per-match", type=int, default=25)
    a.add_argument("--detector", choices=["pretrain", "finetune"], help="use a trained detector instead of the bootstrap")
    a.set_defaults(func=cmd_autolabel)

    t = sub.add_parser("train-detector")
    t.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    t.add_argument("--rounds", nargs="+", required=True)
    t.set_defaults(func=cmd_train_detector)

    for sp in sub.choices.values():
        sp.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
