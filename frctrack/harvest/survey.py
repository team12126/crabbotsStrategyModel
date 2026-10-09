"""Season survey: contact sheets + measured resolution per season, to build config/seasons.yaml."""
from __future__ import annotations

import logging
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml

from frctrack.config import Config
from frctrack.harvest.download import fetch_video, probe
from frctrack.harvest.manifest import Manifest

log = logging.getLogger(__name__)


def _grab(video: Path, t: float, out: Path) -> bool:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                    "-q:v", "2", str(out)], capture_output=True)
    return out.exists()


def _sheet(rows: list[tuple[str, list[Path]]], thumb_w: int) -> np.ndarray:
    tiles = []
    for label, frames in rows:
        imgs = []
        for p in frames:
            im = cv2.imread(str(p))
            imgs.append(cv2.resize(im, (thumb_w, round(im.shape[0] * thumb_w / im.shape[1]))))
        h = max(i.shape[0] for i in imgs)
        imgs = [cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, 2, cv2.BORDER_CONSTANT) for i in imgs]
        row = np.hstack(imgs)
        cv2.putText(row, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(row, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(row)
    w = max(t.shape[1] for t in tiles)
    return np.vstack([cv2.copyMakeBorder(t, 0, 2, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles])


def run_survey(cfg: Config, manifest: Manifest, years: range) -> Path:
    s = cfg.harvest.survey
    root = cfg.data / "survey"
    draft_path = root / "seasons_draft.yaml"
    draft = yaml.safe_load(draft_path.read_text()) if draft_path.exists() else {}
    tmp = cfg.data / ".cache" / "downloads"
    tmp.mkdir(parents=True, exist_ok=True)
    for year in years:
        out = root / str(year)
        if (out / "contact_sheet.jpg").exists():
            continue
        cands = manifest.query("SELECT match_key, event_key, video_id, video_offset_s FROM matches "
                               "WHERE year=? AND video_id IS NOT NULL AND comp_level='qm' ORDER BY match_key", (year,))
        rng = random.Random(cfg.harvest.seed + year)
        rng.shuffle(cands := list(cands))
        rows, heights, seen_events = [], [], set()
        for c in cands:
            if len(rows) >= s.matches_per_season:
                break
            if c["event_key"] in seen_events:
                continue
            stem = tmp / f"survey_{c['match_key']}"
            try:
                video, _ = fetch_video(c["video_id"], stem, cfg, c["video_offset_s"] or 0.0)
            except Exception as e:  # noqa: BLE001
                log.warning("survey %s: %s", c["match_key"], str(e).splitlines()[0][:200])
                continue
            try:
                meta = probe(video)
                fdir = out / "frames" / c["match_key"]
                fdir.mkdir(parents=True, exist_ok=True)
                dur = meta["duration"]
                ts = np.linspace(0.15 * dur, 0.85 * dur, s.frames_per_match)
                frames = [p for i, t in enumerate(ts) if _grab(video, t, p := fdir / f"{i:02d}.jpg")]
                if frames:
                    rows.append((f"{c['match_key']} {meta['width']}x{meta['height']}", frames))
                    heights.append(meta["height"])
                    seen_events.add(c["event_key"])
            finally:
                video.unlink(missing_ok=True)
        if not rows:
            log.warning("survey %d: no downloadable videos", year)
            draft[year] = {"n_videos": 0}
        else:
            cv2.imwrite(str(out / "contact_sheet.jpg"), _sheet(rows, s.thumb_w), [cv2.IMWRITE_JPEG_QUALITY, 85])
            draft[year] = {"n_videos": len(rows), "typical_resolution": int(np.median(heights)),
                           "has_alliance_bumpers": None, "has_bumper_numbers": None, "camera_style": None}
        draft_path.write_text(yaml.safe_dump(draft, sort_keys=True))
        log.info("survey %d done (%d videos)", year, len(rows))
    return draft_path
