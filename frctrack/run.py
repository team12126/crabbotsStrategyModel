"""End-to-end processing of one match video into runs/<match_key>/."""
from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from frctrack.calibration.field import Field
from frctrack.calibration.reference import ReferenceCalibrator, load_references
from frctrack.config import Config, SeasonConfig
from frctrack.detection.autolabel import in_masks
from frctrack.detection.infer import Detector, StaticFilter
from frctrack.detection.people import PersonFilter
from frctrack.detection.train_detector import detector_weight_list, detector_weights
from frctrack.identity.appearance import Embedder, robot_picture
from frctrack.identity.locker import IdentityLocker
from frctrack.identity.ocr import load_reader
from frctrack.identity.schedule import MatchSchedule
from frctrack.identity.tracklets import TrackLog, hide_unsure, save_log, solve_identities
from frctrack.ingest.cuts import CutDetector
from frctrack.ingest.match_clock import ClockError, MatchClock, TimerReader, read_clock
from frctrack.ingest.video import VideoReader
from frctrack.output.render import render_video
from frctrack.output.writer import write_tracks
from frctrack.tracking.follow import Follower
from frctrack.tracking.offline import Obs, PlannedTracker, plan_match
from frctrack.tracking import stitch
from frctrack.tracking.reid import hsv_embedding
from frctrack.tracking.smoother import fill_gaps, rts_smooth
from frctrack.tracking.tracker import ALLIANCES, Tracker

log = logging.getLogger(__name__)
BATCH = 8


def match_clock(cfg: Config, season: SeasonConfig, video: Path, match_start_s: float | None,
                timer: TimerReader | None = None) -> MatchClock:
    if match_start_s is not None:
        return MatchClock.from_start(match_start_s, season)
    try:
        return read_clock(video, season, cfg.ingest.clock, timer or TimerReader(cfg.data / ".cache" / "easyocr"))
    except ClockError as e:
        raise SystemExit(f"cannot read the match clock ({e}); pass --match-start-s") from e


def live_scores(cfg: Config, season: SeasonConfig, video: Path, clock: MatchClock, out_dir: Path,
                timer: TimerReader | None = None) -> int:
    """scores.csv (match_time_s, red, blue change points) from the broadcast overlay; 0 if unreadable."""
    from frctrack.ingest.overlay_score import read_scores

    if not season.overlay_timer_rois:
        return 0
    try:
        df = read_scores(video, clock, timer or TimerReader(cfg.data / ".cache" / "easyocr"), season.overlay_timer_rois)
    except Exception as e:  # noqa: BLE001 - scores are optional; tracking must not fail on them
        log.warning("live score not read: %s", e)
        return 0
    if len(df):
        df.to_csv(out_dir / "scores.csv", index=False)
    return len(df)


def bumper_crop(image: np.ndarray, xyxy: np.ndarray, face: float = 0.55) -> np.ndarray:
    """The bumper's near face: from an elevated camera the bumper box spans the whole robot
    footprint and the team number is printed on the side facing the camera, i.e. the bottom
    `face` fraction of the box."""
    x1, y1, x2, y2 = xyxy
    top = y2 - face * (y2 - y1)
    px, py = 0.04 * (x2 - x1), 0.1 * (y2 - top)
    h, w = image.shape[:2]
    return image[max(0, int(top - py)):min(h, int(y2 + py)), max(0, int(x1 - px)):min(w, int(x2 + px))]


def _batches(reader: VideoReader):
    batch = []
    for f in reader:
        batch.append(f)
        if len(batch) == BATCH:
            yield batch
            batch = []
    if batch:
        yield batch


def _frames(cfg: Config, season: SeasonConfig, reader, detector, cuts, calibrator, people):
    """Each processed frame with its camera registration and its detections, graphics and people removed."""
    hi = cfg.detection.conf_high
    for frames in _batches(reader):
        for frame, dets in zip(frames, detector([f.image for f in frames])):
            fun = {"frame": frame.idx, "raw": sum(d.conf >= hi for d in dets)}
            cut = cuts(frame.image)
            calib = calibrator.update(frame.image, cut) if calibrator is not None else None
            dets = [d for d in dets if not _on_overlay(d, calib, reader.size, season.overlay_masks)]
            fun["masks"] = sum(d.conf >= hi for d in dets)
            if people is not None:
                dets = people(frame.image, dets, cut)
            fun["people"] = sum(d.conf >= hi for d in dets)
            yield frame, cut, calib, dets, fun


def _first_pass(cfg: Config, field: Field, feed, embedder, expected: int):
    """For whole-match association: keep what every frame holds, place the detections on the field, and picture
    them so that look-alike pieces of track can be told apart. `feed` is `_frames`."""
    sc, min_conf = cfg.tracking.field, cfg.tracking.offline.min_conf
    kept, times = [], []
    seen = {a: [] for a in ALLIANCES}
    for r, (frame, cut, calib, dets, fun) in enumerate(feed):
        if r % 100 == 0:
            log.info("progress %d/%d", int(0.75 * r), expected)
        here = {a: [] for a in ALLIANCES}
        if calib.valid:
            measure = _field_measure(calib, field, sc.meas_sigma, cfg.calibration.field_margin_m,
                                     cfg.calibration.centre_offset_m)
            for d in dets:
                if d.alliance in here and d.conf >= min_conf and (m := measure(d)) is not None:
                    here[d.alliance].append(Obs(r, frame.t_s, m[0], d))
        if embedder is not None and r % cfg.identity.appearance_every_n == 0:
            pictured = [(o, robot_picture(frame.image, o.det.xyxy)) for a in ALLIANCES for o in here[a]]
            pictured = [(o, picture) for o, picture in pictured if picture is not None]
            if pictured:
                for (o, _), v in zip(pictured, embedder([picture for _, picture in pictured])):
                    o.look = v
        for a in ALLIANCES:
            seen[a].append(here[a])
        kept.append((cut, calib, dets, fun))
        times.append(frame.t_s)
    return kept, seen, times


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except OSError:
        return ""


def run_match(cfg: Config, season: SeasonConfig, field: Field | None, schedule: MatchSchedule, video: Path,
              out_dir: Path, match_start_s: float | None = None, render: bool = True,
              save_crops: bool = False, detector_name: str | None = None) -> dict:
    """Detect, track and identify the 6 robots of one match. Positions are field metres when the
    event has calibration references (data/calib/<event_key>/), else pixels."""
    t_start = time.time()
    match_key = schedule.match_key
    out_dir.mkdir(parents=True, exist_ok=True)
    timer = TimerReader(cfg.data / ".cache" / "easyocr")
    clock = match_clock(cfg, season, video, match_start_s, timer)
    log.info("match clock: start %.2fs, teleop %.2fs", clock.auto_start_s, clock.teleop_start_s)
    log.info("live score: %d changes read from the overlay", live_scores(cfg, season, video, clock, out_dir, timer))
    open_video = lambda: VideoReader(video, cfg.ingest.process_fps, t_from=max(0.0, clock.auto_start_s - 1.0),  # noqa: E731
                                     t_to=clock.end_s + 1.0)
    reader = open_video()
    refs = load_references(cfg.data, match_key.split("_")[0]) if field is not None else []
    space = "field" if refs else "pixel"
    if space == "pixel":
        log.warning("no calibration for %s: tracking in pixel space", match_key)
    calibrator = ReferenceCalibrator(refs, cfg.calibration, season.overlay_masks,
                                     moving=cfg.ingest.camera_mode == "moving") if refs else None
    cuts = CutDetector(cfg.ingest.cut_threshold)
    static = StaticFilter(window_s=cfg.detection.static_window_s)
    det_w = detector_weight_list(cfg, detector_name)
    detector = Detector(det_w, cfg.detection, augment=cfg.detection.tta)
    ocr_dir = cfg.data / "models" / "ocr" / cfg.identity.ocr_model
    ocr = load_reader(ocr_dir)
    if ocr is None:
        log.warning("no OCR model at %s: identities cannot be read", ocr_dir)
    embedder = None
    if cfg.identity.appearance_model:
        weights = cfg.data / "models" / "appearance" / cfg.identity.appearance_model / "best.pt"
        if weights.exists():
            embedder = Embedder(weights)
        else:
            log.warning("no appearance model at %s: names come from the reads alone", weights)
    people = None
    if cfg.detection.person_model:
        weights = cfg.data / "models" / cfg.detection.person_model
        if weights.exists():
            people = PersonFilter(weights, cfg.detection.person_max_share, cfg.detection.person_max_conf,
                                  cfg.detection.person_upper, cfg.detection.person_every_n)
        else:
            log.warning("no person model at %s: people can be taken for robots", weights)
    look_row, look_tid, look_vec = [], [], []
    offline = cfg.tracking.association == "offline" and space == "field"
    follower = Follower(cfg.tracking.follow_max_s, cfg.tracking.follow_min_score) \
        if cfg.tracking.follow_max_s > 0 and not offline else None
    locker = IdentityLocker(schedule, cfg.identity)
    sc = cfg.tracking.field if space == "field" else cfg.tracking.pixel
    R_px = np.eye(2) * cfg.tracking.pixel.meas_sigma ** 2
    margin = cfg.calibration.field_margin_m
    # One folder per run: OCR labels reference crops by path, so earlier runs' crops are never touched.
    crops_dir = cfg.data / "crops" / match_key[:4] / match_key / time.strftime("%Y%m%d-%H%M%S")
    rows, crop_rows, calib_rows, funnel_rows = [], [], [], []
    tl_born, tl_matched, tl_pos, tl_reacq, tl_jump, tl_reads = [], [], [], [], [], []
    meas_z, meas_R, times = [], [], []
    calib_ok = 0
    expected = max(1, round((clock.end_s + 1.0 - max(0.0, clock.auto_start_s - 1.0)) * reader.out_fps))
    hi = cfg.detection.conf_high
    feed = _frames(cfg, season, reader, detector, cuts, calibrator, people)
    if offline:
        kept, observed, times_1 = _first_pass(cfg, field, feed, embedder, expected)
        if not kept:
            raise RuntimeError("no frames processed")
        log.info("choosing the robots' paths over the whole match")
        tracker = PlannedTracker(cfg.tracking, plan_match(observed, times_1, reader.out_fps, cfg.tracking.offline))
        feed = ((frame, *stored) for frame, stored in zip(open_video(), kept))       # the same frames once more
    else:
        tracker = Tracker(cfg.tracking, space)
    # the app's progress bar reads the "progress" lines; the first pass is about three quarters of the work
    done, share = (int(0.75 * expected), 0.25) if offline else (0, 1.0)
    for frame, cut, calib, dets, fun in feed:
        r = len(times)
        if r % 100 == 0:
            log.info("progress %d/%d", done + int(share * r), expected)
        if not offline:                  # the whole-match search weighs standing boxes itself
            for d in dets:
                d.embedding = hsv_embedding(frame.image, d.xyxy, d.bumper_xyxy)
            protect = tracker.moved_boxes(frame.t_s, cfg.tracking.static_protect_s,
                                          cfg.tracking.static_protect_m if calibrator is not None else 40.0)
            dets = static(frame.t_s, dets, cut, protect=protect)
        fun["static"] = sum(d.conf >= hi for d in dets)
        fun["no_alliance"] = sum(d.conf >= hi and d.alliance is None for d in dets)
        if calibrator is None:
            measure = lambda d: (d.ground_px, R_px)  # noqa: E731
        else:
            calib_ok += calib.valid
            measure = _field_measure(calib, field, sc.meas_sigma, margin,
                                     cfg.calibration.centre_offset_m) if calib.valid else None
            if calib.valid and (cut or r % cfg.calibration.fixed_every_n == 0):
                calib_rows.append({"frame": frame.idx, "ref": calib.ref.name, "M": calib.floor.M.round(6).tolist()})
        fun["in_field"] = sum(d.conf >= hi and (measure is None or measure(d) is not None) for d in dets) if measure is not None else 0
        tracks = tracker.step(frame.t_s, dets, measure)
        fun["matched"] = sum(1 for tr in tracks if tr.det is not None and not tr.det.followed)
        funnel_rows.append(fun)
        if follower is not None and measure is not None:
            # Keep a box on robots the detector missed: their last detected appearance, found again.
            if cut:
                follower.reset()
            for tr in tracks:
                if tr.det is not None:
                    follower.remember(tr.track_id, frame.image, tr.det, frame.t_s)
            taken = [d.xyxy for d in dets]
            for tr in tracks:
                if tr.det is None and tr.born and not tr.released:
                    d = follower.follow(tr.track_id, frame.image, frame.t_s, taken, tr.alliance)
                    m = measure(d) if d is not None else None
                    if m is not None and tracker.update_followed(tr, d, m[0], m[1] * cfg.tracking.follow_r_scale,
                                                                 frame.t_s):
                        taken.append(d.xyxy)
        mt = clock.match_time(frame.t_s)
        # Bumper OCR, constrained to each track's alliance.
        reads, crops, cands, tids, alls = {}, [], [], [], []
        for tr in tracks:
            b = None
            if tr.det is not None and not tr.det.followed:      # followed boxes are not read (no OCR on guesses)
                b = tr.det.bumper_xyxy
                if b is None:                     # no bumper box: its band is in the robot box's bottom
                    x1, y1, x2, y2 = tr.det.xyxy
                    b = np.array([x1, y2 - 0.45 * (y2 - y1), x2, y2])
            if b is not None and b[3] - b[1] >= cfg.identity.bumper_min_px:
                crops.append(bumper_crop(frame.image, b))
                cands.append(schedule.teams(tr.alliance))
                tids.append(tr.track_id)
                alls.append(tr.alliance)
        if ocr is not None and crops and r % cfg.identity.read_every_n == 0:
            for tid, res in zip(tids, ocr.score_batch(crops, cands, alls)):
                reads[tid] = res
                tl_reads.append((r, tid, *res))
        if save_crops and r % cfg.identity.crop_every_n == 0:
            for tid, crop in zip(tids, crops):
                p = crops_dir / f"{tid}" / f"{frame.idx:06d}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(p), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                crop_rows.append({"row": r, "frame": frame.idx, "track_id": tid,
                                  "crop_path": str(p.relative_to(cfg.data)), "quality": reads.get(tid, (None, np.nan))[1]})
        if embedder is not None and r % cfg.identity.appearance_every_n == 0:
            seen = [(tr.track_id, robot_picture(frame.image, tr.det.xyxy)) for tr in tracks
                    if tr.det is not None and not tr.det.followed]
            seen = [(tid, picture) for tid, picture in seen if picture is not None]
            if seen:
                look_vec.extend(embedder([picture for _, picture in seen]))
                look_row.extend([r] * len(seen))
                look_tid.extend(tid for tid, _ in seen)
        locker.update(r, mt, reads, {tr.track_id: tr.pos.copy() if tr.born else None for tr in tracks})
        times.append(frame.t_s)
        tl_born.append([tr.born for tr in tracks])
        tl_matched.append([tr.det is not None for tr in tracks])
        tl_pos.append([tr.pos.copy() for tr in tracks])
        tl_reacq.append([tr.reacquired_t == frame.t_s or tr.released for tr in tracks])
        tl_jump.append([tr.jumped for tr in tracks])
        zs, Rs = [], []
        for tr in tracks:
            m = measure(tr.det) if tr.det is not None and measure is not None else None
            zs.append(m[0] if m is not None else np.full(2, np.nan))
            Rs.append(m[1] if m is not None else np.eye(2))
        meas_z.append(zs)
        meas_R.append(Rs)
        for tr in tracks:
            box = tr.det.xyxy if tr.det is not None else np.full(4, np.nan)
            bump = tr.det.bumper_xyxy if tr.det is not None and tr.det.bumper_xyxy is not None else np.full(4, np.nan)
            rows.append({"frame": frame.idx, "video_t_s": frame.t_s, "match_time_s": mt,
                         "period": clock.period(frame.t_s), "track_id": tr.track_id, "alliance": tr.alliance,
                         "born": tr.born, "x_f": tr.pos[0], "y_f": tr.pos[1], "vx_f": tr.vel[0], "vy_f": tr.vel[1],
                         "is_coasting": bool(tr.is_coasting or not tr.born),
                         "box_x1": box[0], "box_y1": box[1], "box_x2": box[2], "box_y2": box[3],
                         "box_conf": tr.det.conf if tr.det is not None else np.nan,
                         "bumper_x1": bump[0], "bumper_y1": bump[1], "bumper_x2": bump[2], "bumper_y2": bump[3],
                         "calibrated": bool(calib is not None and calib.valid)})
    F = len(times)
    if F == 0:
        raise RuntimeError("no frames processed")
    # Final identities: offline tracklet assignment.
    tlog = TrackLog(F, np.array(tl_born), np.array(tl_matched), np.array(tl_pos), np.array(tl_reacq),
                    reads=tl_reads, jumped=np.array(tl_jump))
    if look_vec:
        tlog.looks = (np.array(look_row), np.array(look_tid), np.stack(look_vec))
    tracklets, team_idx, conf, locked, tracklet_id = solve_identities(tlog, cfg.identity, reader.out_fps)
    t_arr = np.array(times)
    z_arr, R_arr = np.array(meas_z), np.array(meas_R)
    df = pd.DataFrame(rows)
    if offline:
        # One track per robot: with the teams named, gather each one's stretches, and rearrange everything alike.
        source = stitch.sources(tlog.matched, team_idx, tracklet_id, z_arr, t_arr, sc.max_speed)
        now = {(int(r), int(source[r, k])): k for r, k in zip(*np.nonzero(source >= 0))}   # (frame, old) -> track
        team_idx = stitch.names_between(stitch.move(team_idx, source, -1), source)
        conf = stitch.move(conf, source, 0.0)
        locked = stitch.move(locked, source, False)
        tracklet_id = stitch.move(tracklet_id, source, -1)
        z_arr = stitch.move(z_arr, source, np.nan)
        R_arr = stitch.move(R_arr, source, np.eye(2))
        tlog = TrackLog(F, stitch.born(source), stitch.move(tlog.matched, source, False),
                        np.nan_to_num(stitch.carry(tlog.pos, source)),
                        stitch.move(tlog.reacquired, source, False) | stitch.switched(source),
                        reads=[(r, now[r, k], *res) for r, k, *res in tl_reads if (r, k) in now],
                        jumped=stitch.move(tlog.jumped, source, False))
        if look_vec:
            keep = [i for i, key in enumerate(zip(look_row, look_tid)) if key in now]
            tlog.looks = (np.array([look_row[i] for i in keep]),
                          np.array([now[look_row[i], look_tid[i]] for i in keep]), np.stack(look_vec)[keep])
        for c in crop_rows:
            c["track_id"] = now.get((c["row"], c["track_id"]), -1)
        crop_rows = [c for c in crop_rows if c["track_id"] >= 0]
        df = stitch.regroup(df, source)
    save_log(tlog, out_dir / "tracklog.npz")
    # Positions: RTS smoothing per track over its measurements (filter output when disabled).
    smooth = None
    if cfg.tracking.smoother == "rts":
        smooth = np.stack([rts_smooth(t_arr, z_arr[:, k], R_arr[:, k], sc.q_accel, sc.max_speed,
                                      cfg.tracking.coast_velocity_tau_s, tlog.reacquired[:, k]) for k in range(6)], axis=1)
    rr = np.repeat(np.arange(F), 6)
    kk = np.tile(np.arange(6), F)
    if smooth is not None:
        s = smooth[rr, kk]
        ok = np.isfinite(s[:, 0])
        df["x_m"] = np.where(ok, s[:, 0], df["x_f"])
        df["y_m"] = np.where(ok, s[:, 1], df["y_f"])
        df["vx"] = np.where(ok, s[:, 2], df["vx_f"])
        df["vy"] = np.where(ok, s[:, 3], df["vy_f"])
    else:
        df["x_m"], df["y_m"], df["vx"], df["vy"] = df["x_f"], df["y_f"], df["vx_f"], df["vy_f"]
    if space == "field":
        # Robots cannot leave the carpet: clamp (coasting extrapolation can overshoot the walls).
        df["x_m"] = df["x_m"].clip(0.0, field.length)
        df["y_m"] = df["y_m"].clip(0.0, field.width)
    df["reacquired"] = tlog.reacquired.ravel()
    unborn = ~df["born"].to_numpy()
    df.loc[unborn, ["x_m", "y_m", "vx", "vy"]] = np.nan
    teams = {a: schedule.teams(a) for a in ("red", "blue")}
    ti = team_idx[rr, kk]
    df["team"] = pd.array([teams[a][j] if j >= 0 and j < len(teams[a]) else None
                           for a, j in zip(df["alliance"], ti)], dtype="Int64")
    df["identity_confidence"] = np.where(ti >= 0, conf[rr, kk], 0.0)
    df["is_locked"] = locked[rr, kk] & (ti >= 0)
    df["tracklet"] = tracklet_id[rr, kk]
    # Undetected stretches: interpolate between detections or hold, never drift, and only for so long.
    off = cfg.tracking.offline
    fill_gaps(df, sc.max_speed, max_interp_s=off.max_interp_s if offline else cfg.tracking.max_interp_s,
              max_hold_s=off.max_hold_s if offline else cfg.tracking.max_hold_s, name_held_s=cfg.tracking.name_held_s,
              name_near_s=off.name_near_s if offline else 0.0)          # offline: one track per robot
    hide_unsure(df, tracklets, cfg.identity.appearance_min_agree)      # look-alike robots: numbers only where read
    write_tracks(df, out_dir)
    with open(out_dir / "identity_events.jsonl", "w") as f:
        for e in locker.events:
            f.write(json.dumps(e.to_json()) + "\n")
    (out_dir / "homography.json").write_text(json.dumps({
        "space": space, "references": [{"name": r.name, "camera": r.camera.to_json(), "rms_px": r.rms_px} for r in refs],
        "registrations": calib_rows}, indent=1))
    if crop_rows:
        pd.DataFrame(crop_rows).to_parquet(out_dir / "crops.parquet", index=False)
    if funnel_rows:                                   # detections left after each stage, per frame (diagnostics)
        pd.DataFrame(funnel_rows).to_parquet(out_dir / "funnel.parquet", index=False)
    meta = {"match_key": match_key, "video": str(video), "space": space, "clock": clock.__dict__, "frames": F,
            "fps": reader.out_fps, "calibrated_frac": round(calib_ok / F, 3) if calibrator else None,
            "schedule": {"red": list(schedule.red), "blue": list(schedule.blue)},
            "association": "offline" if offline else "online", "person_filter": people is not None,
            "ocr_model": str(ocr_dir) if ocr else None, "detector": "+".join(str(w) for w in det_w), "detector_tta": cfg.detection.tta,
            "n_reads": len(tl_reads), "n_tracklets": len(tracklets), "n_identity_events": len(locker.events),
            "appearance_agreement": {t.alliance: round(t.agreement, 3) for t in tracklets},
            "git": _git_sha(), "seconds": round(time.time() - t_start, 1)}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    if render:
        render_run(cfg, out_dir)
    return meta


def render_run(cfg: Config, run_dir: Path) -> Path:
    """annotated.mp4 for a finished run, from its tracks (final identities) and registrations."""
    from frctrack.calibration.camera import Camera, FloorMap

    meta = json.loads((run_dir / "run_meta.json").read_text())
    df = pd.read_parquet(run_dir / "tracks.parquet")
    hom = json.loads((run_dir / "homography.json").read_text())
    if hom["space"] == "field":
        cams = {r["name"]: Camera.from_json(r["camera"]) for r in hom["references"]}
        regs = sorted(hom["registrations"], key=lambda r: r["frame"])
        keys = [r["frame"] for r in regs]

        def project(frame_idx, xy):
            i = int(np.searchsorted(keys, frame_idx, side="right")) - 1
            if i < 0:
                return np.full((len(xy), 2), np.nan)
            return FloorMap(cams[regs[i]["ref"]], np.array(regs[i]["M"])).to_pixel(xy)
    else:
        project = None                              # positions are pixels already
    out = run_dir / "annotated.mp4"
    render_video(Path(meta["video"]), df, out, meta["fps"], meta["match_key"], project)
    return out


def _on_overlay(d, calib, size: tuple[int, int], masks) -> bool:
    """A detection on broadcast graphics. The season's masks are sized for the tallest score banner, so inside a
    calibrated camera view they do not apply: with a thinner banner they would cover the far side of the field."""
    if calib is not None and calib.valid and calib.usable(d.ground_px[None])[0]:
        return False
    return in_masks(d.xyxy, size, masks)


ROBOT_ENVELOPE_M = (1.4, 1.2)       # generous robot height and depth (metres)
MAX_ENVELOPE_RATIO = 1.7            # box height vs. the envelope's projected height


def envelope_ratio(floor, ground_px: np.ndarray, box: np.ndarray, z: np.ndarray) -> float:
    """Box height relative to the image height of a robot-sized envelope (ROBOT_ENVELOPE_M tall and deep,
    extending away from the camera) standing at field position z. Robots stay below ~1.4; field
    structures detected as robots (a hub with its net) are ~2 or more."""
    h, depth = ROBOT_ENVELOPE_M
    cam_xy = floor.cam.position()[:2]
    u = (z - cam_xy) / max(1e-6, float(np.linalg.norm(z - cam_xy)))
    tops = floor.point_to_pixel(np.array([[*(z + s * u), h] for s in np.linspace(0, depth, 5)]))[:, 1]
    return float((box[3] - box[1]) / max(1.0, box[3] - tops.min()))


def robot_centre(z: np.ndarray, cam_xy: np.ndarray, offset_m: float) -> np.ndarray:
    """The robot's centre from `z`, where the near edge of its bumper meets the carpet: `offset_m` further
    from the camera along the line of sight."""
    d = z - cam_xy
    return z + offset_m * d / max(1e-6, float(np.linalg.norm(d)))


def _field_measure(calib, field: Field, sigma_px: float, margin: float, centre_offset_m: float = 0.0):
    def measure(d):
        p = d.ground_px
        if not calib.usable(p[None])[0]:
            return None
        z, R = calib.floor.measurement(p, sigma_px)
        # Robots stand on the carpet, cannot be inside a field structure (hub, reef), and are not
        # taller than a robot envelope (a hub with its net detected as a robot is).
        if not field.contains(z, margin) or field.in_obstacle(z, shrink=0.15):
            return None
        if envelope_ratio(calib.floor, p, d.xyxy, z) > MAX_ENVELOPE_RATIO:
            return None
        # The checks above are about the near edge (the pixel's point); the position reported is the centre.
        return robot_centre(z, calib.floor.cam.position()[:2], centre_offset_m), R
    return measure
