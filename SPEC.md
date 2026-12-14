# frctrack — SPEC

Input: one FRC match video + event/match key. Output: for every processed frame, each of the 6
robots' team number, alliance, and field position (m), with identity persistent across occlusion
and collisions; plus a 2D field map, interaction hotspots, and per-robot role timelines.
Perception (detection, OCR, tracking) is supervised. RL appears only in optional Phase 10.

## 1. Environment

| Item | Decision |
|---|---|
| Python | 3.11 venv at `.venv/` (repo on `Y:`); `pip install -e .` |
| Torch | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`, installed **before** ultralytics so it does not pull a CPU wheel |
| Deps | `pyproject.toml`. Beyond the brief: matplotlib (plots), motmetrics (IDF1), easyocr (overlay match clock only), transformers (Grounding DINO for the label bootstrap), pupil-apriltags (calibration). No PaddleOCR. |
| External tools | ffmpeg and deno (yt-dlp's YouTube JS runtime) via winget; `env.py` merges the registry user PATH and checks both. Docker Desktop (data root `Y:\crabbotsAI\docker-data`) for CVAT. |
| C: protection | `env.py` points TORCH_HOME, YOLO_CONFIG_DIR, HF_HOME, XDG_CACHE_HOME, PIP_CACHE_DIR to `data/.cache/` and disables ultralytics auto-install. |
| GPU check | `scripts/check_gpu.py` prints torch/CUDA/device and fails unless a bf16 matmul runs. |
| Windows | `pathlib` everywhere; multiprocessing/DataLoader entry points behind `__main__`. |
| Secrets | `TBA_API_KEY` from env or the Windows user registry; never logged or committed. |
| Mixed precision | YOLO `amp=True`; OCR training/inference under `torch.autocast(bfloat16)`. |

## 2. Layout

```
SPEC.md  pyproject.toml  config.yaml  .gitignore
config/seasons.yaml            per-season conventions (survey + verified 2024-2026)
config/fields/<year>.yaml      field geometry, zones, AprilTag poses (2024, 2025, 2026; 2024 from WPILib, zones approximate)
scripts/check_gpu.py
frctrack/
  __main__.py config.py env.py run.py
  harvest/     tba.py manifest.py select.py download.py quality.py survey.py
  ingest/      video.py cuts.py match_clock.py sample_frames.py
  calibration/ field.py camera.py tags.py tag_search.py register.py reference.py manual.py homography.py
  detection/   dataset.py autolabel.py train_detector.py infer.py people.py
  tracking/    kalman.py tracker.py offline.py stitch.py reid.py smoother.py
  identity/    schedule.py ocr.py train_ocr.py trocr.py train_trocr.py renumber.py appearance.py looks.py robot_pictures.py train_appearance.py locker.py tracklets.py inherit_labels.py
  output/      writer.py render.py
  analytics/   interactions.py field_map.py roles.py label_roles.py irl.py report.py scouting.py
  eval/        mot.py position.py paths.py sanity.py
app/           desktop app (`python -m app`): choose matches, process them, view results (app/README.md)
tests/         sim.py (physical synthetic matches) + test_*.py
runs/<match_key>/  (gitignored) outputs
```

All parameters live in `config.yaml` (commented; unknown keys are an error) and are loaded into
frozen dataclasses in `config.py`. Code defaults mirror the file.

## 3. Data (`data/` = `paths.data` = `Y:/crabbotsAI/frctrack_data`, outside the repo)

```
manifest.db                      SQLite: events, matches (TBA fields + download/tier state), frames
tba_cache/<sha1(path)>.json      API responses with ETag
frames/<year>/<event>/<match>/<idx>.jpg   sampled frames (1.5 fps)
videos/<year>/<event>/<match>.mp4         kept full videos (dev + held-out)
survey/<year>/contact_sheet.jpg  season survey
clocks/<match>.json              cached match clocks
calib/<event>/<name>.json|.jpg   calibration references (camera, region, observations)
labels/detect/<round>/<match>/<idx>.txt   YOLO labels per round (+ uncertainty.csv)
labels/ocr/<set>/<match>.parquet    crop_path, team, match_key, alliance_teams, source (sets: manual, extra,
                                    renumbered, unreadable (team 0), matches (automatic bootstrap))
labels/gt_tracks/<match>.csv     frame, team, x1, y1, x2, y2 (sparse identity ground truth)
labels/ref_points/<match>.csv    frame, team, x_m, y_m
labels/roles.csv                 match_key, team, t0, t1, role
labels/roles_runs/<match>/       tracks.parquet frozen when the match was role-labelled (features recomputed)
datasets/<name>/                 materialised YOLO datasets (hard links)
crops/<year>/<match>/<run stamp>/<track>/<frame>.jpg   (per run; labels reference these paths)
splits/heldout.yaml              frozen held-out matches (never trained on)
models/{detector,ocr,roles}/<name>/   weights + metrics.json
models/person/best.pt            segmentation model for people (YOLOE-11L-seg saved with the one class "person")
```

Manifest `matches` columns: match_key, year, event_key, comp_level, set/match number, red/blue
teams (JSON ints), scores, TBA times, video_id, video_offset_s, alt_video_ids, resolution, fps,
duration, selected, keep_video, download_status (no_video/pending/downloading/frames_done/kept/
failed/skipped_budget), frames_extracted, bytes_on_disk, quality_tier (a/b/c), tier_source,
sharpness, attempts, last_error. Budget = sum of bytes_on_disk, checked before every download.

## 4. Pipeline

**Harvest.** TBA crawl (rate-limited, ETag-cached, past seasons cached forever) → manifest →
deterministic, recency-weighted selection (max events/season × weight, ≤6 matches/event spread over
quals/playoffs) → yt-dlp (H.264 ≤1080p preferred 720p; TBA `?t=` offsets download only the clip)
→ ffmpeg frames → tier from resolution + sharpness → delete or keep video. Resumable; transient
failures retried in later passes; permanent ones (private/removed) skipped.

**Match clock** (`ingest/match_clock.py`). EasyOCR reads the overlay countdown inside per-season
search bands (top or bottom banner; box cached). Frozen values (pre-match = `auto_s`, pause =
`teleop_s`) are discarded; the display rounds up, so a read d at t gives start t + d − L − 0.5.
Robust medians give auto and teleop starts → `match_time_s` and `period`. `--match-start-s`
overrides. Videos without an overlay (phone/fisheye) are not processed.

**Own video files** (`ingest/importing.py`, `add-video`, the app's "Use my file"). All thresholds were set on
1280x720 broadcasts, so a file that is not already steady 720p H.264 mp4 at up to 60 fps is converted to
that (the original is left alone) and kept as the match's video. A downloaded video is never replaced.
Check: a 480p copy of 2026mnwi_qm76 from an empty data folder gave 1.0% of visible robots missed (0.3% from
the 720p original), no mix-ups, no wrong numbers.

**Calibration.** Per event (fixed broadcast rig), one or more reference views. A pinhole camera
(f, R, t, radial k1; principal point = view centre, until refined) is fitted to: AprilTag corners detected
automatically over ~40 frames (pupil-apriltags + OpenCV, medians, stability-filtered; poses from
the WPILib field layout), hand-marked tag centres where tags are too small, and points along the
centre-line tape (peak-snapped). Fits are rejected unless the camera position is plausible (2-40 m high, off the carpet). Per frame,
SIFT+RANSAC registers the frame to the best reference (composite overlay layouts and zooms are image
homographies; other cameras fail to register → robots coast), every 30 frames (fixed) or 5 (moving)
and on cuts, EMA-smoothed. Pixel→floor = undistort → exact floor homography; the measurement
covariance is J Σ Jᵀ (far robots are noisier). Only points inside the reference's view region count.

Automatic calibration (`calibration/keypoints.py`): a YOLO detector finds named field points (tag
centres, config landmarks; one class per point, both seasons; a pose head failed to localise 82 points) on frames around a chosen time; their medians are
fitted like hand-marked points. Training labels are projected from already-calibrated events' registered
frames (tags only when facing the camera); held-out events are never used for training.

Refinement (`calibration/tag_search.py`, `refine-calibration`): marked or predicted points sit mostly in the
middle of the field, and a broadcast view cut out of a larger picture has its principal point far from the
view's centre, so a fit can be good where it was marked and tens of pixels off at the end walls. With that
camera as a start, every tag facing it is searched for by its expected appearance (the printed pattern warped
into place) on the median of ~40 registered frames, which finds tags too small to decode; the camera and its
principal point are then fitted to those, three times over. It is applied only when at least 8 tags spread over
the view agree (rms <= 3 px); the previous file is kept as `<name>.json.orig`. The `event` command runs it after
automatic calibration.

Video decoding: sparse passes (clock, live score, sampling) use the GPU's decoder (ffmpeg -hwaccel cuda,
only kept frames copied back; `FRCTRACK_GPU_DECODE=0` disables); every-frame passes decode on the CPU.

**Detection.** YOLO11s @1280, classes robot_red / robot_blue / bumper; hue augmentation off.
Bumpers attach to the containing robot box; bumper colour must agree with the class (else the
alliance is ambiguous and the detection is not associated). Ground point = bumper bottom-centre
(robot box bottom-centre without a bumper). Detections are rejected when static at one pixel
location for 10 s, inside a field structure, or taller than a robot envelope (1.4 m x 1.2 m)
projected through the camera (hub nets). Labels: round r0 is bootstrapped without a human
(Grounding DINO on overlapping 2x tiles, overlay masks, static suppression, clear bumper colour);
later rounds self-train (detector boxes added where they overlap no label, static boxes cleaned),
and hand rounds mark robots by their bumper's ground contact point: the event camera turns the
point into a robot-cylinder box (`hand`, oversampled in training). Older seasons (2005-2024) get
bootstrap labels on the season-survey frames (`--survey`) until their harvest frames arrive. CVAT
can correct any round.
Evaluation is on `gold`: hand-labelled frames of the held-out matches only.
**Reviewed labels** (`detection/review.py`, replacing the automatic rounds, which failed visual QA: missing
robots, boxes on structures and overlays). Convention: every robot anywhere in the image (insets and
off-field too) gets a tight box over its visible extent (top of its mechanisms to the bottom of its bumpers);
the cylinder boxes of `hand`/`gold` are re-boxed the same way. Candidates per frame: detector with
test-time augmentation plus 2x2 zoomed tiles at conf 0.1 (high recall). A reviewer (a vision model following
`data/review/INSTRUCTIONS2.md`, or a person) sees numbered boxes with pixel rulers and marks each box
bad / loose (+ corrected box) / wrong colour, adds boxes for robots without one, and marks robots it cannot
box; those are greyed out of the training image so they are not learned as background. 10% of images carry
a planted error (box removed, added or recoloured) to measure the reviewer; test labels (`review-batch
--heldout`) are reviewed twice independently and kept where both agree; a separate audit of finished labels
gives the residual error rate.

**People** (`detection/people.py`). Referees and field staff stand in front of the carpet, and a head or a hat there
can be detected as a small robot. A segmentation model (`detection.person_model`, class 0 = person; run every
`person_every_n` frames, since they move slowly) outlines the people, and a detection is dropped when at least
`person_max_share` of its box is one person's pixels, its centre is in that person's top `person_upper` (head and
shoulders) and its confidence is below `person_max_conf`. The two limits matter: robots partly hidden behind a person
show around the torso, and a dark robot can pass for a person to the segmentation model. A test by box overlap alone
was rejected for the same reason. The model file is made once:
`m = YOLOE("yoloe-11l-seg.pt"); m.set_classes(["person"], m.get_text_pe(["person"])); m.save("data/models/person/best.pt")`;
without it the filter is skipped with a warning.

**Whole-match association** (`tracking/offline.py`, `tracking.association: offline`, field space only). A match is
processed after the fact, so the tracker need not decide frame by frame, where one wrong decision (a scenery box, two
robots touching) can hold a track for a long time. The video is read twice. First pass: detect, remove people, place
every detection on the field and picture it. Then, per alliance: a second box on one robot is dropped; detections are
joined into short *pieces*, ending a piece where two choices are nearly equal; and the three paths through the pieces
that gain the most are found as a min-cost flow (an LP with a whole-number solution). A piece gains its seconds of
detection weighted by confidence (an unmoving, weak piece is scenery and gains little); a link costs its gap, the
distance to be driven (never more than `v_max` allows) and how unlike the two pieces look. Second pass: the chosen
paths are played through the same loop as the online tracker, so bumper reading, naming and smoothing are the same;
a link over a long gap or a large step is marked, so the team is decided afresh there. The static-detection filter is
not used. Positions between detections are drawn up to `offline.max_interp_s` (12 s).

**One track per robot** (`tracking/stitch.py`, offline association only). The paths above can still hand over to
another robot, and a robot lost and found again can come back on another path. After the teams are named, each
alliance's stretches are gathered again: a team's named stretches make up its track, unnamed ones join the track they
continue best, so track 0-2 is red team 1-3 and 3-5 blue team 1-3 in schedule order. The track log, the per-frame
table and the crop list are all rearranged alike before anything is written.

**Online tracking** (`tracking/tracker.py`; `association: online`, and always in pixel space). Exactly 3 red + 3 blue slots, born on the first confident
unclaimed detection, never deleted. CV Kalman on (x, y, vx, vy) in metres (speed clamped, velocity
decays while coasting). Association per alliance (hard constraint) by Hungarian on
Mahalanobis-normalised distance + appearance (HSV histogram, EMA only when unambiguous), gated by
chi² and by physics (|z − last| ≤ v_max·Δt + margin). Matching cascade: recently matched tracks pick
first. Duplicates (two tracks on one robot for 0.5 s) release the staler track; an unclaimed
confident detection for 0.3 s re-acquires a released/duplicate track. Innovation jumps are flagged.
Optional visual following (`tracking.follow_max_s` > 0, `follow.py`): a robot the detector misses
is found again by template matching its last detected appearance near its previous box, for up to
follow_max_s; followed boxes must pass the gate, never take another detection's spot, are not read
by OCR, and count with inflated measurement noise. Offline RTS smoothing of positions; then, while a robot is not detected, its position is interpolated
between the detections before and after when both carry the same team and the distance is reachable
at max speed, else held at the last detection (`pos_source` 0 detected / 1 interpolated / 2 held);
gaps longer than max_interp_s are not interpolated, and a held position is reported for at most
max_hold_s, after which the robot has no position (the video stops drawing it; recordings mark it as
lost, state 3, where it was last seen).

**Identity.**
* Reader: `identity.ocr_model` names a model under `data/models/ocr`, of either kind below. Both only score the
  alliance's three teams, and a read counts only when its quality (the best candidate's likelihood per character)
  reaches `ocr_min_quality`.
* Transformer reader (`trocr.py`, `train_trocr.py`): a pretrained scene-text transformer (TrOCR base) fine-tuned on
  bumper crops with one token per digit (the pretrained tokenizer groups digits, which cannot read unseen numbers),
  and taught to answer "unreadable" on crops that show no number.
* Reader training data: the hand-verified crops cover only a few dozen robots, and a large model memorises their
  numbers (99.8% on training crops, 26% on unseen teams). So at most 150 crops per robot are used, together with
  repainted copies (`renumber.py`): the number on a real bumper is replaced by a random one, and the copy is kept
  only when a trusted reader reads the new number.
* Repeated views: a robot standing still shows the same view hundreds of times, and one misreading repeated would
  outweigh everything else, so reads within `repeat_distance_m` of each other count as at most `repeat_reads`. The
  bumpers are read every `read_every_n`-th frame only: neighbouring frames show the same view.
* Appearance (`appearance.py`, `looks.py`): the three robots of an alliance look different. After the reads have
  decided what they can, a linear classifier is fitted to pictures of the firmly decided stretches of this match
  (features from a ResNet-34 trained to tell alliance partners apart, on teams outside the evaluation matches), each
  stretch is compared with the others (never with its own pictures), and the assignment is solved again with that
  added. A team that is never read gets examples by elimination. A picture's features are averaged with those of
  its mirror image. Training needs no hand labels:
  `collect-robot-pictures` takes the firmly named robots of finished runs.
* Names are not shown where the stretch's own evidence points elsewhere (`hide_contradicted`), nor on a position that
  is only held at the last detection (`tracking.name_held_s`), nor on a stretch with no bumper read while a teammate
  has just vanished right beside the robot (`hidden_mate_m`, `hidden_mate_s`): one is probably behind the other, the
  box may hold either, and both appearance and continuity can then follow the wrong one.
* OCR: CRNN (conv + BiGRU, CTC). Crops are tightened to the alliance-coloured bumper band (longest
  run of colour-covered rows). Pretrained on synthetic bumper numbers, then fine-tuned on
  hand-verified real crops: per tracklet, three band crops are shown and the tracklet's team is
  confirmed by eye; every crop of the tracklet inherits it (`labels/ocr/manual/`). Batches mix
  real and synthetic crops. Only constrained scoring: the 3 alliance candidates' CTC
  log-likelihoods → probabilities; quality = best candidate's per-character likelihood, calibrated
  on validation matches (reads below `ocr_min_quality` are ignored). Automatic label bootstraps
  (EasyOCR votes + CRNN evidence per tracklet) exist for unattended runs (`labels/ocr/matches/`).
* Online locker (`locker.py`, produces `identity_events.jsonl`): evidence = clipped log-probs,
  global Hungarian per alliance with locked pairs fixed, lock on posterior + margin + agreeing reads,
  lock by elimination (with cool-down), CUSUM change detection for unlocks; on an alarm the
  contradicted team is swapped with / taken from the partner that holds it (if the partner reads
  back or has gone silent), post-contact kept-vs-swapped test.
* Final identities (`tracklets.py`): tracks are split where the robot may have changed (proximity
  episodes, start/end of a release or re-acquisition, coasts ≥0.3 s, innovation jumps, evidence
  change points) and an exact MILP per alliance assigns each tracklet a team or "unassigned" (cost
  per matched frame), maximising read evidence + continuity bonuses, concurrent tracklets distinct.
  Unassigned coasts inherit a neighbouring team when free and not contradicted; then per frame, an
  undecided track whose two alliance partners are firmly read (locked) as the other two teams gets the
  third (3 slots, 3 robots), unless its own reads contradict that. Offline, so a robot shows its correct
  number from the start of each tracklet.
  `is_locked` = posterior ≥ lock_p from ≥ lock_min_reads reads.

**Live score** (`ingest/overlay_score.py`): beside the overlay clock the nearest large digits on each side
are the alliance scores (alliance from the background colour), sampled at 2 Hz over the match; reads off
their neighbours' median are dropped, scores are made non-decreasing and stored as change points
(`scores.csv`). The clock's box is found again at several moments during the match, checked against the time
it should show (the box left by the clock reader can be on a banner shown after the match). A sample is
only read again when the picture beside the clock has changed, or every 2 s (same readings on 13 matches,
1.3–3x faster). Held-out check: 2026ksla final read 143–95 vs TBA 145–96 (TBA
includes post-match adjustments).

**Outputs** (`runs/<match>/`): `tracks.parquet` (+ render/debug columns) and `tracks.csv`
(`frame, video_t_s, match_time_s, track_id, team, alliance, x_m, y_m, vx, vy, identity_confidence,
is_locked, is_coasting`; unborn slots NaN), `identity_events.jsonl`, `homography.json`, `tracklog.npz` (identity inputs), `scores.csv` (live score),
`annotated.mp4` (second pass, final identities; a ring on the carpet under each tracked robot with its team number and last 1.5 s of path, dashed while the position is filled in), `run_meta.json`, `eval.json`, `analytics/`.

**Numbers put right by hand** (`output/corrections.py`, the app's "Fix numbers"): swaps of two teammates over
a stretch of match time, kept in `corrections.json` beside the run and applied wherever the app reads it
(tables, maps, autonomous paths, rankings, 3D replay) and to a copy, `tracks_corrected.csv`.
The tracker's own files and the annotated video are not changed.

**Analytics.** Tracks resampled to 10 Hz per team. Interactions: opposite-alliance pairs ≤1.2 m
for ≥0.5 s (gaps ≤0.3 s bridged), midpoint, duration, `likely_contact` (a robot's speed drops below
half its mean of the previous second); same-alliance → `traffic.csv`; KDE heatmap; team-pair matrix.
Recording + visualizer: every run writes `analytics/recording.json` (`output/recording.py`, format
"frctrack-recording" v1: robots' positions at 10 Hz in cm, per-sample state seen / predicted / not yet
seen, team-label changes, match clock, live score when read, contacts, roles, TBA final score). One
visualizer page (`output/viewer.html`, three.js inlined, works offline) plays any recording: `frctrack
serve` lists all runs on localhost; `frctrack viewer` writes a standalone file (drop recordings in).
Field models: 2025 from brAIn's CAD-fitted REEFSCAPE data (`paths.brain`), other seasons from the field
config (approximate). Robot orientation is not tracked. An OpenCV top-down replay MP4 is optional.
Roles in 5 s windows (50% overlap): features (opponent-half fraction, nearest-opponent distance and
proximity, teammate proximity, pursuit cosine, interactions initiated, own/opponent scoring-zone and
source-zone time, zone transitions, path ratio, cyclicity, speed, coasting fraction); idle = slow while
detected (an undetected robot coasts in place); v1 = config-weighted scores for the active roles; v2 =
LightGBM over offensive/defensive/support on features + v1 scores, trained on hand-labelled windows of
frozen runs (`labels/roles_runs`), compared by per-match grouped CV (macro-F1, mean over seeds).
Labelling convention (trajectory-only, 5 s windows): offensive = scoring cycle on the own side
(2026: alliance zone and hub; 2025: reef, processor, and loading at the own coral stations);
defensive = in the opponents' half near their robots, scoring or loading areas; support = 2026
neutral-zone fuel collection / ferrying; idle = stationary while detected. Windows that are
ambiguous without video (e.g. stationary with fuel, waiting for the hub) are left unlabelled.
Validation: Spearman of alliance offensive time vs alliance teleop points, and within each match
red-minus-blue offensive share vs red-minus-blue teleop points (controls for season scale and tracking
coverage).

**Scores in the app** come from `scores.csv`, the score counter in the broadcast picture, and from nothing
else: per match the last values shown, the points in each part of the match and a curve over time; in the
rankings each team's alliance points, auto points, opponents' points and record. They are alliance figures,
not one robot's, and the official result can be higher (some points are added after the match). Nothing
that depends on the season's game piece is counted: an earlier ball counter was removed on that ground.

**Scouting** (`analytics/scouting.py`): each live-score increase is credited (equal split) to the alliance's
robots inside their scoring zone in the 2 s before it (`analytics/scoring.csv`, an estimate: robots are
not observed scoring; opponent fouls also raise a score). `frctrack profiles` aggregates all runs per
team (`data/profiles.json`): matches, time tracked, auto routines (auto paths grouped when their resampled
points are within 1 m on average), occupancy grid (0.5 m, mirrored so the team's
alliance wall is at x = 0), auto paths, role shares, contacts, estimated points per match, teleop
cycles (scoring zone -> source zone -> scoring zone: count, median time, and with / without an opponent
within 1.5 m for >= 1 s, i.e. the defense effect). The
visualizer's Teams tab overlays a team's heatmap and auto paths; recordings carry the attributed
increases ("+N" over the credited robots).

**IRL (optional, `irl.py`).** Max-entropy IRL on a 1 m grid (9 moves, 0.5 s steps) with linear
rewards over zone features; per window, the reward weights of the ±10 s trajectory become extra role
features. Kept only if it improves roles v2 in the grouped CV; it does (`roles.model: v2_irl`).

**Eval.** IDF1 / ID switches / MOTA (motmetrics) vs sparse GT boxes labelled by team (IDs compared
as team numbers); position error at reference points; calibration
leave-one-out (each tag/landmark dropped, camera refitted, its pixels back-projected at its height:
horizontal error in m); sanity (in-field fraction, speeds, identified
and locked fractions).

## 5. CLI

Every command takes `--config PATH` and repeated `--set section.key=value` overrides (e.g.
`--set detection.tta=false`, `--set detection.conf_low=0.05`).

```
python -m frctrack harvest --years 2005-2026 [--pilot] [--crawl-only]   # bot-check aware (cool-downs)
python -m frctrack survey
python -m frctrack download-list [--out DIR]                       # pending videos: CSV + URL list
python -m frctrack import-videos --dir DIR [--force]                # ingest videos downloaded elsewhere
python -m frctrack add-video --match K --video FILE                  # any video file for one match (made 720p)
python -m frctrack keep --year Y --n N [--heldout] | --matches K...   # full videos
python -m frctrack autolabel --round R --year Y [--detector NAME --base R0 --frames-from R0]
python -m frctrack autolabel --round R --survey                    # survey frames of every season
python -m frctrack clean-labels --src R --dst Rc                     # drop static field structures
python -m frctrack train-detector --stage finetune --rounds R... [--epochs --init --name --base --batch]
python -m frctrack eval-detector --weights NAME [--rounds r0c]       # fixed held-out test set
python -m frctrack review-batch --name B --n 600 [--heldout]        # candidates + review images (data/review/B)
python -m frctrack review-apply --names B... --round rC             # verdicts -> clean round
python -m frctrack calibrate --match K --t S [--auto] [--points JSON] [--keypoints v1]
python -m frctrack keypoint-dataset [--years Y... --events E... --val-events E...] | train-keypoints | eval-keypoint-calibration --events E...
python -m frctrack new-season --year Y --layout WPILIB.json [--game G --like Y0]   # a new game: field file + season entry
python -m frctrack season-check --year Y [--matches K... --n 6 --no-camera --cpu]  # is the game ready? clock, stream score, camera
python -m frctrack refine-calibration [--events E... --frames --dry-run]   # refit cameras to the tags
python -m frctrack event --event E [--quals-only]                  # download, auto-calibrate, track, profile
python -m frctrack train-ocr [--name --init --synth-only --synth-samples --synth-epochs --workers]
python -m frctrack inherit-ocr-labels --run runs/K [--easyocr] [--tag TRACK=TEAM...]
python -m frctrack renumber-crops [--checker v3 --workers]          # repainted reader training crops
python -m frctrack train-reader [--name --init --epochs --batch --lr --synth --workers]
python -m frctrack collect-robot-pictures --runs runs/K...          # -> data/crops/robots
python -m frctrack train-appearance [--name --exclude K... --steps --workers]
python -m frctrack run --match K [--video PATH] [--match-start-s S] [--detector NAME] [--save-crops] [--no-render] [--out DIR]
python -m frctrack eval --run runs/K
python -m frctrack reassign --run runs/K                            # re-solve identities from tracklog.npz
python -m frctrack eval-calibration                                 # leave-one-out position error per event
python -m frctrack analyze --run runs/K
python -m frctrack serve [--port 8765]                               # visualizer with every run
python -m frctrack viewer [--out viewer.html] [--runs runs/K ...]     # standalone visualizer file
python -m frctrack scores --runs runs/* [--cpu]                      # live scores of finished runs
python -m frctrack profiles                                          # team scouting profiles
python -m frctrack export-trajectories [--out FILE]                  # all robot paths (parquet), e.g. for brAIn
python -m frctrack recordings --runs runs/*                          # rewrite recording.json from outputs
python -m frctrack label-roles | train-roles | validate-roles
```

## 6. Phases and acceptance

| Phase | Acceptance |
|---|---|
| 0 | SPEC approved |
| 1 | Manifest for 2005–2026; 20 pilot matches with frames; season table; resume test |
| 2 | Detector val mAP50 reported; annotated video where boxes follow robots |
| 3 | ≥99% of positions inside field+0.5 m; no output speed > 5 m/s; calibration residuals reported |
| 4 | Every track shows the correct team by mid-auto on held-out matches; lock events logged |
| 5 | 200 synthetic scenarios (contacts, crossings, occlusions, 20% wrong reads): zero identity swaps; real-video ID switches reported |
| 6 | One `run` command → per-frame data, annotated video, eval metrics |
| 7 | Expanded harvest + retrain: detector and OCR metrics improve on the fixed held-out set |
| 8 | Visualizer plays recordings offline; heatmap hotspots plausible |
| 9 | Role timelines plausible; v2 beats v1 on held-out labelled windows |
| 10 | Optional IRL: kept only if it beats roles v2 |

Current results (2026-10-09, reader and identity rows 2026-12-10; held-out = `splits/heldout.yaml`, never trained on):

| Area | Result |
|---|---|
| Harvest | 2,559 events / 220,587 matches crawled (2005–2026), 3,144 selected; harvest continues through YouTube bot-check cool-downs |
| Detector (reviewed test set `tT`: 103 held-out frames, 479 robots both reviewers boxed) | vM1 (YOLO11m, 50 epochs on ~1,230 reviewed frames x3 + 3,228 tracker-mined frames) mAP50-95 0.677, robots found 89% / correct 97% at conf 0.5 and 96% / 92% at 0.3, left/right box edges within ~1.4 px of the reviewed boxes; the earlier v2 (auto + cylinder labels): mAP50-95 0.120, robots found 49%. **Adopted** over vA0 (YOLO11s, 0.663) on box fit and precision; recall at 0.5 is 0.6 points lower, inside the noise of 103 frames |
| Detector vH2 (vM1 retrained with 334 hand-labelled hard frames, mostly from low cameras), fused with vA0 | Nine box-labelled matches of events it did not train on, whole tracker, against vM1+vA0: visible robot with nothing on it 5.5% -> 3.9% (worst match 14.3% -> 11.4%), right team 91.0% -> 92.9%, wrong 1.11% -> 0.84%; a marker moving to another robot: median per match 4 -> 0 but total 37 -> 45 (lasting 4 s or more 11 -> 19), the rise all on the three low-camera matches. Boxes found by the detector alone: 89.6% -> 92.7%, same false boxes. **Adopted.** That low cameras needed more examples was learnt from these matches |
| Calibration | leave-one-out field-position error median 3.4 cm, p90 14 cm (549 tag/landmark groups, 51 events; 39 of 56 calibrated events refitted to searched tags, the rest show too few). Before the refit, on the 108 groups there then were: 6.4 cm, 41 cm. Several fits had been 25-65 px off at the end walls |
| Auto calibration (keypoints v2) | 7/7 held-out events calibrated; field positions vs hand calibration median 0.19 m, p90 0.52 m (worst event median 0.50 m) |
| Camera set-up, keypoints v3b (in use) | v2 plus pictures from 89 more events, none of them tested on. On 24 random 2026 events: 23 set up, 18 confirmed on 8 or more field tags (v2: 16), all 23 judged right by eye from the drawn field lines (v2: 22) |
| Tracking sanity | all runs: 100% of positions in field+0.5 m, max speed ≤ 5.0 m/s |
| Bumper reader v6 (text transformer; v5 retrained with 29,372 more crops from 118 matches) | val top-1 0.961 (v5: 0.935, the earlier v3: 0.877); at quality ≥ 0.2 all reads right, 82% of them (v5: 34%, v3: 27%). In full runs with the extra detection pass, right team on the four hand-tracked matches 85.6% -> 86.4% |
| In-video detection (104 random in-play frames of the 7 held-out matches, reviewer-boxed; 423 robots in the main field view) | pipeline output finds 90.3% (raw fused detector 89.1%) with tracker thresholds conf_high 0.1 / init_conf 0.2 / detector floor 0.05; the earlier settings (0.3 / 0.6 / 0.1) found 87.2%. Coverage 65.2% of 6 robot slots per in-play frame (61.3% before), team identity 93.1% (92.2%). Detection on still test frames (96%) overstates this: it counts inset robots and clearer frames. Target 97%; the remaining misses are small robots (<60 px: 84% found) and robots the detector scores below 0.1 or does not see |
| Identity (labelled boxes) | 390 hand-labelled robot boxes (10 matches, none trained on), full runs: 96.2% shown with the correct team, 0.3% with a wrong one, 1.0% unnamed, 2.6% not found. Without the extra detection pass (measured with reader v5): 97.4% / 0.3% / 0.3% / 2.1%. Reader v3 without appearance: 91.3% right, 4.1% wrong; synthetic suite 0 swaps / 200 scenarios |
| Identity (full matches) | 4 matches with every robot hand-tracked, scored every 0.25 s within 1 m, mean of matches: position on the robot 90.6% of the time it is visible, right team 86.4%, wrong team 0.26%; main field view only: 93.3% / 89.1% / 0.26%, position error median 0.30 m, p90 0.55 m (before appearance v2, reader v6 and the extra detection pass: right 81.8%, wrong 1.05%). The identity settings were chosen while looking at these four, so they are optimistic |
| Appearance model v2 | ResNet34, 105,670 pictures of 688 robots; no match scored above, and no team in one, is in it. Against v1 (22,822 pictures of 92 robots), with mirror averaging and `appearance_weight` 2, on the four hand-tracked matches: right team 81.8% -> 85.0%, wrong 1.05% -> 0.54% |
| Roles | 251 labelled windows / 17 matches, grouped CV macro-F1: v1 0.486, v2 0.646, v2 + IRL 0.691 (IRL kept) |
| Live score | overlay read at 2 Hz; 2026ksla final 143–95 read vs TBA 145–96 (TBA adds post-match adjustments) |
| Scoring attribution | 2026ksla: 89% of score increases credited to robots in their scoring zone |
| Tracker settings | static window 30 s (93.5% vs 93.1% at 10 s); visual following off (85% vs 96%); conf 0.05, tiles: more boxes, more false ones, identity worse. TTA (`detection.tta`, on): on the four hand-tracked matches, with appearance v2, wrong team 0.54% -> 0.28% and right 85.0% -> 85.6%; on the labelled boxes slightly worse (380 -> 375 of 390 right); about twice as slow |

Unit + synthetic tests: TBA parsing/manifest/resume/budget, config, match clock, calibration (camera
fit, tags, floor map), Kalman/gating/cascade/coasting, locker, tracklets, analytics, 200-scenario
identity suite.
