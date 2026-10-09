# frctrack — SPEC

Input: one FRC match video + event/match key. Output: for every processed frame, each of the 6
robots' team number, alliance, and field position (m), with identity persistent across occlusion
and collisions; plus a 2D field map, interaction hotspots, and per-robot role timelines.
Perception (detection, OCR, tracking) is supervised. RL appears only in optional Phase 10.

## 1. Environment

| Item | Decision |
|---|---|
| Python | 3.11 venv at `.venv/` (repo on `Y:`) |
| Torch | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`, installed **before** ultralytics so it does not pull a CPU wheel |
| Deps | ultralytics, opencv-python, numpy, scipy, pandas, pyarrow, filterpy, requests, pyyaml, pytest, lightgbm, scikit-learn, yt-dlp, tqdm, matplotlib (PNG plots), motmetrics (IDF1). Pinned in `pyproject.toml` after first successful install. No PaddleOCR. |
| External tools | ffmpeg 9 and deno 2.9 (yt-dlp's YouTube JS runtime) installed via winget and on PATH; `env.py` checks both on every CLI start and fails with the winget command if missing. Docker Desktop (WSL2 backend, data root `Y:\crabbotsAI\docker-data`) runs CVAT. |
| C: protection | `C:` has ~34 GB free. `frctrack/env.py` sets `TORCH_HOME`, `YOLO_CONFIG_DIR`, and yt-dlp temp/cache dirs under `data/.cache/` before anything imports them; `PIP_CACHE_DIR` is a user env var pointing there. |
| GPU check | `scripts/check_gpu.py`: prints torch version, CUDA version, device name; exits non-zero if CUDA is unavailable or the device is not usable (runs a small matmul). |
| Windows | All paths via `pathlib`. Every entry point that uses multiprocessing or DataLoader workers is behind `if __name__ == "__main__":`. Commands given to the user are PowerShell. |
| Secrets | `TBA_API_KEY` read from env only (set as a Windows user env var); never logged, cached in request URLs, or committed. |
| Mixed precision | Ultralytics `amp=True`; OCR/ReID/role training loops use `torch.autocast("cuda", dtype=torch.bfloat16)`. |

## 2. Directory layout

```
SPEC.md  pyproject.toml  config.yaml  .gitignore
config/
  seasons.yaml              # per-season conventions (from survey, user-confirmed)
  fields/<year>.yaml        # field geometry, landmarks, zones: 2025 and 2026 only
scripts/check_gpu.py
frctrack/
  __main__.py               # CLI dispatcher
  config.py                 # dataclasses + YAML load/validate
  env.py                    # cache dirs, ffmpeg/deno checks
  harvest/   tba.py  manifest.py  select.py  download.py  quality.py  survey.py
  ingest/    video.py  sample_frames.py  cuts.py  match_clock.py
  calibration/ field.py  homography.py  manual.py  keypoints.py
  detection/ dataset.py  train_detector.py  infer.py  autolabel.py
  tracking/  kalman.py  tracker.py  reid.py  smoother.py
  identity/  schedule.py  ocr.py  train_ocr.py  locker.py  inherit_labels.py
  output/    writer.py  render.py
  analytics/ field_map.py  interactions.py  roles.py  label_roles.py
  eval/      mot.py  position.py
tests/       sim.py (synthetic robot paths + detections + OCR reads)  test_*.py
runs/        (gitignored) runs/<match_key>/...
```

Modules appear only in the phase that builds them.

## 3. Config (`config.yaml`)

All thresholds and weights live here; code has no magic numbers beyond defaults mirrored from this
file. Loaded into frozen dataclasses; unknown keys are an error.

```yaml
paths: {data: Y:/crabbotsAI/frctrack_data, runs: runs}
tba: {base_url: https://www.thebluealliance.com/api/v3, req_per_s: 2, max_retries: 5,
      backoff_s: 2.0, event_types: [0, 1, 2, 3, 4, 5]}   # regional..einstein; 99/100 offseason excluded
harvest:
  years: [2005, 2026]
  storage_budget_gb: 300
  mode: frames_only                 # frames_only | full
  keep_full_video: {enabled: true, max_matches: 40, years: [2025, 2026]}
  max_matches_per_event: 6          # spread: ~4 quals, ~2 playoffs
  max_events_per_season: 40
  season_weight: {min: 0.3, max: 1.0}   # linear ramp 2005 -> current; events = round(max_events * w)
  pilot: {matches: 20, year: latest}
  sample_fps: 1.5
  seed: 1234
  ytdlp: {format: "bv*[height=720]/bv*[height<=1080]/b[height<=1080]/bv*/b",
          limit_rate: 8M, sleep_s: [3, 8], retries: 5}
  survey: {matches_per_season: 5, frames_per_match: 10}
quality: {tier_a_min_h: 720, tier_b_min_h: 480, min_sharpness: 40.0, tier_a_min_bumper_h_px: 18}
ingest: {camera_mode: fixed, process_fps: null,    # null = native fps
         clock: {read_every_s: 0.5, min_reads: 10, max_residual_s: 0.5}}
calibration: {recalib_every_n: 5, min_keypoints: 6, ransac_reproj_px: 4.0,
              h_smoothing_alpha: 0.3, max_reproj_px: 8.0}
detection: {model: yolo11s.pt, imgsz: 1280, conf_low: 0.1, conf_high: 0.5, alliance_min_p: 0.8,
            epochs_pretrain: 60, epochs_finetune: 100, batch: 8, workers: 4}
tracking:
  max_speed_mps: 5.0
  gate_margin_m: 0.5
  mahalanobis_gate: 9.21            # chi2(2 dof, 0.99)
  q_accel: 4.0                       # process noise, m/s^2
  meas_sigma_px: 4.0                 # propagated through homography Jacobian
  w_dist: 1.0
  w_app: 0.5
  init_conf: 0.6
  embed_ema: 0.9
  smoother: rts                      # rts | none
identity:
  ocr_min_quality: 0.5
  log_p_floor: -4.0
  lock_p: 0.95
  lock_margin_logodds: 3.0
  lock_min_reads: 5
  lock_by_elimination: true
  unlock_logodds: 6.0
  unlock_min_reads: 6
  unlock_window_s: 4.0
  swap_check: {proximity_m: 1.0, window_s: 3.0, min_logodds: 4.0}
analytics:
  hz: 10
  trail_s: 3.0
  interaction_distance_m: 1.2
  interaction_min_s: 0.5
  interaction_gap_s: 0.3
  contact_speed_drop: 0.5            # likely_contact if speed falls below (1-x)*pre-event mean
  traffic_distance_m: 1.2
roles:
  window_s: 5.0
  overlap: 0.5
  idle_speed_mps: 0.3
  weights: {offensive: {...}, defensive: {...}, support: {...}}   # per-feature weights, filled in phase 9
```

`config/seasons.yaml` (one entry per year, user-confirmed after the survey):
```yaml
2024: {has_alliance_bumpers: true, has_bumper_numbers: true, typical_resolution: 720,
       camera_style: wide_elevated, use: [detect_pretrain, detect, ocr]}
2026: {..., auto_s: 20, teleop_s: 140, overlay_timer_roi: [x, y, w, h],     # search band
       overlay_masks: [[x, y, w, h], ...], field: fields/2026.yaml, use: [..., track]}
```
`use` ⊆ {detect_pretrain, detect, track, ocr}; seasons lacking alliance bumpers/numbers get
`[detect_pretrain]` only.

`config/fields/<year>.yaml`: WPILib convention (origin at blue alliance wall corner, x toward red,
meters). Written for 2025 and 2026 only (the seasons used for calibration, tracking, analytics);
the detector trains on all seasons and needs no field file. Landmark coordinates come from WPILib's AprilTag field layout plus the game
manual drawings.
```yaml
length_m: 16.54
width_m: 8.07
landmarks: {name: [x, y], ...}          # keypoint model classes + manual-click choices
zones: {red: {scoring: [[[x,y],...]], source: [...]}, blue: {...}}
```

## 4. Storage plan (`data/` below = `paths.data` = `Y:/crabbotsAI/frctrack_data`, outside the repo; ~600 GB free)

```
data/manifest.db                          SQLite (schema below)
data/tba_cache/<sha1(path)>.json          raw API responses + ETag/Last-Modified
data/frames/<year>/<event_key>/<match_key>/<frame_idx:06d>.jpg   JPEG q≈90
data/videos/<year>/<event_key>/<match_key>.mp4                     kept subset only
data/survey/<year>/contact_sheet.jpg  data/survey/seasons_draft.yaml
data/labels/detect/<round>/    YOLO-format (images symlinked/listed, labels .txt, data.yaml)
data/labels/keypoints/         YOLO-pose format
data/labels/ocr/crops.parquet  (crop_path, team, match_key, source=manual|inherited)
data/labels/gt_tracks/<match_key>.csv   MOT-style ground truth
data/labels/ref_points/<match_key>.csv  frame,team,x_m,y_m
data/labels/roles.csv          match_key,team,t0,t1,role
data/crops/<year>/<match_key>/<track_id>/<frame>.jpg
data/splits/heldout.yaml       frozen held-out match keys (never used for training)
data/models/<name>/<version>/  weights + metrics.json
data/.cache/                   pip/torch/yolo/yt-dlp caches
```

Estimate: ~300 frames × ~100 KB ≈ 30 MB per match; ~8k sampled matches ≈ 240 GB; transient
video ≤ 150 MB at a time; kept videos ~40 × 150 MB ≈ 6 GB. Budget is enforced by
`du(data/frames + data/videos)` before each download; at budget the harvester stops and prints a
summary.

### Manifest schema (SQLite)

```sql
events(event_key PK, year, name, event_type, start_date, timezone, webcasts JSON, matches_crawled INT, crawled_at)
matches(match_key PK, year, event_key, comp_level, set_number, match_number,
        red_teams JSON, blue_teams JSON, red_score, blue_score,
        scheduled_time, predicted_time, actual_time, post_result_time,   -- TBA unix times
        video_id, video_offset_s, alt_video_ids JSON, resolution_w, resolution_h, fps, duration_s,
        selected INT, keep_video INT,
        download_status TEXT CHECK IN ('no_video','pending','downloading','frames_done','kept','failed','skipped_budget'),
        frames_extracted INT, bytes_on_disk INT,
        quality_tier TEXT CHECK IN ('tier_a','tier_b','tier_c'), tier_source TEXT CHECK IN ('resolution','detector'),
        sharpness REAL, attempts INT, last_error TEXT, notes TEXT, updated_at)
frames(match_key, frame_idx, video_t_s, path, sharpness, label_status TEXT, model_conf REAL,
       PRIMARY KEY(match_key, frame_idx))
```
Team numbers stored as ints (`frc254` → 254). Score breakdowns stay in `tba_cache` and are read by
`identity/schedule.py` and roles validation.

## 5. Module interfaces

```python
# harvest
class TbaClient:  get(path: str) -> Any          # rate-limited, ETag-cached, retry w/ backoff
crawl(years, client, manifest) -> None           # events + matches -> manifest (idempotent)
select_matches(manifest, cfg) -> list[str]       # deterministic (seeded) sampling, sets selected/keep_video
download_and_sample(match_key, cfg) -> MatchResult   # yt-dlp -> ffmpeg fps sample -> tier -> delete video unless keep
run_survey(manifest, cfg) -> Path                # contact sheets + seasons_draft.yaml

# ingest
@dataclass(frozen=True) class Frame: idx: int; t_s: float; image: np.ndarray   # BGR
class VideoReader: __init__(path, process_fps=None); __iter__() -> Iterator[Frame]; fps; size; n_frames
detect_cuts(prev: Frame, cur: Frame) -> bool     # HSV histogram distance

# calibration
@dataclass class Homography: H: np.ndarray; valid: bool; reproj_px: float
    def to_field(self, pts_px) -> np.ndarray; def jacobian(self, pt_px) -> np.ndarray  # 2x2 for noise propagation
class Calibrator(Protocol): def update(self, frame: Frame, cut: bool) -> Homography
FixedCalibrator(homography_json)                 # from manual.py clicks (>=4 points)
KeypointCalibrator(model, field, cfg)            # YOLO-pose -> RANSAC; moving mode recalib + smoothing, reset on cut

# detection
@dataclass class Detection: xyxy: np.ndarray; conf: float; alliance: Literal['red','blue']|None;
    alliance_p: float; bumper_xyxy: np.ndarray|None; embedding: np.ndarray|None
class Detector: __init__(weights, cfg); __call__(frames: list[Frame]) -> list[list[Detection]]

# tracking (one tracker; space='pixel' for phase 2 / no-homography debug, 'field' otherwise)
@dataclass class TrackState: track_id: int; alliance: str; born: bool; x: float; y: float;
    vx: float; vy: float; P: np.ndarray; is_coasting: bool; last_matched_t: float; embedding: np.ndarray|None
class Tracker: __init__(cfg, space); step(frame: Frame, dets: list[Detection], H: Homography|None) -> list[TrackState]

# identity
@dataclass(frozen=True) class MatchSchedule: match_key: str; red: tuple[int,int,int]; blue: tuple[int,int,int]
get_schedule(match_key) -> MatchSchedule         # manifest first, TBA cache second
class OcrModel: score(crop: np.ndarray, candidates: Sequence[int]) -> tuple[np.ndarray, float]  # probs, quality
@dataclass class IdentityState: team: int|None; confidence: float; is_locked: bool
@dataclass class LockEvent: frame: int; match_time_s: float; track_id: int; event: Literal['assign','lock','unlock','swap'];
    team: int|None; reason: str; confidence: float; margin: float; n_reads: int
class IdentityLocker: __init__(schedule, cfg); update(frame, t, reads: dict[int, tuple[np.ndarray, float]],
    tracks: list[TrackState]) -> dict[int, IdentityState]; events: list[LockEvent]
```

### Key algorithms

- **Detector.** Stage 1: single class `robot` on all tiers. Stage 2: fine-tune from stage 1 with
  `robot_red, robot_blue, bumper` on tier_a/tier_b. Bumper boxes are attached to the robot box
  that contains them (max IoA); bumper colour confirms alliance. Detections with alliance
  probability < `alliance_min_p` are dropped from association (they cannot violate the hard constraint).
- **Ground point.** Bottom-centre of robot box → `H.to_field`. Measurement covariance =
  `J Σ_px Jᵀ` so far-side robots get proportionally larger noise.
- **Tracker.** Exactly 6 slots (3 red, 3 blue). A slot is *unborn* until a detection with conf ≥
  `init_conf` of its alliance can't be matched to a born slot; it never dies afterwards. Kalman CV
  model on `(x, y, vx, vy)` in metres, dt from timestamps, speed clamped to `max_speed_mps` after
  each update. ByteTrack two stages (high-conf, then low-conf to remaining tracks). Cost =
  `w_dist·d/gate + w_app·(1−cos(emb))`; infinite if alliance differs, Mahalanobis > gate, or
  `|z − last_matched_pos| > max_speed·(t − last_matched_t) + gate_margin` (the physical gate grows
  while coasting, so re-acquisition after long occlusion works). Hungarian per alliance. Unmatched
  tracks coast on prediction (`is_coasting=true`). No valid homography (camera cut, replay,
  non-field shot) → all tracks coast. After the pass, optional RTS smoothing of positions only.
- **ReID.** v1: HSV histogram of the robot crop with bumper region masked out. Replaced in
  phase 5/7 by a small embedding CNN trained on same-track crops (triplet loss) if v1 is the
  measured cause of swaps. Track embedding updated by EMA only on unambiguous matches.
- **OCR.** Small CRNN (conv + BiGRU + CTC) on grayscale bumper crops (48×160). For a track of
  alliance A, score each of A's 3 teams by CTC log-likelihood of its digit string; softmax over
  the 3 → probs. `quality` = sigmoid head trained on readable vs unreadable crops; reads below
  `ocr_min_quality` are ignored. Constrained scoring only; never open-vocabulary output.
- **Locker.** Evidence `E[track, team] += max(log p, log_p_floor)` per accepted read. Per
  alliance, Hungarian over `−E` with locked pairs fixed. Lock when posterior (softmax of E row)
  > `lock_p`, log-odds margin > `lock_margin_logodds`, and ≥ `lock_min_reads` reads agreeing with
  the assignment. With 2 of 3 locked and `lock_by_elimination`, the third locks (reason
  `elimination`). Unlock when contradiction (Σ over reads in `unlock_window_s` of log p(best
  other) − log p(locked)) > `unlock_logodds` with ≥ `unlock_min_reads` reads; then re-solve.
  **Swap check (phase 5):** when two same-alliance tracks come within `swap_check.proximity_m`,
  after they separate the locker compares evidence for kept vs swapped identities over
  `window_s`; if swapped wins by `min_logodds`, both identities are exchanged (event `swap`).
  Every event is logged to `identity_events.jsonl`.
- **Match clock** (`ingest/match_clock.py`). Reads the on-screen FMS overlay countdown with
  EasyOCR (digits only) inside a per-season search band (`overlay_timer_roi`; overlay layouts
  differ between events, so the clock is the largest `m:ss` text in the band). The display rounds
  remaining time up and sits frozen at `auto_s` before the match and at `teleop_s` during the
  auto→teleop pause; those values are discarded and the rest give robust medians for the auto
  and teleop start → `match_start_s`, per-frame `match_time_s` and `period`
  (pre/auto/pause/teleop/post). Falls back to `--match-start-s`; a video with no readable overlay
  (e.g. fisheye on-field cameras) is not tracked. Also used to restrict frame sampling
  and training to in-match frames. TBA `actual_time`/`post_result_time` are stored for the
  (optional) livestream segmentation and for cross-checking match order.

## 6. Outputs (`runs/<match_key>/`)

| File | Content |
|---|---|
| `tracks.parquet`, `tracks.csv` | one row per (frame, slot): `frame, video_t_s, match_time_s, track_id, team, alliance, x_m, y_m, vx, vy, identity_confidence, is_locked, is_coasting`. Unborn slots: NaN position. |
| `identity_events.jsonl` | LockEvent records |
| `homography.json` | per-frame or fixed H, validity, reprojection error |
| `annotated.mp4` | boxes, team number, lock state (ffmpeg H.264 pipe) |
| `eval.json` | IDF1, ID switches, MOTA, position error (if GT exists) |
| `run_meta.json` | git SHA, config hash, model versions, timings |
| `analytics/field_map.mp4`, `field_map.html` | top-down replay; HTML is a single offline file (inline JSON at `analytics.hz`, canvas, scrubbable timeline) |
| `analytics/interactions.csv` | `start_frame, end_frame, team_a, team_b, mid_x, mid_y, duration_s, likely_contact` |
| `analytics/traffic.csv` | same columns, same-alliance |
| `analytics/interaction_heatmap.png`, `pair_matrix.csv` | KDE of midpoints over field drawing; team×team counts |
| `analytics/roles.csv`, `roles_timeline.png`, `roles_summary.csv` | window-level roles; per-team % and summary label |

## 7. Analytics definitions

- **Interaction**: opposite-alliance pair with distance ≤ `interaction_distance_m` for ≥
  `interaction_min_s` (gaps ≤ `interaction_gap_s` bridged). `likely_contact` when either robot's
  min speed during the event < (1 − `contact_speed_drop`) × its mean speed in the 1 s before.
  Same-alliance → `traffic`.
- **Role features (per window)**: opponent-half fraction; mean distance to nearest opponent;
  pursuit = mean cos(velocity, direction to nearest opponent) while speed > idle; interactions
  initiated (events where this robot's pursuit at onset exceeds the other's); time in own scoring
  zones; cyclicity = zone-transition count between own source and scoring zones plus
  1 − net displacement / path length; mean speed.
- **v1** weighted rule scores, `idle` if mean speed < `idle_speed_mps`, else argmax.
  **v2** LightGBM on features + v1 scores, trained on `data/labels/roles.csv`
  (`label_roles.py`: loops a window's field-map clip in an OpenCV window; keys o/d/s/i, n=skip, q=quit).
- **Validation**: TBA gives scores per alliance, not per robot, so report Spearman correlation
  between alliance-summed offensive time and alliance teleop points across all processed matches.

## 8. CLI

```
python -m frctrack harvest --years 2005-2026 --config config.yaml [--pilot] [--crawl-only]
python -m frctrack survey  --config config.yaml
python -m frctrack sample  --match MATCH_KEY --fps 1.5            # labeling export
python -m frctrack autolabel --round N                             # pre-annotations, least-confident first
python -m frctrack train-detector --stage pretrain|finetune
python -m frctrack calibrate --video PATH --year YYYY              # manual click tool
python -m frctrack inherit-ocr-labels --match MATCH_KEY --tag TRACK_ID=TEAM
python -m frctrack train-ocr
python -m frctrack run --video PATH --event EVENT_KEY --match MATCH_KEY --config config.yaml [--match-start-s S]
python -m frctrack eval --run runs/MATCH_KEY
python -m frctrack label-roles | train-roles
```

## 9. Labeling pipeline

1. Round r0 is bootstrapped without a human: `autolabel --round r0` runs Grounding DINO
   ("red bumper. blue bumper. robot.") on overlapping 2x-upscaled tiles of in-match frames, drops
   boxes inside `overlay_masks`, drops boxes that recur at the same pixel location in >25% of a
   match's frames (static field structures under a mostly fixed camera), keeps only bumpers with a
   clear red/blue colour, and pairs each with a containing robot box (or synthesizes one).
2. Rough detector → `autolabel --detector ...` writes pre-annotations for later rounds, with a
   per-frame uncertainty (`review_order.csv`, most uncertain first) so any human correction in
   CVAT (`sample` exports frames; YOLO import/export) goes where it matters. Repeat rounds.
3. OCR labels: run tracker on a kept video; user tags one bumper crop per track
   (`--tag TRACK_ID=TEAM`) or the locker's high-confidence lock is accepted; every crop of that
   track inherits the label. Crops near same-alliance close approaches are excluded.
4. Keypoints: ~100 frames per tracked season with field landmarks (phase 3).
5. `data/splits/heldout.yaml` is created in phase 2 from kept videos and frozen.

## 10. Phases and acceptance tests

| Phase | Build | Acceptance (all also require `pytest` green) |
|---|---|---|
| 0 | SPEC.md | User approval |
| 1 | env + check_gpu, TBA client/cache, manifest, crawl 2005–2026, selection, pilot (20 matches, latest season), survey | `events` rows for every year 2005–2026, all `matches_crawled=1`; per-year table of matches / with-video printed; 20 pilot matches `frames_done` with frames on disk and tiers set; interrupt-and-rerun test re-downloads nothing; contact sheets + draft season table shown to user |
| 2 | ingest, match clock, sampling, CVAT setup, detector (user labels r0), pixel-space tracker | Match clock within ±0.5 s of hand-marked start on 5 pilot matches; detector val mAP50 reported; `annotated.mp4` for one match where boxes follow robots (user review) |
| 3 | 2025/2026 field configs, manual calibration, field-space tracker, then keypoint model + moving mode | ≥ 99% of born-track positions inside field + 0.5 m; zero output speeds > `max_speed_mps`; manual-H reprojection error on held-out clicked points < 8 px; median position error at reference points reported |
| 4 | schedule, OCR + label inheritance, locker | On 3 held-out matches every born track shows the correct team by `auto_s/2`; `identity_events.jsonl` present |
| 5 | coasting/unlock hardening, swap check, ReID upgrade if needed | Synthetic suite: 200 seeded scenarios (crossings, collisions, 2–5 s occlusions, 20% wrong OCR reads) → 0 identity swaps; real-video ID switches on GT-labeled matches reported |
| 6 | output writer, render, eval | One `run` command produces §6 core files + `eval.json` (IDF1, IDSW, position error) |
| 7 | full harvest (after size/time plan approval), retrain | Detector mAP50-95 and OCR constrained top-1 on `heldout.yaml` both exceed phase-4 checkpoints |
| 8 | field_map, interactions | HTML replay opens offline and scrubs; heatmap reviewed by user |
| 9 | roles v1 → v2 | User confirms timelines on 2 matches; v2 macro-F1 > v1 on held-out labeled windows |
| 10 | optional IRL (only on explicit approval) | Kept only if it beats roles v2 on held-out windows |

Each phase ends with: acceptance run shown to user → stop → one commit on approval.

## 11. Tests

Unit: TBA parsing (fixture JSON), manifest upsert/status transitions, resume/skip and budget
stop, homography projection round-trip and Jacobian, Kalman predict/update and speed clamp,
physical + Mahalanobis gating, alliance hard constraint, Hungarian identity uniqueness, lock /
elimination / unlock rules, coasting persistence, swap check, interaction run-length + contact
flag, traffic separation, each role feature.
Synthetic (`tests/sim.py`): seeded 6-robot paths with crossings, same-alliance collisions,
pursuits, occlusion dropouts, detection noise in pixels via a known H, and OCR reads with
configurable error/unreadable rates. Drives tracker, locker, interactions, roles end-to-end
without trained models.
