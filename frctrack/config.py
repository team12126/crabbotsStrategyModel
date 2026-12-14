"""Typed configuration loaded from YAML. Unknown keys are an error."""
from __future__ import annotations

import os
import types
import typing
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path

import yaml


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class PathsConfig:
    data: Path
    runs: Path
    brain: Path | None = None          # brAIn checkout: 2025 field CAD data for the visualizer


@dataclass(frozen=True)
class TbaConfig:
    base_url: str = "https://www.thebluealliance.com/api/v3"
    req_per_s: float = 2.0
    max_retries: int = 5
    backoff_s: float = 2.0
    current_season_max_age_s: int = 86400
    event_types: tuple[int, ...] = (0, 1, 2, 3, 4, 5)


@dataclass(frozen=True)
class KeepVideoConfig:
    enabled: bool = True
    max_matches: int = 40
    years: tuple[int, ...] = ()


@dataclass(frozen=True)
class SeasonWeightConfig:
    min: float = 0.3
    max: float = 1.0


@dataclass(frozen=True)
class PilotConfig:
    matches: int = 20
    year: str | int = "latest"


@dataclass(frozen=True)
class YtdlpConfig:
    format: str = "bv*[height=720]/bv*[height<=1080]/b[height<=1080]/bv*/b"
    limit_rate: str = "8M"
    sleep_s: tuple[float, float] = (3.0, 8.0)
    retries: int = 5


@dataclass(frozen=True)
class SurveyConfig:
    matches_per_season: int = 5
    frames_per_match: int = 10
    thumb_w: int = 320


@dataclass(frozen=True)
class HarvestConfig:
    years: tuple[int, int] = (2005, 2026)
    storage_budget_gb: float = 300.0
    mode: str = "frames_only"
    keep_full_video: KeepVideoConfig = KeepVideoConfig()
    max_matches_per_event: int = 6
    playoff_share: float = 0.34
    max_events_per_season: int = 40
    season_weight: SeasonWeightConfig = SeasonWeightConfig()
    pilot: PilotConfig = PilotConfig()
    sample_fps: float = 1.5
    jpeg_quality: int = 3
    max_attempts: int = 3
    workers: int = 2
    bot_cooldown_s: float = 1800.0
    bot_cooldown_max_s: float = 7200.0
    seed: int = 1234
    ytdlp: YtdlpConfig = YtdlpConfig()
    survey: SurveyConfig = SurveyConfig()


@dataclass(frozen=True)
class QualityConfig:
    tier_a_min_h: int = 720
    tier_b_min_h: int = 480
    min_sharpness: float = 40.0


@dataclass(frozen=True)
class ClockConfig:
    read_every_s: float = 0.5
    min_reads: int = 10
    max_residual_s: float = 0.75


@dataclass(frozen=True)
class IngestConfig:
    camera_mode: str = "fixed"            # fixed | moving
    process_fps: float | None = None      # None = native
    cut_threshold: float = 0.45
    clock: ClockConfig = ClockConfig()


@dataclass(frozen=True)
class SeasonConfig:
    has_alliance_bumpers: bool
    has_bumper_numbers: bool
    typical_resolution: int
    camera_style: str
    use: tuple[str, ...] = ("detect_pretrain",)
    auto_s: float = 15.0
    teleop_s: float = 135.0
    overlay_timer_rois: tuple[tuple[float, float, float, float], ...] = ()   # search bands, normalized x, y, w, h
    overlay_masks: tuple[tuple[float, float, float, float], ...] = ()    # broadcast graphics, ignored by detection
    field: str | None = None
    notes: str = ""


@dataclass(frozen=True)
class CalibrationConfig:
    recalib_every_n: int = 5          # moving cameras; fixed cameras re-register every fixed_every_n
    fixed_every_n: int = 30
    smoothing_alpha: float = 0.3      # EMA weight of a new registration (same reference, no cut)
    min_inliers: int = 40
    ransac_reproj_px: float = 4.0
    max_reproj_px: float = 8.0
    field_margin_m: float = 0.5
    centre_offset_m: float = 0.0      # reported position = this far beyond the bumper's near edge (robot centre)
    keypoints: str = "v3b"            # field keypoint model (data/models/keypoints/<name>) for the automatic camera set-up


@dataclass(frozen=True)
class DetectionConfig:
    weights: str = "v1"                # data/models/detector/<weights>/best.pt used by `run`
    model: str = "yolo11s.pt"
    imgsz: int = 1280
    conf_low: float = 0.1
    conf_high: float = 0.5
    alliance_min_p: float = 0.0        # the detector's class says the alliance (a bumper-colour check can overrule it only above this)
    epochs_pretrain: int = 60
    epochs_finetune: int = 100
    batch: int = 8
    workers: int = 4
    val_frac: float = 0.15
    tta: bool = False                  # test-time augmentation in `run` (higher recall, slower)
    static_window_s: float = 10.0      # detections fixed in the image this long are dropped (field structures)
    person_model: str = ""             # data/models/<this>: segmentation model with class 0 = person ("" = no filter)
    person_max_share: float = 0.75     # a box this much one person's pixels, over their head and shoulders, ...
    person_upper: float = 0.45         # (... meaning its centre is in this top part of the person) ...
    person_max_conf: float = 0.5       # ... and detected less surely than this, is the person, not a robot
    person_every_n: int = 5            # find the people every n-th processed frame


@dataclass(frozen=True)
class SpaceConfig:
    """Kinematics/gating in one coordinate space (metres for field, pixels for pixel)."""
    max_speed: float
    gate_margin: float
    q_accel: float
    birth_min_sep: float
    ambiguity_radius: float
    meas_sigma: float          # measurement std; for field space it is in pixels, propagated via H
    jump: float = 0.5          # innovation beyond this marks a possible change of robot


@dataclass(frozen=True)
class OfflineConfig:
    """Whole-match association (tracking/offline.py). Distances in metres, times in seconds."""
    min_conf: float = 0.05            # weaker detections are not used
    plan_conf: float = 0.0            # above min_conf: only detections this sure choose the paths; weaker ones carry them on
    faint_gap_s: float = 1.0          # ... for as long as there is one at least this often
    piece_gap_s: float = 0.4          # a piece ends after this long without a detection
    piece_gate_m: float = 0.8         # ... and takes detections this close to where it is heading (+ speed x gap)
    piece_speed: float = 4.0
    crowd_m: float = 1.0              # two candidates this close ...
    ambiguous_m: float = 0.5          # ... and this nearly equal: stop both pieces rather than guess
    dup_iou: float = 0.45             # two boxes of one colour overlapping this much are one robot
    dup_inside: float = 0.7           # ... or this much of the smaller inside the larger, within dup_m
    dup_m: float = 0.6
    single_conf: float = 0.3          # a lone detection needs this confidence to be considered
    v_max: float = 6.0                # a link between pieces must be drivable
    link_margin_m: float = 0.8
    max_gap_s: float = 20.0
    successors: int = 40              # links kept per piece
    conf_floor: float = 0.02          # reward per second of detection: min(conf, conf_cap) - conf_floor
    conf_cap: float = 0.7
    gap_cost: float = 0.04            # per second between linked pieces
    dist_cost: float = 0.1            # x distance / drivable distance
    look_cost: float = 1.2            # x (1 - cosine) of the two pieces' appearance
    link_cost: float = 0.02
    end_cost: float = 0.01            # per second of match not covered before a path starts / after it ends
    still_m: float = 0.4              # a piece that never moves and is weakly detected is scenery
    still_conf: float = 0.35
    still_s: float = 3.0
    still_weight: float = 0.1
    break_gap_s: float = 1.0          # after a link over a gap this long, or ...
    break_dist_m: float = 1.0         # ... a step this large, the team is decided afresh
    max_interp_s: float = 12.0        # output: interpolate between detections across gaps up to this long
    max_hold_s: float = 1.0           # output: report a lost robot at its last detection this long
    name_near_s: float = 3.0          # output: an unnamed end of a gap counts as the team its track had this near


@dataclass(frozen=True)
class TrackingConfig:
    field: SpaceConfig = SpaceConfig(5.0, 0.5, 4.0, 0.6, 1.5, 4.0, 0.5)
    pixel: SpaceConfig = SpaceConfig(900.0, 40.0, 2000.0, 15.0, 60.0, 4.0, 40.0)
    mahalanobis_gate: float = 9.21
    conf_high: float = 0.5
    init_conf: float = 0.6
    static_protect_m: float = 1.0     # a track that has driven this far (m) is a robot: the static filter keeps its detections
    static_protect_s: float = 10.0    # ... for this long after its last match
    w_dist: float = 1.0
    w_app: float = 0.5
    embed_ema: float = 0.9
    coast_velocity_tau_s: float = 1.0
    recent_s: float = 0.15            # matching cascade: tracks matched within this pick first
    orphan_s: float = 0.3             # unclaimed confident detection this long -> re-acquire with a duplicate track
    dup_s: float = 0.5                # two tracks overlapping this long -> release the staler one
    lost_s: float = 0.5               # a track unmatched this long may re-acquire an unclaimed robot
    smoother: str = "rts"
    max_interp_s: float = 0.0         # output: interpolate only across gaps up to this long (0 = any)
    max_hold_s: float = 0.0           # output: hold a lost robot's position at most this long (0 = forever)
    name_held_s: float = -1.0         # output: a held position keeps its team this long (-1 = while it is held)
    follow_max_s: float = 0.0          # visual following of missed robots for up to this long (0 = off)
    follow_min_score: float = 0.6      # template match (normalised correlation) needed
    follow_r_scale: float = 4.0        # measurement variance multiplier for followed boxes
    association: str = "online"        # "offline": each alliance's paths are chosen over the whole match (field space)
    offline: OfflineConfig = OfflineConfig()


@dataclass(frozen=True)
class SwapCheckConfig:
    proximity_m: float = 1.5       # same-alliance tracks closer than this may have swapped
    window_s: float = 3.0          # evidence window after they separate
    min_logodds: float = 4.0       # swapped hypothesis must win by this much


@dataclass(frozen=True)
class IdentityConfig:
    ocr_model: str = "v1"              # data/models/ocr/<name>/best.pt
    bumper_min_px: int = 8             # bumper boxes shorter than this are not read
    crop_every_n: int = 3              # save every n-th bumper crop (OCR training data)
    read_every_n: int = 1              # read the bumpers every n-th processed frame (neighbours show the same view)
    ocr_min_quality: float = 0.5
    log_p_floor: float = -4.0
    lock_p: float = 0.95
    lock_margin_logodds: float = 3.0
    lock_min_reads: int = 5
    lock_by_elimination: bool = True
    unlock_logodds: float = 8.0
    unlock_min_reads: int = 4
    unlock_window_s: float = 4.0
    swap_check: SwapCheckConfig = SwapCheckConfig()
    continuity_contact: float = 2.0     # offline: log-odds prior that a robot did not change across a contact
    continuity_coast: float = 2.0       # ... across a coast longer than 1 s
    continuity_reacquire: float = 0.0   # ... across a re-acquisition (no prior)
    evidence_split_logodds: float = 9.0   # offline: split a tracklet where its reads switch team by this much
    evidence_split_min_reads: int = 4
    evidence_split_continuity: float = 0.0
    fill_by_elimination: bool = True
    repeat_distance_m: float = 0.5      # reads while the robot stays this close are nearly one view of it ...
    repeat_reads: int = 40              # ... and count together as at most this many reads (0 = no limit)
    appearance_model: str = ""          # data/models/appearance/<name>/best.pt ("" = names from reads alone)
    appearance_every_n: int = 3         # picture every matched robot each n-th processed frame
    appearance_per_stretch: int = 12    # at most this many pictures speak for one stretch of a track
    appearance_min_examples: int = 5    # a team needs this many pictures to be compared with
    appearance_ridge: float = 0.001
    appearance_weight: float = 1.0
    appearance_repeat: int = 0          # pictures from one place count at most this often (0 = all count)
    appearance_temperature: float = 0.1
    appearance_unknown: float = 0.33    # score of a team that has no pictures yet
    appearance_min_agree: float = 0.95  # appearance naming the read robot less often than this: the robots look
    # alike, and that alliance shows numbers only where a bumper was read (0 = off)
    hide_contradicted: bool = True      # do not show a name the stretch's own evidence speaks against
    hidden_mate_m: float = 0.0          # no name without a read where a teammate has just vanished this close (0 = off)
    hidden_mate_s: float = 5.0          # ... "just": it was last detected within this long


@dataclass(frozen=True)
class AnalyticsConfig:
    hz: float = 10.0
    trail_s: float = 3.0
    interaction_distance_m: float = 1.2
    interaction_min_s: float = 0.5
    interaction_gap_s: float = 0.3
    contact_speed_drop: float = 0.5
    traffic_distance_m: float = 1.2
    kde_bandwidth_m: float = 0.6


@dataclass(frozen=True)
class RolesConfig:
    window_s: float = 5.0
    overlap: float = 0.5
    idle_speed_mps: float = 0.3
    idle_max_coast: float = 0.5        # idle only when detected for most of the window
    model: str = "v2"                  # data/models/roles/<name>/model.txt (v1 rules when absent)
    weights: dict = None               # role -> feature -> weight (v1 rules)


@dataclass(frozen=True)
class Config:
    paths: PathsConfig
    tba: TbaConfig = TbaConfig()
    harvest: HarvestConfig = HarvestConfig()
    quality: QualityConfig = QualityConfig()
    ingest: IngestConfig = IngestConfig()
    calibration: CalibrationConfig = CalibrationConfig()
    detection: DetectionConfig = DetectionConfig()
    tracking: TrackingConfig = TrackingConfig()
    identity: IdentityConfig = IdentityConfig()
    analytics: AnalyticsConfig = AnalyticsConfig()
    roles: RolesConfig = RolesConfig()

    @property
    def data(self) -> Path:
        return self.paths.data

    @property
    def manifest_path(self) -> Path:
        return self.paths.data / "manifest.db"


def _coerce(tp, value, where: str):
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        if value is None:
            return None
        tp = next(a for a in typing.get_args(tp) if a is not type(None))
        origin = typing.get_origin(tp)
    if is_dataclass(tp):
        return _build(tp, value, where)
    if tp is Path:
        return Path(value)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        args = typing.get_args(tp)
        item_tp = args[0] if len(args) == 2 and args[1] is Ellipsis else None
        if item_tp is None and len(args) != len(value):
            raise ConfigError(f"{where}: expected {len(args)} items, got {len(value)}")
        return tuple(_coerce(item_tp or args[i], v, f"{where}[{i}]") for i, v in enumerate(value))
    if tp is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _build(cls, data, where: str):
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
    kwargs = {k: _coerce(hints[k], v, f"{where}.{k}") for k, v in data.items()}
    try:
        return cls(**kwargs)
    except TypeError as e:
        raise ConfigError(f"{where}: {e}") from e


def load_config(path: Path) -> Config:
    """FRCTRACK_DATA and FRCTRACK_RUNS in the environment replace paths.data and paths.runs: an installed app keeps
    both in the user's own folder and says where when it starts the program and every step it runs."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for key, var in (("data", "FRCTRACK_DATA"), ("runs", "FRCTRACK_RUNS")):
        if os.environ.get(var):
            raw.setdefault("paths", {})[key] = os.environ[var]
    cfg = _build(Config, raw, path.name)
    base = path.resolve().parent
    paths = PathsConfig(
        data=cfg.paths.data if cfg.paths.data.is_absolute() else base / cfg.paths.data,
        runs=cfg.paths.runs if cfg.paths.runs.is_absolute() else base / cfg.paths.runs,
        brain=None if cfg.paths.brain is None else
        (cfg.paths.brain if cfg.paths.brain.is_absolute() else base / cfg.paths.brain),
    )
    return Config(**{**{f.name: getattr(cfg, f.name) for f in fields(cfg)}, "paths": paths})


def load_seasons(path: Path) -> dict[int, SeasonConfig]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {int(y): _build(SeasonConfig, v, f"{Path(path).name}[{y}]") for y, v in raw.items()}
