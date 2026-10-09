"""Typed configuration loaded from YAML. Unknown keys are an error."""
from __future__ import annotations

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
    overlay_timer_roi: tuple[float, float, float, float] | None = None   # normalized x, y, w, h
    overlay_masks: tuple[tuple[float, float, float, float], ...] = ()    # broadcast graphics, ignored by detection
    field: str | None = None
    notes: str = ""


@dataclass(frozen=True)
class DetectionConfig:
    model: str = "yolo11s.pt"
    imgsz: int = 1280
    conf_low: float = 0.1
    conf_high: float = 0.5
    alliance_min_p: float = 0.8
    epochs_pretrain: int = 60
    epochs_finetune: int = 100
    batch: int = 8
    workers: int = 4
    val_frac: float = 0.15


@dataclass(frozen=True)
class SpaceConfig:
    """Kinematics/gating in one coordinate space (metres for field, pixels for pixel)."""
    max_speed: float
    gate_margin: float
    q_accel: float
    birth_min_sep: float
    ambiguity_radius: float
    meas_sigma: float          # measurement std; for field space it is in pixels, propagated via H


@dataclass(frozen=True)
class TrackingConfig:
    field: SpaceConfig = SpaceConfig(5.0, 0.5, 4.0, 0.6, 1.5, 4.0)
    pixel: SpaceConfig = SpaceConfig(900.0, 40.0, 2000.0, 15.0, 60.0, 4.0)
    mahalanobis_gate: float = 9.21
    conf_high: float = 0.5
    init_conf: float = 0.6
    w_dist: float = 1.0
    w_app: float = 0.5
    embed_ema: float = 0.9
    coast_velocity_tau_s: float = 1.0
    smoother: str = "rts"


@dataclass(frozen=True)
class Config:
    paths: PathsConfig
    tba: TbaConfig = TbaConfig()
    harvest: HarvestConfig = HarvestConfig()
    quality: QualityConfig = QualityConfig()
    ingest: IngestConfig = IngestConfig()
    detection: DetectionConfig = DetectionConfig()
    tracking: TrackingConfig = TrackingConfig()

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
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = _build(Config, raw, path.name)
    base = path.resolve().parent
    paths = PathsConfig(
        data=cfg.paths.data if cfg.paths.data.is_absolute() else base / cfg.paths.data,
        runs=cfg.paths.runs if cfg.paths.runs.is_absolute() else base / cfg.paths.runs,
    )
    return Config(**{**{f.name: getattr(cfg, f.name) for f in fields(cfg)}, "paths": paths})


def load_seasons(path: Path) -> dict[int, SeasonConfig]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {int(y): _build(SeasonConfig, v, f"{Path(path).name}[{y}]") for y, v in raw.items()}
