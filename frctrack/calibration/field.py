"""Per-season field geometry (WPILib coordinates, metres)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class Field:
    year: int
    length: float
    width: float
    landmarks: dict[str, np.ndarray]
    obstacles: dict[str, np.ndarray]
    zones: dict[str, dict[str, list[np.ndarray]]]   # alliance -> kind -> polygons
    apriltags: dict[int, list[float]]                # id -> [x, y, z, qw, qx, qy, qz]
    blue_floor: tuple[np.ndarray, ...] = ()          # painted blue; turned 180 degrees, each is painted red
    keypoints_like: int | None = None                # season whose trained corner/centre-line classes the keypoint model may reuse

    @property
    def points3d(self) -> dict[str, np.ndarray]:
        """Every named 3D point usable for calibration: floor landmarks (z=0) and tag centres/corners."""
        from frctrack.calibration.camera import tag_points

        pts = {k: np.array([v[0], v[1], 0.0]) for k, v in self.landmarks.items()}
        pts.update(tag_points(self.apriltags))
        return pts

    def contains(self, xy: np.ndarray, margin: float = 0.0) -> bool:
        x, y = xy
        return -margin <= x <= self.length + margin and -margin <= y <= self.width + margin

    def in_obstacle(self, xy: np.ndarray, shrink: float = 0.0) -> bool:
        """Inside a field structure robots cannot enter (more than `shrink` metres from its edge)."""
        p = (float(xy[0]), float(xy[1]))
        return any(cv2.pointPolygonTest(poly.astype(np.float32), p, True) > shrink for poly in self.obstacles.values())

    def in_zone(self, xy: np.ndarray, alliance: str, kind: str) -> bool:
        p = (float(xy[0]), float(xy[1]))
        return any(cv2.pointPolygonTest(poly.astype(np.float32), p, False) >= 0
                   for poly in self.zones[alliance][kind])

    def own_half(self, x: float, alliance: str) -> bool:
        return x < self.length / 2 if alliance == "blue" else x >= self.length / 2


def load_field(config_dir: Path, year: int, rel_path: str) -> Field:
    raw = yaml.safe_load((Path(config_dir) / rel_path).read_text(encoding="utf-8"))
    arr = lambda v: np.asarray(v, dtype=float)  # noqa: E731
    return Field(
        year=year, length=float(raw["length_m"]), width=float(raw["width_m"]),
        landmarks={k: arr(v) for k, v in raw["landmarks"].items()},
        obstacles={k: arr(v) for k, v in raw.get("obstacles", {}).items()},
        zones={a: {k: [arr(p) for p in polys] for k, polys in kinds.items()} for a, kinds in raw["zones"].items()},
        apriltags={int(k): list(map(float, v)) for k, v in raw.get("apriltags", {}).items()},
        blue_floor=tuple(arr(p) for p in raw.get("blue_floor", [])),
        keypoints_like=int(raw["keypoints_like"]) if raw.get("keypoints_like") else None,
    )
