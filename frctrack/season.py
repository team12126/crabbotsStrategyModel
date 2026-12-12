"""Bringing a new game into the tracker.

What the tracker needs to know about a game is in two files: the field description
(`config/fields/<year>.yaml`: size, floor landmarks, AprilTag poses, zones) and the season's entry in
`config/seasons.yaml` (match timing, and where the broadcast puts its clock and banners). Robots, the
detector, the bumper reader and the identity solver do not depend on the game.

`new_season` writes both. The tag poses and the field size come from the WPILib AprilTag layout json that
every game ships; the broadcast conventions are copied from the season it is most like. Zones start as each
alliance's half of the field: edit them to the game's scoring and loading areas for scoring attribution.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import yaml

CORNERS = ("corner_x0_y0", "corner_xL_y0", "corner_xL_yW", "corner_x0_yW", "center_y0", "center_yW")


def read_layout(path: Path) -> tuple[dict[int, list[float]], float | None, float | None]:
    """Tag poses [x, y, z, qw, qx, qy, qz] by id, and the field's length and width, from a WPILib layout json."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    listed = raw.get("tags", raw.get("field-tags"))          # WPILib's two layout formats (the newer says field-tags)
    if not isinstance(listed, list) or not listed:
        raise ValueError(f"{path}: no AprilTag list (expected a WPILib layout with `tags` or `field-tags`)")
    tags = {}
    for t in listed:
        tr, q = t["pose"]["translation"], t["pose"]["rotation"]["quaternion"]
        tags[int(t["ID"])] = [round(float(tr["x"]), 4), round(float(tr["y"]), 4), round(float(tr["z"]), 4),
                              round(float(q["W"]), 6), round(float(q["X"]), 6), round(float(q["Y"]), 6),
                              round(float(q["Z"]), 6)]
    size = raw.get("field") or raw.get("field-dimensions") or {}
    return tags, size.get("length"), size.get("width")


def field_dict(year: int, game: str, tags: dict[int, list[float]], length: float, width: float, source: str,
               keypoints_like: int | None = None) -> dict:
    """A field description with what every game has: the corners and the ends of the centre line as landmarks,
    no obstacles, and each alliance's half as its scoring zone (blue at small x)."""
    L, W = round(float(length), 4), round(float(width), 4)
    half = L / 2
    out: dict = {"game": game, "source": source}
    if keypoints_like:
        out["keypoints_like"] = int(keypoints_like)
    out["length_m"], out["width_m"] = L, W
    out["landmarks"] = {"corner_x0_y0": [0.0, 0.0], "corner_xL_y0": [L, 0.0], "corner_xL_yW": [L, W],
                        "corner_x0_yW": [0.0, W], "center_y0": [round(half, 4), 0.0], "center_yW": [round(half, 4), W]}
    out["obstacles"] = {}
    blue = [[0.0, 0.0], [round(half, 4), 0.0], [round(half, 4), W], [0.0, W]]
    red = [[round(half, 4), 0.0], [L, 0.0], [L, W], [round(half, 4), W]]
    out["zones"] = {"blue": {"scoring": [blue], "source": []}, "red": {"scoring": [red], "source": []}}
    out["apriltags"] = {int(k): list(v) for k, v in sorted(tags.items())}
    return out


def dump_field(d: dict) -> str:
    text = yaml.safe_dump(d, sort_keys=False, default_flow_style=None)
    head = ("# Field geometry in WPILib coordinates: metres, origin at the blue alliance wall corner, x toward red.\n"
            "# Written by `frctrack new-season`. Check the zones: they start as each alliance's half of the field.\n")
    return head + text.replace("\nzones:", "\n# zones: edit to the game's scoring and loading areas (scoring attribution, field maps)\nzones:", 1)


def validate_field(d: dict) -> list[str]:
    """Things wrong or missing in a field description (empty when it looks usable)."""
    problems = []
    L, W = d.get("length_m"), d.get("width_m")
    if not L or not W or not 14.0 <= L <= 20.0 or not 6.0 <= W <= 10.0:
        problems.append(f"field size {L} x {W} m is not a plausible FRC field")
    tags = d.get("apriltags") or {}
    if len(tags) < 6:
        problems.append(f"only {len(tags)} AprilTags: the camera refit needs several tags in view")
    for k, p in tags.items():
        if len(p) != 7 or not -1.0 <= p[0] <= (L or 0) + 1.0 or not -1.0 <= p[1] <= (W or 0) + 1.0 or not 0.0 <= p[2] <= 3.0:
            problems.append(f"tag {k} pose {p} is outside the field or not [x, y, z, qw, qx, qy, qz]")
        elif abs(float(np.linalg.norm(p[3:7])) - 1.0) > 1e-3:
            problems.append(f"tag {k} orientation is not a unit quaternion")
    for a in ("blue", "red"):
        zone = (d.get("zones") or {}).get(a)
        if not zone or "scoring" not in zone or "source" not in zone:
            problems.append(f"zones.{a} needs both 'scoring' and 'source' (a list may be empty)")
    return problems


def _flow(v) -> str:
    return v if isinstance(v, str) else json.dumps(v)


def season_block(year: int, like: dict, field_rel: str, auto_s: float | None = None, teleop_s: float | None = None,
                 like_year: int | None = None) -> str:
    """The text of a season's entry in seasons.yaml, with the broadcast conventions of `like` (a season's raw entry)."""
    keys = ("has_alliance_bumpers", "has_bumper_numbers", "typical_resolution", "camera_style")
    lines = [f"{year}:"]
    if like_year:
        lines.append(f"  # written by `frctrack new-season`: broadcast conventions copied from {like_year}; check with `season-check`")
    lines += [f"  {k}: {_flow(like[k])}" for k in keys if k in like]
    lines.append("  use: [detect_pretrain, detect, track, ocr]")
    lines.append(f"  auto_s: {_flow(auto_s if auto_s is not None else like.get('auto_s', 15))}")
    lines.append(f"  teleop_s: {_flow(teleop_s if teleop_s is not None else like.get('teleop_s', 135))}")
    for k in ("overlay_timer_rois", "overlay_masks"):
        if k in like:
            lines.append(f"  {k}: {_flow(like[k])}")
    lines.append(f"  field: {field_rel}")
    return "\n".join(lines) + "\n"


def add_season(seasons_path: Path, year: int, block: str) -> None:
    """Put `block` in seasons.yaml, in place of the year's entry if it has one."""
    text = Path(seasons_path).read_text(encoding="utf-8")
    pattern = re.compile(rf"(?m)^{year}:[^\n]*\n(?:[ \t]+[^\n]*\n)*")
    if pattern.search(text):
        text = pattern.sub(lambda _: block, text, count=1)
    else:
        text = text.rstrip("\n") + "\n" + block
    Path(seasons_path).write_text(text, encoding="utf-8")


def new_season(config_dir: Path, year: int, layout: Path, like: int | None = None, game: str = "",
               length: float | None = None, width: float | None = None, auto_s: float | None = None,
               teleop_s: float | None = None, keypoints_like: int | None = None, force: bool = False) -> dict:
    """Write config/fields/<year>.yaml and the season's entry. `like` = the season whose broadcast conventions
    and keypoint classes to start from (default: the newest with a field). Returns what it did."""
    config_dir = Path(config_dir)
    seasons_path = config_dir / "seasons.yaml"
    raw = yaml.safe_load(seasons_path.read_text(encoding="utf-8")) or {}
    field_rel = f"fields/{year}.yaml"
    target = config_dir / field_rel
    if target.exists() and not force:
        raise FileExistsError(f"{target} exists (use --force to replace it)")
    tags, lay_len, lay_wid = read_layout(layout)
    length, width = length or lay_len, width or lay_wid
    if not length or not width:
        raise ValueError("the layout has no field size: give --length-m and --width-m")
    if like is None:
        like = max((int(y) for y, v in raw.items() if isinstance(v, dict) and v.get("field") and int(y) != year), default=None)
    if like is None or str(like) not in {str(k) for k in raw}:
        raise ValueError(f"no season {like} in seasons.yaml to copy the broadcast conventions from")
    like_raw = next(v for k, v in raw.items() if int(k) == like)
    source = f"WPILib {Path(layout).stem} AprilTag layout"
    d = field_dict(year, game or str(year), tags, length, width, source, keypoints_like if keypoints_like is not None else like)
    problems = validate_field(d)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dump_field(d), encoding="utf-8")
    add_season(seasons_path, year, season_block(year, like_raw, field_rel, auto_s, teleop_s, like))
    return {"field": str(target), "seasons": str(seasons_path), "like": like, "tags": len(tags), "problems": problems}
