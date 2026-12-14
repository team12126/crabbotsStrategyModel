"""Bringing a new game into the tracker.

What the tracker needs to know about a game is in two files: the field description
(`config/fields/<year>.yaml`: size, floor landmarks, AprilTag poses, zones) and the season's entry in
`config/seasons.yaml` (match timing, and where the broadcast puts its clock and banners). Robots, the
detector, the bumper reader and the identity solver do not depend on the game.

`new_season` writes both. The tag poses and the field size come from the WPILib AprilTag layout json that
every game ships; the broadcast conventions are copied from the season it is most like. Big structures that carry
AprilTags on all sides (a reef, a hub) are found from the tag poses alone and become obstacles and landmarks, so
there is no field drawing to read. Zones start as each alliance's half of the field: edit them to the game's
scoring and loading areas for scoring attribution.
"""
from __future__ import annotations

import json
import math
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


def _facing(q: list[float]) -> np.ndarray | None:
    """The horizontal unit vector a tag looks along (its x axis rotated by the quaternion), None if it faces up or down."""
    w, x, y, z = q
    v = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    h = float(np.hypot(v[0], v[1]))
    return None if h < 0.5 else v[:2] / h


def structures_from_tags(tags: dict[int, list[float]], near: float = 2.2, same_angle: float = math.radians(8),
                         same_offset: float = 0.12) -> list[np.ndarray]:
    """Footprints (corner points in order) of the structures that have AprilTags on every side, from the tag poses.

    Tags less than `near` m apart belong to one structure. Tags looking the same way along one line are one wall.
    A structure is kept when its walls turn all the way round (so it is closed), meet in a convex outline, and there are
    at least three of them. Flat walls with tags on one side only (a driver station, a loading station) give nothing.
    Checked against the hand-made outlines of 2025 (the reef) and 2026 (the hub): same corners to within a millimetre."""
    items = [(p[:2], n) for p in tags.values() if (n := _facing(p[3:7])) is not None]
    items = [(np.array(pos), n) for pos, n in items]
    left, clusters = list(range(len(items))), []
    while left:
        grp, k = [left.pop()], 0
        while k < len(grp):
            close = [j for j in left if np.linalg.norm(items[j][0] - items[grp[k]][0]) < near]
            for j in close:
                left.remove(j)
                grp.append(j)
            k += 1
        clusters.append(grp)
    found = []
    for grp in clusters:
        faces: list[list] = []                                   # [angle, offset along the normal, members]
        for j in grp:
            pos, n = items[j]
            a, d = math.atan2(n[1], n[0]), float(n @ pos)
            for f in faces:
                if abs((a - f[0] + math.pi) % (2 * math.pi) - math.pi) < same_angle and abs(d - f[1]) < same_offset:
                    f[2].append(j)
                    break
            else:
                faces.append([a, d, [j]])
        if len(faces) < 3:
            continue
        faces.sort(key=lambda f: f[0])
        m = len(faces)
        if max((faces[(k + 1) % m][0] - faces[k][0]) % (2 * math.pi) for k in range(m)) >= math.pi - 1e-6:
            continue                                             # the walls do not turn all the way round: not closed
        normals = np.array([[math.cos(f[0]), math.sin(f[0])] for f in faces])
        offsets = np.array([f[1] for f in faces])
        corners = []
        for k in range(m):
            pair = np.array([normals[k], normals[(k + 1) % m]])
            if abs(np.linalg.det(pair)) < 1e-3:
                break
            corners.append(np.linalg.solve(pair, [offsets[k], offsets[(k + 1) % m]]))
        else:
            c = np.array(corners)
            if not ((c @ normals.T) > offsets + 0.05).any():     # every corner behind every wall: convex and enclosed
                found.append(c)
    return found


def _structure_names(structures: list[np.ndarray], length: float) -> list[tuple[str, np.ndarray]]:
    """`structure_blue1`, `structure_red1`, ...: the side by which half of the field the centre is on, numbered by y."""
    out, count = [], {"blue": 0, "red": 0}
    for c in sorted(structures, key=lambda c: (float(c[:, 0].mean() > length / 2), float(c[:, 1].mean()))):
        side = "red" if float(c[:, 0].mean()) > length / 2 else "blue"
        count[side] += 1
        start = min(range(len(c)), key=lambda k: (round(float(c[k, 1]), 2), float(c[k, 0])))
        out.append((f"structure_{side}{count[side]}", np.roll(c, -start, axis=0)))
    return out


def field_dict(year: int, game: str, tags: dict[int, list[float]], length: float, width: float, source: str,
               keypoints_like: int | None = None, structures: list[np.ndarray] | None = None) -> dict:
    """A field description with what every game has: the corners and the ends of the centre line as landmarks,
    each structure found from the tags as an obstacle (its corners also landmarks), and each alliance's half as its
    scoring zone (blue at small x)."""
    L, W = round(float(length), 4), round(float(width), 4)
    half = L / 2
    out: dict = {"game": game, "source": source}
    if keypoints_like:
        out["keypoints_like"] = int(keypoints_like)
    out["length_m"], out["width_m"] = L, W
    out["landmarks"] = {"corner_x0_y0": [0.0, 0.0], "corner_xL_y0": [L, 0.0], "corner_xL_yW": [L, W],
                        "corner_x0_yW": [0.0, W], "center_y0": [round(half, 4), 0.0], "center_yW": [round(half, 4), W]}
    out["obstacles"] = {}
    for name, c in _structure_names(structures or [], L):
        out["obstacles"][name] = [[round(float(x), 4), round(float(y), 4)] for x, y in c]
        for k, (x, y) in enumerate(c, 1):
            out["landmarks"][f"{name}_v{k}"] = [round(float(x), 4), round(float(y), 4)]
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
    d = field_dict(year, game or str(year), tags, length, width, source, keypoints_like if keypoints_like is not None else like,
                   structures_from_tags(tags))
    problems = validate_field(d)
    notes = []
    if not d["obstacles"]:
        notes.append("no structure with AprilTags on every side was found: add the field's big structures to "
                     "`obstacles` and their corners to `landmarks` by hand (the camera model finds them best)")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dump_field(d), encoding="utf-8")
    add_season(seasons_path, year, season_block(year, like_raw, field_rel, auto_s, teleop_s, like))
    return {"field": str(target), "seasons": str(seasons_path), "like": like, "tags": len(tags), "structures": len(d["obstacles"]),
            "problems": problems, "notes": notes}
