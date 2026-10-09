"""Tracked matches in brAIn's 3D replay viewer (brAIn/scripts/build_replay_viewer.py, replay format of
brAIn/frcsim2/replay.py).

A run becomes one replay: the static field, one body per track slot (3 red + 3 blue robots, present for
the whole match once seen), robot positions resampled to `hz`, per-frame labels (team number, "?" while
undecided) and states (seen / predicted while the robot is not detected / not yet seen), the match
clock phases and The Blue Alliance's final score. Field: 2025 uses brAIn's CAD-fitted REEFSCAPE
primitives; other seasons are boxes from our field config (walls, obstacles, zones, AprilTag
structures), an approximation.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from frctrack.calibration.field import Field

RED, BLUE = [0.86, 0.2, 0.2, 1.0], [0.2, 0.42, 0.95, 1.0]
SEEN, PREDICTED, UNSEEN = 1, 2, 0


def _b64(a, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(np.asarray(a), dtype=dtype).tobytes()).decode()


def _box(name, c, half, rgba, yaw=0.0) -> dict:
    q = Rotation.from_euler("z", yaw).as_quat()            # x, y, z, w
    return dict(kind="box", size=[round(float(v), 4) for v in half], pos=[round(float(v), 4) for v in c],
                quat=[round(float(q[3]), 6), round(float(q[0]), 6), round(float(q[1]), 6), round(float(q[2]), 6)],
                rgba=rgba, name=name)


def _brain_2025(brain: Path) -> dict | None:
    """brAIn's CAD-fitted REEFSCAPE primitives (coarse collision set + exact REEF pipes), packed."""
    d = brain / "frcsim2" / "fields" / "data"
    try:
        prims = json.loads((d / "reefscape2025_welded_coarse.json").read_text())["primitives"]
        pipes = json.loads((d / "reefscape2025_welded_semantics.json").read_text())["pipes"]
    except (OSError, KeyError, ValueError):
        return None
    mats = ["hdpe", "steel", "polycarb", "net", "wood"]

    def mat(part: str) -> int:
        return mats.index("steel" if part.startswith("GE-25301") else "net" if part.startswith("GE-25228")
                          else "polycarb" if part.startswith("FE-") else "hdpe")

    bx = [p for p in prims if p["type"] == "box"]
    cp = [p for p in prims if p["type"] == "capsule"] + [dict(p, part="GE-25301") for p in pipes if p.get("type", "capsule") == "capsule"]
    q = Rotation.from_matrix(np.array([p["R"] for p in bx], float)).as_quat()[:, [3, 0, 1, 2]]
    return dict(mats=mats, nbox=len(bx), ncap=len(cp),
                box_c=_b64(np.round(np.array([p["c"] for p in bx]) * 1000), np.int16),
                box_q=_b64(np.round(q * 32767), np.int16),
                box_h=_b64(np.maximum(np.round(np.array([p["h"] for p in bx]) * 1000), 1), np.int16),
                box_m=_b64([mat(p["part"]) for p in bx], np.int8), box_r=_b64([0] * len(bx), np.int16),
                cap_a=_b64(np.round(np.array([p["a"] for p in cp]) * 1000), np.int16),
                cap_b=_b64(np.round(np.array([p["b"] for p in cp]) * 1000), np.int16),
                cap_r=_b64(np.maximum(np.round(np.array([p["r"] for p in cp]) * 1000), 1), np.int16),
                cap_m=_b64([mat(p.get("part", "")) for p in cp], np.int8))


def _config_field(field: Field) -> list[dict]:
    """Approximate field from the config: walls, obstacles (as their footprint, 1.2 m high), alliance
    zone floor tints, and a block behind each pair of AprilTags at the walls (towers, stations)."""
    L, W = field.length, field.width
    g = [_box("wall_y0", [L / 2, -0.03, 0.25], [L / 2, 0.03, 0.25], [0.75, 0.8, 0.88, 0.35]),
         _box("wall_yW", [L / 2, W + 0.03, 0.25], [L / 2, 0.03, 0.25], [0.75, 0.8, 0.88, 0.35]),
         _box("wall_x0", [-0.03, W / 2, 0.5], [0.03, W / 2, 0.5], [0.3, 0.45, 0.85, 0.5]),
         _box("wall_xL", [L + 0.03, W / 2, 0.5], [0.03, W / 2, 0.5], [0.85, 0.3, 0.3, 0.5])]
    for name, poly in field.obstacles.items():
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        col = RED if "red" in name else BLUE if "blue" in name else [0.6, 0.62, 0.66, 1.0]
        g.append(_box(name, [*(lo + hi) / 2, 0.6], [*(hi - lo) / 2, 0.6], [*col[:3], 0.85]))
    for alliance, kinds in field.zones.items():
        col = RED if alliance == "red" else BLUE
        for kind, polys in kinds.items():
            for i, poly in enumerate(polys):
                lo, hi = np.asarray(poly).min(axis=0), np.asarray(poly).max(axis=0)
                g.append(_box(f"{alliance}_{kind}{i}", [*(lo + hi) / 2, 0.002], [*(hi - lo) / 2, 0.002],
                              [*col[:3], 0.12 if kind == "scoring" else 0.07]))
    wall_tags = [(i, p) for i, p in field.apriltags.items() if p[0] < 0.3 or p[0] > L - 0.3]
    for i, p in wall_tags:
        if any(j < i and abs(q[1] - p[1]) < 0.6 and abs(q[0] - p[0]) < 0.3 for j, q in wall_tags):
            continue                                       # one block per tag pair
        x = 0.15 if p[0] < L / 2 else L - 0.15
        g.append(_box(f"tags{i}", [x, p[1] - 0.2 if p[1] > W / 2 else p[1] + 0.2, 0.55], [0.15, 0.45, 0.55],
                      [0.45, 0.47, 0.52, 1.0]))
    return g


def _robot_body(i: int, alliance: str) -> dict:
    col = RED if alliance == "red" else BLUE
    dark = [0.18, 0.19, 0.22, 1.0]
    geoms = [_box("chassis", [0, 0, 0.12], [0.36, 0.36, 0.06], dark),
             _box("mast", [0, 0, 0.5], [0.1, 0.1, 0.32], [0.55, 0.57, 0.62, 1.0])]
    for k, (cx, cy, hx, hy) in enumerate([(0.4, 0, 0.04, 0.44), (-0.4, 0, 0.04, 0.44), (0, 0.4, 0.44, 0.04), (0, -0.4, 0.44, 0.04)]):
        geoms.append(_box(f"bumper{k}", [cx, cy, 0.08], [hx, hy, 0.065], col))
    return dict(name=f"r{i}", root=f"r{i}", geoms=geoms)


def build_replay(tracks: pd.DataFrame, meta: dict, field: Field, brain: Path | None, hz: float = 10.0,
                 match: dict | None = None) -> dict:
    t_all = tracks["match_time_s"].to_numpy(float)
    t = np.arange(max(0.0, np.nanmin(t_all)), np.nanmax(t_all) + 1e-9, 1.0 / hz)
    frames = np.sort(tracks["frame"].unique())
    ft = tracks.drop_duplicates("frame").set_index("frame")["match_time_s"].reindex(frames).to_numpy(float)
    rows = np.clip(np.searchsorted(ft, t), 0, len(frames) - 1)
    pick = frames[rows]
    by = tracks.set_index(["frame", "track_id"])
    F, B = len(t), 6
    pos = np.zeros((F, B, 3))
    state = np.zeros((F, B), np.int8)
    labels: list[list] = [[] for _ in range(B)]
    alliances = ["red"] * 3 + ["blue"] * 3
    last = np.full((B, 2), np.nan)
    for k in range(B):
        sub = by.xs(k, level="track_id").reindex(pick)
        xy = sub[["x_m", "y_m"]].to_numpy(float)
        alliances[k] = str(sub["alliance"].dropna().iloc[0]) if sub["alliance"].notna().any() else alliances[k]
        cur = None
        for f in range(F):
            if np.isfinite(xy[f]).all():
                last[k] = xy[f]
                state[f, k] = PREDICTED if bool(sub["is_coasting"].iloc[f]) else SEEN
            pos[f, k, :2] = last[k] if np.isfinite(last[k]).all() else [-5.0, -5.0]
            team = sub["team"].iloc[f]
            lab = str(int(team)) if pd.notna(team) else "?"
            if state[f, k] == UNSEEN:
                lab = ""
            if lab != cur:
                labels[k].append([f, lab])
                cur = lab
    # Robots first seen later keep their first position before it (hidden by state).
    for k in range(B):
        seen = np.where(state[:, k] != UNSEEN)[0]
        if len(seen):
            pos[:seen[0], k] = pos[seen[0], k]
    quat = np.zeros((F, B, 4))
    quat[..., 0] = 1.0
    sched = meta["schedule"]
    robots = [dict(name=f"r{k}", team=0 if alliances[k] == "blue" else 1, spec="") for k in range(B)]
    for team_idx, al in ((0, "blue"), (1, "red")):
        mine = [r for r in robots if r["team"] == team_idx]
        for r, tm in zip(mine, sched[al]):
            r["spec"] = str(tm)             # roster line in the viewer (schedule order, not slot identity)
    packed = _brain_2025(brain) if (brain is not None and field.year == 2025) else None
    static = dict(L=field.length, W=field.width, field=packed, mj_field=[] if packed else _config_field(field),
                  bodies=[_robot_body(k, alliances[k]) for k in range(B)], pieces=[], robots=robots, materials={},
                  geometry="cad (brAIn, 2025 REEFSCAPE)" if packed else "approximate boxes from frctrack's field config")
    clk = meta.get("clock") or {}
    auto_s = float(clk.get("auto_s", 15.0))
    tele0 = float(clk.get("teleop_start_s", auto_s)) - float(clk.get("auto_start_s", 0.0))
    tele_s = float(clk.get("teleop_s", 135.0))
    phases = [[auto_s, "Auto"], [max(auto_s, tele0), "Auto scoring"], [max(auto_s, tele0) + tele_s, "Teleop"],
              [1e9, "Final scoring"]]
    out = dict(title=f"{meta['match_key']} (tracked from video)",
               notes=("Robot positions tracked by frctrack from the match video (calibrated broadcast camera). "
                      "Labels are team numbers read from bumpers ('?' = not yet identified). Translucent robots "
                      "are predicted positions while the robot is not detected. Robot orientation is not tracked."),
               setup=(f"Real match tracked from video · Blue {', '.join(map(str, sched['blue']))} · "
                      f"Red {', '.join(map(str, sched['red']))}" + (" · score: final (TBA)" if match else "")),
               dt=1.0 / hz, frames=F, static=static, t=[round(float(v), 3) for v in t],
               body_pos=_b64(np.round(pos * 1000), np.int16), body_quat=_b64(np.round(quat * 32767), np.int16),
               nbody=B, body_state=_b64(state, np.int8), labels=labels)
    sb = (match or {}).get("score_breakdown") or {}
    al = (match or {}).get("alliances") or {}
    if al:
        def row(a):
            b = sb.get(a) or {}
            first = lambda *ks: next((b[k] for k in ks if k in b), 0)  # noqa: E731  (keys differ by season)
            return [al[a].get("score", 0), b.get("rp", 0), first("totalAutoPoints", "autoPoints"),
                    first("totalTeleopPoints", "teleopPoints"), b.get("foulPoints", 0)]
        out["scores"] = [[row("blue"), row("red")]] * F
        out["layout"] = dict(rows=[["Final score", "total"], ["RP", "rp"], ["Auto (final)", "auto"],
                                   ["Teleop (final)", "teleop"], ["Foul points", "fouls"]],
                             phases=phases, cams=["reef"] if packed else [],
                             field_note=static["geometry"])
        out["fouls"] = []
    return out


def write_viewer(replays: list[Path], out_html: Path, brain: Path) -> Path:
    """Run brAIn's viewer builder on replay JSON files (one self-contained HTML)."""
    script = brain / "scripts" / "build_replay_viewer.py"
    # UTF-8 mode: the builder writes with the platform default encoding (cp1252 on Windows).
    r = subprocess.run([sys.executable, str(script), str(out_html), *map(str, replays)], capture_output=True,
                       text=True, env={**os.environ, "PYTHONUTF8": "1"})
    if r.returncode:
        raise RuntimeError(f"brAIn viewer builder failed: {r.stderr.strip()[-400:]}")
    html = out_html.read_text(encoding="utf-8")
    if not html.lstrip().lower().startswith("<meta charset"):
        out_html.write_text('<meta charset="utf-8">\n' + html, encoding="utf-8")
    return out_html
