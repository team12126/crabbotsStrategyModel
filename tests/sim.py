"""Synthetic matches for testing tracking, identity, interactions and roles without trained models.

Six robots move on a 16.5 x 8.1 m field (WPILib frame) with scripted behaviours: cycling between
zones, pursuing opponents, same-alliance collisions/crossings, idling. Detections are produced by
projecting true positions through a broadcast-like camera, with pixel noise, misses and occlusion
windows; OCR reads carry configurable error and unreadable rates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from frctrack.calibration.camera import Camera, FloorMap
from frctrack.detection.infer import Detection

L, W = 16.541, 8.069
FPS = 30
ROBOT_SEP = 0.85        # bumper-to-bumper centre distance: robots cannot overlap


def broadcast_camera() -> Camera:
    import cv2

    pos, target = np.array([8.27, -9.0, 6.0]), np.array([8.27, 4.0, 0.0])
    fwd = (target - pos) / np.linalg.norm(target - pos)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    R = np.vstack([right, np.cross(fwd, right), fwd])
    return Camera(1000.0, 640.0, 360.0, cv2.Rodrigues(R)[0].ravel(), -R @ pos)


@dataclass
class Robot:
    rid: int
    alliance: str
    team: int
    embedding: np.ndarray


@dataclass
class Scenario:
    robots: list[Robot]
    pos: np.ndarray                 # (T, 6, 2) true positions
    occluded: np.ndarray            # (T, 6) bool
    fps: float = FPS
    contacts: list[tuple[int, int, int]] = field(default_factory=list)   # (frame, robot a, robot b)

    @property
    def n_frames(self) -> int:
        return self.pos.shape[0]


def _waypoint_path(rng, start, waypoints, n, speed) -> np.ndarray:
    """Constant-speed piecewise-linear path through waypoints, padded with the last point."""
    pts = [np.asarray(start, float)]
    for w in waypoints:
        a, b = pts[-1], np.asarray(w, float)
        steps = max(1, int(np.linalg.norm(b - a) / (speed / FPS)))
        pts += [a + (b - a) * (k / steps) for k in range(1, steps + 1)]
        pts += [b] * rng.integers(0, FPS)                                  # pause
    pts = np.array(pts[:n])
    if len(pts) < n:
        pts = np.vstack([pts, np.repeat(pts[-1:], n - len(pts), axis=0)])
    return pts


def make_scenario(seed: int, seconds: float = 40.0, n_collisions: int = 3, occlusion_rate: float = 0.5) -> Scenario:
    rng = np.random.default_rng(seed)
    n = int(seconds * FPS)
    teams = rng.choice(np.arange(1, 11000), 6, replace=False)
    robots = [Robot(i, "red" if i < 3 else "blue", int(teams[i]), _unit(rng.normal(size=32))) for i in range(6)]
    pos = np.zeros((n, 6, 2))
    for r in robots:
        start = (L - 1.0 if r.alliance == "red" else 1.0, 1.5 + 2.5 * (r.rid % 3))
        wps = [(rng.uniform(1, L - 1), rng.uniform(0.7, W - 0.7)) for _ in range(int(seconds / 4))]
        pos[:, r.rid] = _waypoint_path(rng, start, wps, n, rng.uniform(1.5, 3.5))
    contacts = []
    # Same-alliance collisions/crossings: pull pairs together, hold, separate (possibly crossing).
    for _ in range(n_collisions):
        alliance = rng.integers(2)
        a, b = rng.choice(np.arange(3) + 3 * alliance, 2, replace=False)
        f0 = int(rng.integers(3 * FPS, n - 8 * FPS))
        meet = (pos[f0, a] + pos[f0, b]) / 2
        cross = rng.random() < 0.5
        for k in range(int(2.0 * FPS)):                       # approach over 2 s
            w = (k + 1) / (2.0 * FPS)
            pos[f0 + k, a] = (1 - w) * pos[f0, a] + w * (meet + [-ROBOT_SEP / 2, 0])
            pos[f0 + k, b] = (1 - w) * pos[f0, b] + w * (meet + [ROBOT_SEP / 2, 0])
        hold = int(rng.uniform(0.5, 1.5) * FPS)
        for k in range(hold):                                 # pushing contact
            pos[f0 + 2 * FPS + k, a] = meet + [-ROBOT_SEP / 2, 0] + rng.normal(0, 0.03, 2)
            pos[f0 + 2 * FPS + k, b] = meet + [ROBOT_SEP / 2, 0] + rng.normal(0, 0.03, 2)
        f1 = f0 + 2 * FPS + hold
        da, db = (np.array([1.0, 0.3]), np.array([-1.0, -0.3])) if cross else (np.array([-1.0, 0.3]), np.array([1.0, -0.3]))
        for k in range(n - f1):                               # separate (crossing swaps sides)
            s = min(k / FPS * 2.0, 3.0)
            pos[f1 + k, a] = np.clip(meet + [-ROBOT_SEP / 2, 0] + da * s, [0.5, 0.5], [L - 0.5, W - 0.5])
            pos[f1 + k, b] = np.clip(meet + [ROBOT_SEP / 2, 0] + db * s, [0.5, 0.5], [L - 0.5, W - 0.5])
        contacts.append((f0 + 2 * FPS, int(a), int(b)))
    _separate(pos)
    occluded = np.zeros((n, 6), bool)
    for r in range(6):
        if rng.random() < occlusion_rate:
            f0 = int(rng.integers(2 * FPS, n - 6 * FPS))
            occluded[f0:f0 + int(rng.uniform(2, 5) * FPS), r] = True
    return Scenario(robots, pos, occluded, FPS, contacts)


def _separate(pos: np.ndarray, iters: int = 6, max_speed: float = 5.0, pull: float = 0.15) -> None:
    """Make the paths physical, in place: robots cannot overlap (centres >= ROBOT_SEP apart) and move
    continuously. Each frame starts from the previous separated positions plus the intended motion,
    is pulled back towards the intended path, pushed apart, and speed-limited, so robots that meet
    slide around each other instead of teleporting."""
    raw = pos.copy()
    step = max_speed / FPS
    for t in range(len(pos)):
        cur = raw[t].copy() if t == 0 else pos[t - 1] + (raw[t] - raw[t - 1])
        if t:
            cur += pull * (raw[t] - cur)
        for _ in range(iters):
            d = cur[:, None, :] - cur[None, :, :]
            dist = np.linalg.norm(d, axis=-1) + np.eye(len(cur)) * 1e9
            push = np.clip(ROBOT_SEP - dist, 0, None) / 2
            u = d / np.maximum(dist, 1e-6)[..., None]
            cur += (u * push[..., None]).sum(axis=1)
            np.clip(cur, [0.5, 0.5], [L - 0.5, W - 0.5], out=cur)
        if t:
            mv = cur - pos[t - 1]
            n = np.linalg.norm(mv, axis=1, keepdims=True)
            cur = pos[t - 1] + mv * np.minimum(1.0, step / np.maximum(n, 1e-9))
        pos[t] = cur


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.abs(v)
    return v / np.linalg.norm(v)


def detections(sc: Scenario, f: int, fm: FloorMap, rng, miss_rate: float = 0.05, px_noise: float = 2.0,
               emb_noise: float = 0.15) -> list[tuple[Detection, int]]:
    """Detections at frame f, each with the id of the robot that produced it (ground truth)."""
    out = []
    for r in sc.robots:
        if sc.occluded[f, r.rid] or rng.random() < miss_rate:
            continue
        u, v = fm.to_pixel(sc.pos[f, r.rid][None])[0] + rng.normal(0, px_noise, 2)
        half = 25.0
        box = np.array([u - half, v - 2 * half, u + half, v])
        emb = _unit(r.embedding + rng.normal(0, emb_noise, r.embedding.shape))
        out.append((Detection(box, float(rng.uniform(0.55, 0.95)), r.alliance, 1.0, None, emb), r.rid))
    return out


def ocr_read(team_index: int, n: int, rng, error_rate: float = 0.2, unreadable_rate: float = 0.3):
    """(probabilities over the alliance's n teams, quality). Errors are confident wrong reads."""
    if rng.random() < unreadable_rate:
        return np.full(n, 1.0 / n), float(rng.uniform(0.0, 0.3))
    k = team_index if rng.random() >= error_rate else int(rng.choice([j for j in range(n) if j != team_index]))
    conf = rng.uniform(0.6, 0.95)
    p = np.full(n, (1 - conf) / (n - 1))
    p[k] = conf
    return p, float(rng.uniform(0.5, 1.0))
