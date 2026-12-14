"""Field keypoints for automatic calibration.

A YOLO detector finds named field points (AprilTag centres and the field config's landmarks, of both
supported seasons): every point is its own class, labelled as a small box centred on it (a pose head with
82 keypoints spread over the frame did not learn to localise them). A camera is then fitted to the
predicted points as to hand-marked ones. Training labels come for free from events that are already calibrated: every frame of their videos
that registers to the event's reference gets all keypoints projected (tags only when they face the camera),
inside the reference's view region.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import yaml

from frctrack.calibration.camera import Camera, fit_camera, plausible
from frctrack.calibration.field import Field
from frctrack.calibration.reference import FrameCalibration, ReferenceCalibrator, load_references
from frctrack.ingest.video import VideoReader

log = logging.getLogger(__name__)


def season_points(field: Field) -> dict[str, np.ndarray]:
    """Named 3D points of a season: landmarks (floor) and AprilTag centres."""
    pts = {k: np.array([v[0], v[1], 0.0]) for k, v in field.landmarks.items()}
    pts.update({f"tag{i}": np.array(p[:3], float) for i, p in field.apriltags.items()})
    return pts


def keypoint_names(fields: dict[int, Field]) -> list[str]:
    """Union over seasons, as "<year>:<name>" (the model's keypoint order)."""
    return [f"{y}:{n}" for y in sorted(fields) for n in sorted(season_points(fields[y]))]


def _tag_normal(pose) -> np.ndarray:
    w, x, y, z = pose[3:7]
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])   # R @ [1, 0, 0]


def frame_keypoints(calib: FrameCalibration, field: Field, size: tuple[int, int]) -> dict[str, tuple[float, float]]:
    """Visible keypoints of one registered frame: name -> pixel."""
    pts = season_points(field)
    names = list(pts)
    px = calib.floor.point_to_pixel(np.array([pts[n] for n in names]))
    ok = calib.usable(px) & (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] < size[0]) & (px[:, 1] < size[1])
    cam = calib.ref.camera.position()
    out = {}
    for n, p, k in zip(names, px, ok):
        if not k:
            continue
        if n.startswith("tag"):
            pose = field.apriltags[int(n[3:])]
            if float(_tag_normal(pose) @ (cam - np.array(pose[:3]))) <= 0.2 * np.linalg.norm(cam - np.array(pose[:3])):
                continue                                  # faces away or nearly edge-on
        out[n] = (float(p[0]), float(p[1]))
    return out


BOX = 0.02          # keypoint box side, fraction of the image width


def build_dataset(data: Path, out: Path, events: dict[str, tuple[Path, Field, list]], names: list[str],
                  val_events: set[str], every_s: float = 2.0, cal_cfg=None) -> Path:
    """YOLO detection dataset: one class per keypoint name, a BOX-sized box centred on each visible point."""
    index = {n: i for i, n in enumerate(names)}
    n_img = {"train": 0, "val": 0}
    for ev, (video, field, masks) in events.items():
        refs = load_references(data, ev)
        if not refs:
            continue
        split = "val" if ev in val_events else "train"
        cal = ReferenceCalibrator(refs, cal_cfg, masks)
        for f in VideoReader(video, process_fps=1.0 / every_s):
            c = cal.update(f.image, True)
            if not c.valid:
                continue
            h, w = f.image.shape[:2]
            kp = frame_keypoints(c, field, (w, h))
            if len(kp) < 6:
                continue
            bw, bh = BOX, BOX * w / h
            stem = f"{ev}_{int(f.t_s * 10):06d}"
            img = out / "images" / split / f"{stem}.jpg"
            img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img), f.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            lab = out / "labels" / split / f"{stem}.txt"
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text("".join(f"{index[f'{field.year}:{n}']} {u / w:.6f} {v / h:.6f} {bw:.6f} {bh:.6f}\n"
                                   for n, (u, v) in kp.items()))
            n_img[split] += 1
        log.info("%s: %s", ev, n_img)
    yml = out / "data.yaml"
    yml.write_text(yaml.safe_dump({"path": str(out), "train": "images/train", "val": "images/val",
                                   "names": dict(enumerate(names))}))
    return yml


def predict(model, images: list[np.ndarray], names: list[str], year: int,
            min_conf: float = 0.5) -> dict[str, np.ndarray]:
    """Median pixel of each of `year`'s keypoints over images (the most confident box per keypoint class)."""
    return predict_levels(model, images, names, year, (min_conf,))[0]


BORROWABLE = ("corner_", "center_")        # floor points that are the same place in every game: the field's corners
                                            # and the ends of its centre line


def predict_levels(model, images: list[np.ndarray], names: list[str], year: int,
                   levels: tuple[float, ...], like: int | None = None,
                   borrow: frozenset[str] = frozenset()) -> list[dict[str, np.ndarray]]:
    """`predict` at several confidence thresholds from one pass of the model.
    Class names come from the model itself when it has them (seasons may have been added since training).
    A season the model was not trained on (`like` = a season it was) takes that season's classes for the
    corner and centre-line points named in `borrow`, and nothing else: tags and game elements differ."""
    if getattr(model, "names", None):
        names = [model.names[i] for i in range(len(model.names))]
    per = []
    for r in model.predict(images, verbose=False, conf=min(levels), imgsz=1280):
        best: dict[int, tuple[float, np.ndarray]] = {}
        for c, s, b in zip(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
            if c not in best or s > best[c][0]:
                best[c] = (float(s), (b[:2] + b[2:]) / 2)
        per.append(best)
    out = []
    for level in levels:
        acc: dict[str, list] = {}
        for best in per:
            for c, (s, p) in best.items():
                y, _, name = names[c].partition(":")
                own = int(y) == year
                lent = like is not None and int(y) == like and name in borrow and name.startswith(BORROWABLE)
                if (own or lent) and s >= level:
                    acc.setdefault(name, []).append(p)
        out.append({n: np.median(np.array(v), axis=0) for n, v in acc.items() if len(v) >= max(1, len(images) // 3)})
    return out


def main_view_bottom(image: np.ndarray, lowest_point: float, min_frac: float = 0.55,
                     rows: tuple[int, int] | None = None) -> float | None:
    """Row where the main camera view ends in a composite broadcast frame, read from the panel seam below it
    (a step across most of the width). Searched between the lowest field point and 70% of the height, or in
    `rows` (first, last). None without one."""
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
    h = g.shape[0]
    step = np.r_[0.0, 0.0, (np.abs(g[2:] - g[:-2]) > 18).mean(axis=1)]   # share of columns stepping at each row
    lo, hi = rows if rows else (int(max(lowest_point + 4, 0.58 * h)), int(0.70 * h))
    if hi <= lo:
        return None
    y = lo + int(np.argmax(step[lo:hi + 1]))
    if step[y] < min_frac:
        return None
    first = max(lo, y - 30)                          # panels split by a border strip: the view ends at its top
    above = step[first:max(first, y - 17)]
    if len(above) and above.max() >= 0.8 * step[y]:
        y = first + int(np.argmax(above))
    return float(y)


def continuity_across(image: np.ndarray, row: int, band: int = 6) -> float:
    """How far the picture carries on across `row`: the correlation, over the columns, of the vertical edges
    (poles, panels, people) in the rows just above it with those just below. Close to 0 where two pictures of
    different cameras meet; high where one camera's view goes on (a wall's foot, a field line)."""
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if row - band - 2 < 0 or row + band + 2 > g.shape[0]:
        return 0.0
    gx = np.abs(g[:, 2:] - g[:, :-2])
    a, b = gx[row - band - 2:row - 2].mean(axis=0), gx[row + 2:row + band + 2].mean(axis=0)
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-6 else 0.0


CONTINUES = 0.4       # continuity_across at or above this: the picture goes on past the row


def score_bar_top(image: np.ndarray, lowest_point: float) -> float | None:
    """Row where the broadcast's score banner starts, when the frame ends in one: a dark, plain banner (the
    match name) over the bar with the scores, 4-8% of the height apart, each a step across the whole width.
    Where there is one, the main camera view runs down to it unless a panel of another camera comes first,
    and an edge higher up (the foot of the near wall) is not where the view ends. None without a banner."""
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
    h, w = g.shape
    step = np.r_[0.0, 0.0, (np.abs(g[2:] - g[:-2]) > 18).mean(axis=1)]
    lo, hi = int(0.80 * h), int(0.88 * h)
    bar = lo + int(np.argmax(step[lo:hi + 1]))                          # top of the bar with the scores
    if step[bar] < 0.65:
        return None
    lo, hi = int(bar - 0.08 * h), int(bar - 0.04 * h)
    top = lo + int(np.argmax(step[lo:hi + 1]))                          # top of the banner above it
    if step[top] < 0.5 or top < lowest_point + 4:
        return None
    inner = g[top + 6:bar - 4, int(0.25 * w):int(0.75 * w)]             # the banner is dark and plain
    if inner.size == 0 or np.median(np.abs(np.diff(inner, axis=0))) >= 4 or np.median(inner) >= 110:
        return None
    return float(top)


def twins(known: dict[str, np.ndarray], length: float, width: float) -> dict[str, str]:
    """name -> the point it becomes when the field is turned by 180 degrees (itself without a counterpart)."""
    names = list(known)
    X = np.array([known[n] for n in names])
    out = {}
    for n in names:
        x, y, z = known[n]
        d = np.linalg.norm(X - [length - x, width - y, z], axis=1)
        out[n] = names[int(d.argmin())] if d.min() < 0.15 else n
    return out


def main_camera(cam: Camera, field: Field) -> bool:
    """The broadcast's main camera stands beside a long side of the field, near its middle. A fit that puts it
    elsewhere has matched points wrongly, however small its residual."""
    x, y, z = cam.position()
    return abs(x - field.length / 2) <= 5.0 and abs(y - field.width / 2) <= 35.0 and 1.8 <= z <= 14.0 and plausible(cam)


def consensus_fit(points: dict[str, np.ndarray], field: Field, size: tuple[int, int], centre: tuple[float, float],
                  iters: int = 600, seed: int = 0) -> tuple[Camera, float, dict[str, np.ndarray]] | None:
    """Camera that most predicted points agree on, (camera, rms px, agreeing points), or None.

    Predicted points can be wrong, and the field looks the same turned by 180 degrees except for its colours,
    so a point is sometimes named as its twin at the other end. Many four-point cameras are tried; a point
    agrees with one if it, or its twin, lands where the prediction is. The best are refitted on what agrees."""
    known = season_points(field)
    names = [n for n in points if n in known]
    if len(names) < 6:
        return None
    tw = twins(known, field.length, field.width)
    cands = {n: [n] if tw[n] == n else [n, tw[n]] for n in names}
    px = np.array([points[n] for n in names], float)
    X = np.array([known[n] for n in names], float)
    flat = [(i, c) for i, n in enumerate(names) for c in cands[n]]
    flat_X = np.array([known[c] for _, c in flat])
    flat_px = np.array([px[i] for i, _ in flat])
    w = size[0]

    def agreeing(cam: Camera, tol: float) -> tuple[dict[str, np.ndarray], float]:
        depth = (cv2.Rodrigues(cam.rvec)[0] @ flat_X.T + cam.tvec.reshape(3, 1))[2]
        dist = np.linalg.norm(cam.project(flat_X) - flat_px, axis=1)
        got, err, used = {}, [], set()
        for k in np.argsort(dist):
            i, c = flat[k]
            if dist[k] >= tol or depth[k] <= 0 or i in used or c in got:   # one name per point, one point per name
                continue
            used.add(i)
            got[c] = px[i]
            err.append(dist[k])
        return got, float(np.mean(err)) if err else 0.0

    rng = np.random.default_rng(seed)
    pool = []
    for _ in range(iters):
        pick = rng.choice(len(names), 4, replace=False)
        Xs = X[pick].copy()
        for k, i in enumerate(pick):                        # now and then take a point for its twin
            if len(cands[names[i]]) > 1 and rng.random() < 0.15:
                Xs[k] = known[cands[names[i]][1]]
        for g in (0.45, 0.65, 0.9, 1.3, 1.9, 2.8):          # focal length in picture widths
            K = np.array([[g * w, 0, centre[0]], [0, g * w, centre[1]], [0, 0, 1.0]])
            try:
                ok, rvec, tvec = cv2.solvePnP(Xs, px[pick], K, None, flags=cv2.SOLVEPNP_SQPNP)
            except cv2.error:
                continue
            if not ok:
                continue
            cam = Camera(g * w, centre[0], centre[1], rvec.ravel(), tvec.ravel())
            if not main_camera(cam, field):
                continue
            got, err = agreeing(cam, 0.012 * w)
            if len(got) >= 5:
                pool.append((len(got), -err, len(pool), got, g))
    pool.sort(reverse=True, key=lambda p: p[:3])
    best, tried = None, set()
    for _, _, _, got, g in pool:
        if len(tried) >= 5:
            break
        if tuple(sorted(got)) in tried:
            continue
        tried.add(tuple(sorted(got)))
        cur = got
        for free in (False, True):              # refit on what agrees, take in what agrees now, refit
            try:
                cam, rms = fit_camera({k: v.tolist() for k, v in cur.items()}, known, {}, centre, width_px=float(w),
                                      fit_centre=free and len(cur) >= 8, f_guesses=(g, g * 1.35))
            except ValueError:
                break
            cur = agreeing(cam, 0.007 * w)[0]
            if len(cur) < 5:
                break
            if main_camera(cam, field) and (best is None or (len(cur), -rms) > (len(best[2]), -best[1])):
                best = (cam, rms, cur)
    return best


def paint_score(image: np.ndarray, cam: Camera, field: Field) -> float:
    """How much better the floor's paint fits the camera this way round than turned by 180 degrees (>0: this way
    round; 0: nothing to judge by)."""
    if not field.blue_floor:
        return 0.0
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((hue < 8) | (hue > 170)) & (sat > 110) & (val > 60)
    blue = (hue > 98) & (hue < 132) & (sat > 110) & (val > 50)

    def shares(poly: np.ndarray):
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        pts = np.array([(x, y, 0.0) for x in np.linspace(lo[0], hi[0], 24) for y in np.linspace(lo[1], hi[1], 24)])
        p = cam.project(pts)
        ok = (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
        if ok.sum() < 30:
            return None
        q = p[ok].astype(int)
        return float(red[q[:, 1], q[:, 0]].mean()), float(blue[q[:, 1], q[:, 0]].mean())

    scores = []
    for poly in field.blue_floor:
        here, there = shares(poly), shares(np.array([field.length, field.width]) - poly)
        if here and there:
            scores.append((here[1] - here[0]) + (there[0] - there[1]))
    return float(np.mean(scores)) if scores else 0.0


def fit_from_keypoints(points: dict[str, np.ndarray], field: Field, size: tuple[int, int],
                       image: np.ndarray | None = None):
    """Camera from predicted keypoints. Returns (camera, rms px, region polygon, the points it used under the
    names it gave them) or None. `image` (a frame of the broadcast) lets the main view's bottom edge be read
    from its panel seam and the two ends of the field be told apart by their paint."""
    if len(points) < 6:
        return None
    w, h = size
    # The principal point is the view's centre. A composite layout puts inset views below the main camera view:
    # there it ends at the panel seam, or (no visible seam, no keypoint in the lower 30%) just below the lowest
    # keypoint. Which applies is not certain, so each is tried and the one most points agree on is kept.
    # With a score banner at the bottom of the frame the main view runs down to it (the banner is another
    # picture, whole-frame is wrong) unless a panel of another camera comes first, seen as an unmistakable edge.
    low = float(max(p[1] for p in points.values()))
    bar = score_bar_top(image, low) if image is not None else None
    if bar:
        seam = main_view_bottom(image, low, min_frac=0.9, rows=(int(low) + 4, int(bar - 0.03 * h)))
        bottoms = [seam or bar]
    else:
        seam = main_view_bottom(image, low) if image is not None else None
        bottoms = [seam] if seam else []
        bottoms.append(float(h))
        if not seam and low <= 0.7 * h:
            guess = float(min(h, low + 0.05 * h))
            if image is None or continuity_across(image, int(guess)) < CONTINUES:   # not where one view goes on
                bottoms.append(guess)
    best = None
    for bottom in bottoms:
        got = consensus_fit(points, field, size, (w / 2, bottom / 2))
        if got and (best is None or (len(got[2]), -got[1]) > (len(best[0][2]), -best[0][1])):
            best = (got, bottom)
    if best is None:
        return None
    (cam, rms, used), bottom = best

    # Which end is which: the paint if it says, else the way most points were named.
    tw = twins(season_points(field), field.length, field.width)
    colour = paint_score(image, cam, field) if image is not None else 0.0
    renamed = sum(k not in points or not np.allclose(points[k], v) for k, v in used.items())
    if colour < -0.1 or (abs(colour) <= 0.1 and renamed > len(used) / 2):
        flipped = {tw[k]: v for k, v in used.items()}
        try:
            cam, rms = fit_camera({k: v.tolist() for k, v in flipped.items()}, season_points(field), {},
                                  (w / 2, bottom / 2), width_px=float(w))
        except ValueError:
            return None
        used = flipped
    region = [[0, 0], [w, 0], [w, bottom], [0, bottom]]
    return (cam, rms, region, used) if main_camera(cam, field) else None


def calibrate_video(model, reader: VideoReader, t: float, names: list[str], field: Field):
    """Set up the camera of a fixed-camera broadcast. Points are predicted on frames around `t` (and, if too
    few of them agree, around other times, when other robots hide other things), from the surest predictions
    down. Returns (fit_from_keypoints' result, the frame it was fitted on, that frame's time) or None."""
    best = None
    for at in (t, t - 35.0, t + 45.0):
        at = min(max(at, 8.0), reader.duration_s - 8.1)
        images = [reader.frame_at(max(0.0, at + dt)).image for dt in np.linspace(-8, 8, 9)]
        frame = reader.frame_at(at).image
        size = (frame.shape[1], frame.shape[0])
        for points in predict_levels(model, images, names, field.year, (0.5, 0.2, 0.05), field.keypoints_like,
                                     frozenset(field.landmarks)):
            fit = fit_from_keypoints(points, field, size, frame)
            if fit and (best is None or (len(fit[3]), -fit[1]) > (len(best[0][3]), -best[0][1])):
                best = (fit, frame, at)
            if best and len(best[0][3]) >= 10:
                return best
        if best and len(best[0][3]) >= 8:
            break
    return best


def steady_view(reader: VideoReader, t: float, samples: int = 24) -> bool:
    """Whether the broadcast holds one view around `t`: at least half of the frames sampled there look like the most
    typical of them (the bottom third, where graphics sit, left out). A broadcast that moves or switches cameras
    shares next to nothing from one moment to the next."""
    first = max(0.0, min(t - 45.0, reader.duration_s - 140.0))
    last = max(first, min(first + 135.0, reader.duration_s - 1.0))
    pictures = []
    for at in np.linspace(first, last, samples):
        grey = cv2.cvtColor(reader.frame_at(float(at)).image, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(grey, (96, 54), interpolation=cv2.INTER_AREA)[:36].astype(float)
        small -= small.mean()
        pictures.append(small.ravel() / (np.linalg.norm(small) + 1e-9))
    alike = np.array(pictures) @ np.array(pictures).T
    typical = alike[np.argmax(np.median(alike, axis=1))]
    return bool(np.mean(typical > 0.5) >= 0.5)
