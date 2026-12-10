"""More team numbers for the reader to learn from: paint a different number onto a real bumper crop.

The hand-verified crops cover only a few dozen robots, and a large reader memorises their numbers instead of
reading digits. Here the white number inside the coloured bumper band is found, removed, and a random one is
drawn in the same place, size and tilt, so the same real robots, blur and light carry thousands of numbers.
A repainted crop is kept only when a reader already trusted reads the new number (or all but one digit) and not
the old one, which drops the ones where the paint went wrong.

-> data/crops/renumbered/<match>/*.jpg and data/labels/ocr/renumbered/<match>.parquet
"""
from __future__ import annotations

import logging
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from frctrack.identity.inherit_labels import _edit, load_labels
from frctrack.identity.train_ocr import random_team

log = logging.getLogger(__name__)

Z = 6                                                     # work enlarged


def find_numbers(img: np.ndarray):
    """(mask of every white mark on the bumper, [(centre, width, height, angle) of each number]) at Z times the
    crop size, or None. A bumper often shows its number on two faces, and all of them must be replaced."""
    big = cv2.resize(img, None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    fabric = ((s > 90) & (v > 40) & ((h < 12) | (h > 160) | ((h > 95) & (h < 135)))).astype(np.uint8)
    band = cv2.morphologyEx(fabric, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7 * Z, 3 * Z)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(band)
    if n < 2:
        return None
    band = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    inside = cv2.erode(cv2.morphologyEx(band, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13 * Z, 5 * Z))),
                       np.ones((Z, Z), np.uint8))
    white_level = max(115, int(np.percentile(v[band > 0], 60)) + 30)
    white = ((v >= white_level) & (s < 140) & (inside > 0)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(white)
    band_h = max(1.0, band.sum() / max(1, (band.max(axis=0) > 0).sum()))
    marks = [i for i in range(1, n) if stats[i, 3] >= 0.15 * band_h and stats[i, 4] >= 2 * Z * Z]
    parts = [i for i in marks if 0.25 * band_h <= stats[i, 3] <= 1.1 * band_h and stats[i, 4] >= 4 * Z * Z
             and stats[i, 2] <= 5 * stats[i, 3]]
    if not parts:
        return None
    parts.sort(key=lambda i: stats[i, 0])
    groups: list[list[int]] = []
    for i in parts:
        for g in groups:
            j = g[-1]
            gap = stats[i, 0] - (stats[j, 0] + stats[j, 2])
            if gap <= 1.0 * stats[j, 3] and abs(cent[i][1] - cent[j][1]) <= 0.6 * stats[j, 3]:
                g.append(i)
                break
        else:
            groups.append([i])
    largest = max(stats[g, 4].sum() for g in groups)
    places = []
    for g in groups:
        if stats[g, 4].sum() < 0.3 * largest:
            continue
        (cx, cy), (w, hh), angle = cv2.minAreaRect(cv2.findNonZero(np.isin(lab, g).astype(np.uint8)))
        if w < hh:
            w, hh, angle = hh, w, angle - 90
        angle = (angle + 90) % 180 - 90
        if abs(angle) <= 25 and 4 * Z <= hh <= 0.8 * big.shape[0] and w >= 1.1 * hh:
            places.append(((cx, cy), w, hh, angle))
    if not places:
        return None
    return np.isin(lab, marks).astype(np.uint8), places


def renumber(img: np.ndarray, text: str, fonts: list, rng: random.Random) -> np.ndarray | None:
    """`img` with its number replaced by `text`, or None when no number is found."""
    from PIL import Image, ImageDraw

    found = find_numbers(img)
    if found is None:
        return None
    mask, places = found
    big = cv2.resize(img, None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC)
    ink = np.median(big[mask > 0], axis=0)
    hole = cv2.dilate(mask, np.ones((2 * Z + 1, 2 * Z + 1), np.uint8))
    small_hole = cv2.resize(hole, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    clean = cv2.inpaint(img, (small_hole > 0).astype(np.uint8), 3, cv2.INPAINT_TELEA)
    clean = cv2.resize(clean, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_CUBIC)
    font = rng.choice(fonts)
    widths = [font.getlength(c) for c in text]
    layer = Image.new("L", (int(sum(widths) + 4 * len(text)) + 20, 90), 0)
    pen, x = ImageDraw.Draw(layer), 10.0
    stroke = rng.choice([0, 1, 1, 2])
    for c, cw in zip(text, widths):
        pen.text((x, 45), c, fill=255, font=font, anchor="lm", stroke_width=stroke)
        x += cw + 4
    glyphs = np.asarray(layer)
    ys, xs = np.nonzero(glyphs > 100)
    glyphs = glyphs[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    canvas = np.zeros(big.shape[:2], np.uint8)
    for (cx, cy), w, h, angle in places:
        # same height as the old number; width follows the digit count, within the room the old one had
        natural = glyphs.shape[1] / glyphs.shape[0] * h
        new_w = int(np.clip(natural, 0.6 * w, 1.3 * w))
        a = cv2.resize(glyphs, (max(4, new_w), max(4, int(h * rng.uniform(0.9, 1.05)))), interpolation=cv2.INTER_AREA)
        pad = max(a.shape) + 4
        roomy = np.zeros((big.shape[0] + 2 * pad, big.shape[1] + 2 * pad), np.uint8)
        y0, x0 = int(cy) + pad - a.shape[0] // 2, int(cx) + pad - a.shape[1] // 2
        roomy[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
        M = cv2.getRotationMatrix2D((cx + pad, cy + pad), -angle, 1.0)
        turned = cv2.warpAffine(roomy, M, (roomy.shape[1], roomy.shape[0]))
        canvas = np.maximum(canvas, turned[pad:pad + big.shape[0], pad:pad + big.shape[1]])
    alpha = cv2.GaussianBlur(canvas.astype(np.float32) / 255.0, (0, 0), rng.uniform(0.3, 0.7) * Z)[..., None]
    out = clean.astype(np.float32) * (1 - alpha) + ink.astype(np.float32) * alpha
    out = cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    noise = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(1, 4), out.shape)
    return np.clip(out + noise, 0, 255).astype(np.uint8)


def accept(read: str, new: str, old: str) -> bool:
    return _edit(read, new) <= 1 and _edit(read, old) >= 2 and old not in read


def _attempts(job: tuple[int, str, int], tries: int = 5) -> list[tuple[int, int, int, bytes]]:
    from frctrack.identity.train_trocr import _fonts

    global _FONTS
    if "_FONTS" not in globals():
        _FONTS = _fonts()
    i, path, old = job
    cv2.setNumThreads(1)
    image = cv2.imread(path)
    rng = random.Random(i)
    out = []
    for _ in range(tries):
        new = random_team(rng)
        if str(old) in str(new) or str(new) in str(old):
            continue
        painted = renumber(image, str(new), _FONTS, rng)
        if painted is None:
            break
        out.append((i, new, old, cv2.imencode(".jpg", painted, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()))
    return out


def make(data: Path, checker: Path, skip: set[str], keep: int = 2, workers: int = 8) -> int:
    """Repaint the hand-verified crops of every match not in `skip`. `checker`: weights of the CRNN reader that
    has to agree. At most `keep` crops per original. Returns the number written."""
    import torch

    from frctrack.identity.ocr import OcrModel, band_crop, greedy_decode, preprocess

    labels = data / "labels" / "ocr"
    rows = load_labels(labels, "manual")
    rows = rows[~rows["match_key"].isin(skip) & (rows["team"].astype(int) > 0)].reset_index(drop=True)
    reader = OcrModel(checker)
    (labels / "renumbered").mkdir(parents=True, exist_ok=True)
    total = 0
    with Pool(workers) as pool:
        for match, group in rows.groupby("match_key"):
            jobs = [(int(i), str(data / r.crop_path), int(r.team)) for i, r in group.iterrows()]
            made = [m for part in pool.map(_attempts, jobs, chunksize=16) for m in part]
            reads: list[str] = []
            for s in range(0, len(made), 512):
                x = np.stack([preprocess(band_crop(cv2.imdecode(np.frombuffer(m[3], np.uint8), cv2.IMREAD_COLOR)))
                              for m in made[s:s + 512]])
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    reads += greedy_decode(reader.net(torch.from_numpy(x).cuda()).float())
            kept, per = [], {}
            folder = data / "crops" / "renumbered" / match
            folder.mkdir(parents=True, exist_ok=True)
            for (i, new, old, jpg), read in zip(made, reads):
                if per.get(i, 0) >= keep or not accept(read, str(new), str(old)):
                    continue
                per[i] = per.get(i, 0) + 1
                path = folder / f"{i:06d}_{per[i]}.jpg"
                path.write_bytes(jpg)
                kept.append({"crop_path": str(path.relative_to(data)), "team": new, "match_key": match,
                             "alliance_teams": rows["alliance_teams"][i], "source": "renumbered", "source_team": old})
            pd.DataFrame(kept).to_parquet(labels / "renumbered" / f"{match}.parquet", index=False)
            total += len(kept)
            log.info("%s: %d repainted crops from %d", match, len(kept), len(jobs))
    return total
