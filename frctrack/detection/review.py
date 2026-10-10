"""Reviewed labels: high-recall candidate boxes for a frame pool, review images that a person (or a vision
model) checks box by box, and the verdicts applied into a clean label round.

Batch layout (data/review/<batch>/):
  img/NNNN.jpg      review image: frame with numbered robot boxes, pixel rulers on the top/left margins
  items.json        frames and candidate boxes (box numbers as drawn)
  key.json          seeded errors (a removed, added or recoloured box in some images) to measure the reviewer
  verdicts/*.jsonl  one line per image: {"id", "bad", "loose", "recolor", "fix", "add", "missed", "skip"}
                    (fix: {box number: corrected xyxy}; add: [[colour, x1, y1, x2, y2]] robots without a box;
                    missed: [[x, y]] robots seen but not boxable)
Applying writes labels/detect/<round>/<match>/<frame>.txt with the image (loose boxes without a fix and robots
marked missed are greyed out, so they are not learned as background) in labels/detect/<round>_images/."""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np

from frctrack.detection.dataset import image_dir, label_dir, write_labels

RED, BLUE, BUMPER = 0, 1, 2
MARGIN = 28                       # ruler margin (px) on the top and left of review images
GREY = 114                        # YOLO letterbox grey: masked pixels
SEED_FRAC = 0.1


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _ioa(inner, outer) -> float:
    x1, y1, x2, y2 = max(inner[0], outer[0]), max(inner[1], outer[1]), min(inner[2], outer[2]), min(inner[3], outer[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def _nms(dets: list[tuple[int, float, np.ndarray]], iou: float) -> list[tuple[int, float, np.ndarray]]:
    out = []
    for d in sorted(dets, key=lambda d: -d[1]):
        if all(_iou(d[2], o[2]) < iou for o in out):
            out.append(d)
    return out


def candidates(model, image: np.ndarray, imgsz: int = 1280, conf: float = 0.1,
               tiles: int = 2, overlap: float = 0.25) -> list[tuple[int, float, np.ndarray]]:
    """Robot and bumper boxes [(cls, conf, xyxy)] from the full frame with test-time augmentation plus
    `tiles` x `tiles` overlapping zoomed tiles (small, far robots). Tile boxes cut by an inner tile edge are
    dropped; robots are merged across alliances (one box per robot), bumpers separately."""
    h, w = image.shape[:2]
    dets = []
    r = model.predict(image, imgsz=imgsz, conf=conf, augment=True, agnostic_nms=True, verbose=False)[0].boxes
    dets += [(int(c), float(s), b) for c, s, b in zip(r.cls.cpu().numpy(), r.conf.cpu().numpy(), r.xyxy.cpu().numpy())]
    if tiles > 1:
        tw, th = int(w / (tiles - (tiles - 1) * overlap)), int(h / (tiles - (tiles - 1) * overlap))
        xs = np.linspace(0, w - tw, tiles).astype(int)
        ys = np.linspace(0, h - th, tiles).astype(int)
        crops = [(x, y, image[y:y + th, x:x + tw]) for y in ys for x in xs]
        res = model.predict([c for _, _, c in crops], imgsz=imgsz, conf=conf, agnostic_nms=True, verbose=False)
        for (x0, y0, _), r in zip(crops, res):
            for c, s, b in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
                b = b + [x0, y0, x0, y0]
                cut = (b[0] < x0 + 3 and x0 > 0) or (b[1] < y0 + 3 and y0 > 0) or \
                      (b[2] > x0 + tw - 3 and x0 + tw < w) or (b[3] > y0 + th - 3 and y0 + th < h)
                if not cut:
                    dets.append((int(c), float(s), b))
    robots = _nms([d for d in dets if d[0] != BUMPER], 0.5)
    bumpers = _nms([d for d in dets if d[0] == BUMPER], 0.5)
    return robots + bumpers


def pick_pool(manifest, n: int, seed: int, year_weights: dict[int, float], exclude: set[str],
              only: set[str] | None = None, per_match: int = 3) -> list[tuple[str, int, str]]:
    """`n` frames [(match_key, frame_idx, path)], at most `per_match` from one match, drawn from the middle
    of each match video (in play), matches spread over seasons by `year_weights`."""
    rng = random.Random(seed)
    by_match: dict[str, list] = {}
    years: dict[str, int] = {}
    for r in manifest.query("SELECT f.match_key, f.frame_idx, f.path, m.year FROM frames f JOIN matches m "
                            "USING(match_key) ORDER BY f.match_key, f.frame_idx"):
        mk = r["match_key"]
        if (only is not None and mk not in only) or (only is None and mk in exclude):
            continue
        by_match.setdefault(mk, []).append((mk, r["frame_idx"], r["path"]))
        years[mk] = r["year"]
    if only is not None:
        year_weights = {y: 1.0 for y in set(years.values())}
    pool = []
    for y, wgt in year_weights.items():
        ms = [m for m in by_match if years[m] == y]
        rng.shuffle(ms)
        k = round(n * wgt / sum(year_weights.values()))
        got = []
        while ms and len(got) < k:
            for m in list(ms):
                fr = by_match[m]
                mid = fr[int(len(fr) * 0.15):int(len(fr) * 0.9)] or fr
                taken = {g[1] for g in got if g[0] == m}
                left = [f for f in mid if f[1] not in taken and all(abs(f[1] - t) > len(fr) // 20 for t in taken)]
                if len(taken) >= per_match or not left:
                    ms.remove(m)
                    continue
                got.append(rng.choice(left))
                if len(got) >= k:
                    break
        pool += got
    rng.shuffle(pool)
    return pool


def _tag(img, text, x, y, col):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    x, y = int(max(MARGIN, min(x, img.shape[1] - tw - 4))), int(max(MARGIN + th + 4, y))
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y), col, -1)
    cv2.putText(img, text, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def render(image: np.ndarray, robots: list[dict]) -> np.ndarray:
    """Frame with numbered robot boxes (red/blue by class) and pixel rulers in a top/left margin."""
    h, w = image.shape[:2]
    out = np.full((h + MARGIN, w + MARGIN, 3), 40, np.uint8)
    out[MARGIN:, MARGIN:] = image
    for x in range(0, w + 1, 80):
        big = x % 160 == 0
        cv2.line(out, (MARGIN + x, MARGIN - (10 if big else 5)), (MARGIN + x, MARGIN - 1), (230, 230, 230), 1)
        if big and 0 < x < w:
            cv2.putText(out, str(x), (MARGIN + x - 12, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1)
    for y in range(0, h + 1, 80):
        big = y % 160 == 0
        cv2.line(out, (MARGIN - (10 if big else 5), MARGIN + y), (MARGIN - 1, MARGIN + y), (230, 230, 230), 1)
        if big and 0 < y < h:
            cv2.putText(out, str(y), (0, MARGIN + y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (230, 230, 230), 1)
    for r in robots:
        x1, y1, x2, y2 = (np.array(r["xyxy"]) + MARGIN).astype(int)
        col = (40, 40, 235) if r["cls"] == RED else (235, 120, 20)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        _tag(out, str(r["n"]), x1, y1, col)
    return out


def make_batch(data: Path, name: str, frames: list[tuple[str, int, str]], model, seed: int = 0,
               seed_frac: float = SEED_FRAC, imgsz: int = 1280, extra_model=None) -> Path:
    """Candidates and review images for `frames` into data/review/<name>/ (see module docstring)."""
    from tqdm import tqdm

    root = data / "review" / name
    (root / "img").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    items, key = [], {}
    for i, (mk, idx, path) in enumerate(tqdm(frames, desc=f"review batch {name}", unit="frame")):
        img = cv2.imread(str(data / path))
        if img is None:
            continue
        dets = candidates(model, img, imgsz)
        robots = [{"cls": c, "conf": round(s, 3), "xyxy": [round(float(v), 1) for v in b]} for c, s, b in dets if c != BUMPER]
        bumpers = [{"conf": round(s, 3), "xyxy": [round(float(v), 1) for v in b]} for c, s, b in dets if c == BUMPER]
        if extra_model is not None:
            robots = add_other_candidates(extra_model, img, robots)
        robots.sort(key=lambda r: (r["xyxy"][0], r["xyxy"][1]))
        iid = len(items) + 1
        if rng.random() < seed_frac:
            sure = [r for r in robots if r["conf"] >= 0.6]
            kinds = ["add"] + (["remove", "recolor"] if sure else [])
            kind = rng.choice(kinds)
            if kind == "remove":
                r = rng.choice(sure)
                robots.remove(r)
                key[iid] = {"kind": "remove", "xyxy": r["xyxy"]}
            elif kind == "recolor":
                r = rng.choice(sure)
                r["cls"] = 1 - r["cls"]
                key[iid] = {"kind": "recolor", "xyxy": r["xyxy"]}
            else:
                h, w = img.shape[:2]
                bw = float(np.median([r["xyxy"][2] - r["xyxy"][0] for r in robots])) if robots else 80.0
                bh = float(np.median([r["xyxy"][3] - r["xyxy"][1] for r in robots])) if robots else 70.0
                for _ in range(50):
                    x, y = rng.uniform(0, w - bw), rng.uniform(h * 0.2, h * 0.85 - bh)
                    b = [x, y, x + bw, y + bh]
                    if all(_iou(b, r["xyxy"]) == 0 for r in robots):
                        robots.append({"cls": rng.choice([RED, BLUE]), "conf": 1.0, "xyxy": [round(v, 1) for v in b]})
                        key[iid] = {"kind": "add", "xyxy": b}
                        break
            robots.sort(key=lambda r: (r["xyxy"][0], r["xyxy"][1]))
        for n, r in enumerate(robots, 1):
            r["n"] = n
        cv2.imwrite(str(root / "img" / f"{iid:04d}.jpg"), render(img, robots), [cv2.IMWRITE_JPEG_QUALITY, 92])
        items.append({"id": iid, "match": mk, "frame": idx, "path": path, "size": [img.shape[1], img.shape[0]],
                      "robots": robots, "bumpers": bumpers})
    (root / "items.json").write_text(json.dumps(items))
    (root / "key.json").write_text(json.dumps(key))
    return root


def final_boxes(item: dict, v: dict) -> tuple[list[tuple[int, np.ndarray]], list[np.ndarray], dict]:
    """A verdict applied to an item's candidates: (robot boxes [(cls, xyxy)], regions to grey out
    (loose boxes without a fix, around missed points), counts)."""
    fix = {int(n): np.array(b, float) for n, b in (v.get("fix") or {}).items()}
    loose = set(v.get("loose", [])) - set(fix)
    drop = set(v.get("bad", [])) | loose
    flip = set(v.get("recolor", []))
    keep = [(1 - r["cls"] if r["n"] in flip else r["cls"], fix.get(r["n"], np.array(r["xyxy"], float)))
            for r in item["robots"] if r["n"] not in drop]
    keep += [(RED if str(a[0]).lower().startswith("r") else BLUE, np.array(a[1:5], float)) for a in v.get("add", [])]
    grey = [np.array(r["xyxy"], float) for r in item["robots"] if r["n"] in loose]
    sizes = [b[2:] - b[:2] for _, b in keep] or [np.array([90.0, 80.0])]
    half = np.median(sizes, axis=0) * 1.6 / 2
    grey += [np.array([x - half[0], y - half[1], x + half[0], y + half[1]]) for x, y in
             ((float(p[0]), float(p[1])) for p in v.get("missed", []))]
    counts = {"removed": len(drop), "recoloured": len(flip - drop), "fixed": len(set(fix) - drop),
              "added": len(v.get("add", []))}
    return keep, grey, counts


def match_boxes(a: list[tuple[int, np.ndarray]], b: list[tuple[int, np.ndarray]], iou: float = 0.5):
    """Greedy one-to-one matching by IoU: [(i, j, iou)], unmatched a, unmatched b."""
    pairs = sorted(((_iou(x[1], y[1]), i, j) for i, x in enumerate(a) for j, y in enumerate(b)), reverse=True)
    used_a, used_b, out = set(), set(), []
    for v, i, j in pairs:
        if v >= iou and i not in used_a and j not in used_b:
            out.append((i, j, v)); used_a.add(i); used_b.add(j)
    return out, [i for i in range(len(a)) if i not in used_a], [j for j in range(len(b)) if j not in used_b]


def compare(items: dict[int, dict], va: dict[int, dict], vb: dict[int, dict], agree_iou: float = 0.7) -> dict:
    """Agreement of two independent reviews of the same images (final boxes)."""
    st = {"images": 0, "agree": 0, "boxes_a": 0, "boxes_b": 0, "matched": 0, "same_class": 0, "ious": [],
          "missed_a": 0, "missed_b": 0, "per_image": {}}
    for iid in sorted(set(va) & set(vb)):
        if va[iid].get("skip") or vb[iid].get("skip"):
            st["per_image"][iid] = "skip"
            continue
        fa, ga, _ = final_boxes(items[iid], va[iid])
        fb, gb, _ = final_boxes(items[iid], vb[iid])
        m, ua, ub = match_boxes(fa, fb)
        same = sum(fa[i][0] == fb[j][0] for i, j, _ in m)
        ok = not ua and not ub and same == len(m) and all(v >= agree_iou for *_, v in m) and             len(va[iid].get("missed", [])) == len(vb[iid].get("missed", []))
        st["images"] += 1; st["agree"] += ok
        st["boxes_a"] += len(fa); st["boxes_b"] += len(fb); st["matched"] += len(m); st["same_class"] += same
        st["ious"] += [v for *_, v in m]
        st["missed_a"] += len(va[iid].get("missed", [])); st["missed_b"] += len(vb[iid].get("missed", []))
        st["per_image"][iid] = "agree" if ok else f"a{len(fa)} b{len(fb)} matched {len(m)} unmatched a{ua} b{ub}"
    ious = np.array(st.pop("ious")) if st["matched"] else np.zeros(1)
    st["iou_median"], st["iou_p10"] = float(np.median(ious)), float(np.percentile(ious, 10))
    return st


def colour_red_fraction(image: np.ndarray, xyxy, band: float = 0.4) -> float | None:
    """Red share of the saturated red/blue pixels in the lower `band` of a robot box (where bumpers are)."""
    from frctrack.detection.infer import bumper_red_fraction

    x1, y1, x2, y2 = (float(v) for v in xyxy)
    return bumper_red_fraction(image, np.array([x1, y2 - band * (y2 - y1), x2, y2]), min_px=30)


def load_verdicts(root: Path, sub: str = "verdicts") -> dict[int, dict]:
    out = {}
    for f in sorted((root / sub).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                v = json.loads(line)
                out[int(v["id"])] = v
    return out


def score_seeds(items: dict[int, dict], key: dict[int, dict], verdicts: dict[int, dict], radius: float = 60) -> dict:
    """How often the reviewer caught each kind of seeded error."""
    out: dict[str, list[int]] = {}
    for iid, k in key.items():
        v = verdicts.get(iid)
        if v is None:
            continue
        b = k["xyxy"]
        at = [r["n"] for r in items[iid]["robots"] if _iou(r["xyxy"], b) > 0.9]
        if k["kind"] == "remove":
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            hit = any(np.hypot(p[0] - cx, p[1] - cy) <= max(radius, (b[2] - b[0])) for p in v.get("missed", [])) or                 any(_iou(a[1:5], b) > 0.3 for a in v.get("add", []))
        elif k["kind"] == "recolor":
            hit = any(n in v.get("recolor", []) or n in v.get("bad", []) for n in at)
        else:
            hit = any(n in v.get("bad", []) for n in at)
        out.setdefault(k["kind"], []).append(int(hit) if not v.get("skip") else -1)
    return {kind: {"caught": sum(h == 1 for h in hs), "of": sum(h >= 0 for h in hs)} for kind, hs in out.items()}


def apply(data: Path, name: str, round_name: str, bumper_conf: float = 0.3) -> dict:
    """Verdicts -> labels + images of `round_name`. Seeded images are left out; robots marked missed and
    boxes marked loose are greyed out of the image (no box, not background)."""
    root = data / "review" / name
    items = {it["id"]: it for it in json.loads((root / "items.json").read_text())}
    key = {int(k): v for k, v in json.loads((root / "key.json").read_text()).items()}
    verdicts = load_verdicts(root)
    ex = root / "exclude_ids.txt"             # frames whose review is known to be unreliable: left out
    if ex.exists():
        for i in ex.read_text().split():
            verdicts.pop(int(i), None)
    stats = {"reviewed": len(verdicts), "written": 0, "skipped": 0, "boxes": 0, "removed": 0, "recoloured": 0,
             "fixed": 0, "added": 0, "greyed": 0, "seeds": score_seeds(items, key, verdicts), "colour_conflicts": []}
    for iid, v in verdicts.items():
        it = items.get(iid)
        if it is None or iid in key:
            continue
        if v.get("skip"):
            stats["skipped"] += 1
            continue
        img = cv2.imread(str(data / it["path"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        keep, grey, counts = final_boxes(it, v)
        for k, n in counts.items():
            stats[k] += n
        stats["greyed"] += len(grey)
        if grey:
            mask = np.zeros((h, w), bool)
            for b in grey:
                x1, y1, x2, y2 = np.clip(np.round(b), 0, [w, h, w, h]).astype(int)
                mask[y1:y2, x1:x2] = True
            for _, b in keep:                      # labelled robots stay visible
                x1, y1, x2, y2 = np.clip(np.round(b), 0, [w, h, w, h]).astype(int)
                mask[y1:y2, x1:x2] = False
            img[mask] = GREY
        for c, b in keep:                          # bumper pixels against the class: a second check on colour
            rf = colour_red_fraction(img, b)
            if rf is not None and ((c == RED and rf < 0.15) or (c == BLUE and rf > 0.85)):
                stats["colour_conflicts"].append([iid, [round(float(v)) for v in b], c, round(rf, 2)])
        bumpers = [np.array(b["xyxy"]) for b in it["bumpers"] if b["conf"] >= bumper_conf and
                   any(_ioa(np.array(b["xyxy"]), rb) >= 0.6 for _, rb in keep)]
        boxes = [(c, b) for c, b in keep] + [(BUMPER, b) for b in bumpers]
        yolo = [(c, (b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h)
                for c, b in ((c, np.clip(b, 0, [w, h, w, h])) for c, b in boxes)]
        stem = f"{int(it['frame']):06d}"
        write_labels(label_dir(data, round_name) / it["match"] / f"{stem}.txt", yolo)
        dst = image_dir(data, round_name) / it["match"] / f"{stem}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        stats["written"] += 1
        stats["boxes"] += len(keep)
    return stats


def audit_batch(data: Path, round_name: str, name: str, n: int, seed: int = 0) -> Path:
    """Review images of `n` random finished labels of a round (its own images, boxes as labelled), for an
    independent audit with the same instructions: any non-empty verdict is a residual label error."""
    from frctrack.detection.dataset import read_labels

    rng = random.Random(seed)
    labs = sorted(label_dir(data, round_name).glob("*/*.txt"))
    root = data / "review" / name
    (root / "img").mkdir(parents=True, exist_ok=True)
    items = []
    for f in rng.sample(labs, min(n, len(labs))):
        src = image_dir(data, round_name) / f.parent.name / f"{f.stem}.jpg"
        img = cv2.imread(str(src))
        if img is None:
            continue
        h, w = img.shape[:2]
        robots = [{"cls": c, "conf": 1.0, "xyxy": [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]}
                  for c, x, y, bw, bh in read_labels(f) if c != BUMPER]
        robots.sort(key=lambda r: (r["xyxy"][0], r["xyxy"][1]))
        for k, r in enumerate(robots, 1):
            r["n"] = k
        iid = len(items) + 1
        cv2.imwrite(str(root / "img" / f"{iid:04d}.jpg"), render(img, robots), [cv2.IMWRITE_JPEG_QUALITY, 92])
        items.append({"id": iid, "match": f.parent.name, "frame": int(f.stem), "path": src.relative_to(data).as_posix(), "size": [w, h],
                      "robots": robots, "bumpers": []})
    (root / "items.json").write_text(json.dumps(items))
    (root / "key.json").write_text("{}")
    return root


def audit_errors(verdicts: dict[int, dict]) -> dict:
    """Residual errors found by an audit: images with any finding, and boxes wrong / robots without a box."""
    flagged = [i for i, v in verdicts.items() if not v.get("skip") and (v.get("bad") or v.get("loose") or
               v.get("recolor") or v.get("add") or v.get("missed"))]
    return {"images": len(verdicts), "flagged": len(flagged), "flagged_ids": sorted(flagged),
            "wrong_boxes": sum(len(set(v.get("bad", [])) | set(v.get("loose", [])) | set(v.get("recolor", [])))
                               for v in verdicts.values()),
            "unboxed_robots": sum(len(v.get("add", [])) + len(v.get("missed", [])) for v in verdicts.values())}


def apply_double(data: Path, name: str, round_name: str, subs: tuple[str, str], match_iou: float = 0.5) -> dict:
    """Test labels from two independent reviews: a robot is ground truth where both reviewers boxed it (same
    colour, IoU >= `match_iou`; the two boxes are averaged). Boxes only one reviewer drew and positions either
    reviewer could see but not box are greyed out of the test image, so a detector is neither rewarded nor
    penalised there. Frames either reviewer skipped are left out."""
    root = data / "review" / name
    items = {it["id"]: it for it in json.loads((root / "items.json").read_text())}
    va, vb = (load_verdicts(root, s) for s in subs)
    st = compare(items, va, vb)
    st.pop("per_image", None)
    st.update(written=0, gt_boxes=0, ignored=0, skipped=0)
    for iid in sorted(set(va) & set(vb)):
        if va[iid].get("skip") or vb[iid].get("skip"):
            st["skipped"] += 1
            continue
        it = items[iid]
        w, h = it["size"]
        fa, ga, _ = final_boxes(it, va[iid])
        fb, gb, _ = final_boxes(it, vb[iid])
        pairs, ua, ub = match_boxes(fa, fb, match_iou)
        gt = [(fa[i][0], np.clip((fa[i][1] + fb[j][1]) / 2, 0, [w, h, w, h])) for i, j, _ in pairs if fa[i][0] == fb[j][0]]
        ign = [fa[i][1] for i in ua] + [fb[j][1] for j in ub] + [fa[i][1] for i, j, _ in pairs if fa[i][0] != fb[j][0]]
        ign += [g for g in ga + gb]
        img = cv2.imread(str(data / it["path"]))
        if ign:
            mask = np.zeros((h, w), bool)
            for b in ign:
                x1, y1, x2, y2 = np.clip(np.round(b), 0, [w, h, w, h]).astype(int)
                mask[y1:y2, x1:x2] = True
            for _, b in gt:
                x1, y1, x2, y2 = np.clip(np.round(b), 0, [w, h, w, h]).astype(int)
                mask[y1:y2, x1:x2] = False
            img[mask] = GREY
        yolo = [(c, (b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h) for c, b in gt]
        stem = f"{int(it['frame']):06d}"
        write_labels(label_dir(data, round_name) / it["match"] / f"{stem}.txt", yolo)
        dst = image_dir(data, round_name) / it["match"] / f"{stem}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        st["written"] += 1; st["gt_boxes"] += len(gt); st["ignored"] += len(ign)
    return st


def disagreement_pool(manifest, data: Path, main, other, exclude: set[str], n_pool: int, n_pick: int, seed: int = 0,
                      other_conf: float = 0.7, main_conf: float = 0.3, per_match: int = 4,
                      batch: int = 8) -> list[tuple[str, int, str]]:
    """Frames where `other` (a YOLO model) confidently sees a robot that `main` has no box on: the main
    model's blind spots. `n_pool` random in-play frames of non-excluded matches are scanned; the `n_pick`
    frames with the most unmatched robots are returned [(match_key, frame_idx, path)]."""
    from tqdm import tqdm

    pool = pick_pool(manifest, n_pool, seed, {y: 1.0 for y in (2022, 2023, 2024, 2025, 2026)}, exclude, per_match=per_match)
    scored = []
    for i in tqdm(range(0, len(pool), batch), desc="scan for blind spots", unit="batch"):
        chunk = pool[i:i + batch]
        ims = [cv2.imread(str(data / p)) for _, _, p in chunk]
        keep = [(c, im) for c, im in zip(chunk, ims) if im is not None]
        if not keep:
            continue
        rm = main.predict([im for _, im in keep], imgsz=1280, conf=main_conf, agnostic_nms=True, verbose=False)
        ro = other.predict([im for _, im in keep], imgsz=1280, conf=other_conf, agnostic_nms=True, verbose=False)
        for (c, _), a, b in zip(keep, rm, ro):
            A = [x for x, k in zip(a.boxes.xyxy.cpu().numpy(), a.boxes.cls.cpu().numpy()) if int(k) != BUMPER]
            miss = sum(all(_iou(x, y) < 0.3 for y in A) for x, k in zip(b.boxes.xyxy.cpu().numpy(), b.boxes.cls.cpu().numpy())
                       if int(k) != BUMPER)
            if miss:
                scored.append((miss, c))
    scored.sort(key=lambda t: -t[0])
    return [c for _, c in scored[:n_pick]]


def add_other_candidates(model, image: np.ndarray, robots: list[dict], conf: float = 0.5, imgsz: int = 1280) -> list[dict]:
    """Robot boxes of `model` (conf >= `conf`) that overlap no existing candidate: appended (reviewer fixes the fit)."""
    r = model.predict(image, imgsz=imgsz, conf=conf, agnostic_nms=True, verbose=False)[0].boxes
    out = list(robots)
    for k, s, b in zip(r.cls.cpu().numpy(), r.conf.cpu().numpy(), r.xyxy.cpu().numpy()):
        if int(k) != BUMPER and all(_iou(b, x["xyxy"]) < 0.3 for x in out):
            out.append({"cls": int(k), "conf": round(float(s), 3), "xyxy": [round(float(v), 1) for v in b]})
    return out


def eval_recall(model, data: Path, round_name: str, confs=(0.3, 0.5), iou: float = 0.3, imgsz: int = 1280) -> dict:
    """Robot recall / precision of a YOLO `model` on a reviewed round (its images carry greyed-out disputed
    robots), IoU-tolerant so tighter or looser box conventions are not penalised: {conf: {recall, precision}}."""
    labs = sorted(label_dir(data, round_name).glob("*/*.txt"))
    ims, gts = [], []
    for f in labs:
        im = cv2.imread(str(image_dir(data, round_name) / f.parent.name / f"{f.stem}.jpg"))
        if im is None:
            continue
        h, w = im.shape[:2]
        from frctrack.detection.dataset import read_labels

        gts.append([np.array([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
                    for c, x, y, bw, bh in read_labels(f) if c != BUMPER])
        ims.append(im)
    preds = []
    for i in range(0, len(ims), 6):
        for r in model.predict(ims[i:i + 6], imgsz=imgsz, conf=min(confs), agnostic_nms=True, verbose=False):
            preds.append([(float(s), b) for k, s, b in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                                           r.boxes.xyxy.cpu().numpy()) if int(k) != BUMPER])
    out = {}
    for cth in confs:
        tp = fp = fn = 0
        for dets, gt in zip(preds, gts):
            hs = [b for s, b in dets if s >= cth]
            used = set()
            for g in gt:
                best = max(((_iou(g, h), j) for j, h in enumerate(hs) if j not in used), default=(0.0, -1))
                if best[0] >= iou:
                    tp += 1; used.add(best[1])
                else:
                    fn += 1
            fp += len(hs) - len(used)
        out[str(cth)] = {"recall": tp / max(1, tp + fn), "precision": tp / max(1, tp + fp), "tp": tp, "fn": fn, "fp": fp}
    return out


def augment_round(data: Path, round_name: str, model, conf: float = 0.5, imgsz: int = 1280, batch: int = 8) -> dict:
    """Mined rounds only label robots the tracker followed; robots in picture-in-picture insets would be learned as
    background. Add the detector's confident robot boxes that overlap no existing robot label (IoU < 0.3)."""
    from frctrack.detection.dataset import read_labels

    labs = sorted(label_dir(data, round_name).glob("*/*.txt"))
    added = 0
    for i in range(0, len(labs), batch):
        chunk = labs[i:i + batch]
        ims = [cv2.imread(str(image_dir(data, round_name) / f.parent.name / f"{f.stem}.jpg")) for f in chunk]
        keep = [(f, im) for f, im in zip(chunk, ims) if im is not None]
        if not keep:
            continue
        res = model.predict([im for _, im in keep], imgsz=imgsz, conf=conf, agnostic_nms=True, verbose=False)
        for (f, im), r in zip(keep, res):
            h, w = im.shape[:2]
            lab = read_labels(f)
            have = [np.array([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
                    for c, x, y, bw, bh in lab if c != BUMPER]
            new = []
            for k, b in zip(r.boxes.cls.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
                if int(k) == BUMPER or any(_iou(b, g) >= 0.3 for g in have):
                    continue
                new.append((int(k), (b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, (b[2] - b[0]) / w, (b[3] - b[1]) / h))
                have.append(b)
            if new:
                write_labels(f, lab + new)
                added += len(new)
    return {"round": round_name, "frames": len(labs), "added_robots": added}
