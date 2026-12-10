"""Fine-tune a pretrained scene-text reader (TrOCR) on bumper crops.

Training mixes hand-verified crops (data/labels/ocr/manual), further confirmed crops (extra/), crops with no
readable number (unreadable/, team 0 -> the model answers UNREADABLE) and synthetic bumpers. Validation is by
match: whole matches are held out of training.
"""
from __future__ import annotations

import json
import logging
import math
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from frctrack.identity.inherit_labels import load_labels
from frctrack.identity.train_ocr import random_team
from frctrack.identity.trocr import UNREADABLE, TrOcrReader, encode, normalise, pixels, shifted

log = logging.getLogger(__name__)

BASE = "microsoft/trocr-base-str"       # downloaded once into data/.cache/huggingface (weights only)
VAL_MATCHES = ("2025bcvi_qm61", "2026isde2_qm13", "2026paca_qm30")
FONT_FILES = ("arialbd.ttf", "ariblk.ttf", "bahnschrift.ttf", "calibrib.ttf", "consolab.ttf", "courbd.ttf",
              "framd.ttf", "impact.ttf", "segoeuib.ttf", "tahomabd.ttf", "trebucbd.ttf", "verdanab.ttf",
              "DejaVuSans-Bold.ttf")
WORDS = ("ROBOTICS", "TEAM", "FIRST", "TITANS", "CYBER", "BOTS", "TECH", "KNIGHTS", "STEM", "NASA", "FUSION")


def _fonts() -> list:
    from PIL import ImageFont

    out = []
    for name in FONT_FILES:
        try:
            out.append(ImageFont.truetype(name, 64))
        except OSError:
            pass
    return out or [ImageFont.load_default(64)]


def synth(rng: random.Random, fonts: list) -> tuple[np.ndarray, str]:
    """A bumper crop as the pipeline cuts it (robot above, carpet below, tilted, a few pixels tall) and its
    label. Numbers vary in font, width, spacing (some are split in two, as on bumpers with a corner) and
    colour; some crops carry only words or nothing at all and are labelled UNREADABLE."""
    from PIL import Image, ImageDraw

    noise = np.random.default_rng(rng.randrange(1 << 30))
    red = rng.random() < 0.5
    fabric = ((rng.randint(130, 225), rng.randint(15, 70), rng.randint(25, 80)) if red else
              (rng.randint(10, 60), rng.randint(45, 125), rng.randint(125, 220)))          # RGB
    kind = rng.random()
    team = random_team(rng)
    label = str(team)
    if kind < 0.12:
        label, text = UNREADABLE, ""
    elif kind < 0.18:
        label, text = UNREADABLE, rng.choice(WORDS)
    else:
        text = label
    font = rng.choice(fonts)
    ink = (255, 255, 255) if rng.random() < 0.9 else rng.choice([(15, 15, 15), (235, 215, 60), (200, 200, 205)])
    groups = [text]
    if text.isdigit() and len(text) >= 3 and rng.random() < 0.15:
        k = rng.randint(1, len(text) - 1)
        groups = [text[:k], text[k:]]
    spacing = rng.randint(-2, 8)
    gap = rng.randint(30, 90)
    width = sum(sum(font.getlength(c) + spacing for c in g) for g in groups) + gap * (len(groups) - 1)
    layer = Image.new("L", (int(width) + 40, 100), 0)
    pen, x = ImageDraw.Draw(layer), 20.0
    stroke = rng.choice([0, 0, 1, 2])
    for g in groups:
        for c in g:
            pen.text((x, 50), c, fill=255, font=font, anchor="lm", stroke_width=stroke)
            x += font.getlength(c) + spacing
        x += gap
    squeeze = rng.uniform(0.6, 1.35)
    layer = layer.resize((max(8, int(layer.width * squeeze)), 100))
    h, margin = 110, rng.randint(5, 90)
    w = layer.width + 2 * margin
    band = np.clip(np.array(fabric, np.float32) * rng.uniform(0.7, 1.15) + noise.normal(0, 7, (h, w, 3)), 0, 255)
    alpha = np.zeros((h, w), np.float32)
    top = rng.randint(2, 10)
    alpha[top:top + 100, margin:margin + layer.width] = np.asarray(layer, np.float32)[:h - top] / 255.0
    band = (band * (1 - alpha[..., None]) + np.array(ink, np.float32) * alpha[..., None]).astype(np.uint8)
    # Robot parts above the bumper, grey carpet below.
    above, below = rng.randint(10, 120), rng.randint(5, 45)
    parts = noise.integers(15, 215, (above // 10 + 1, w // 14 + 1, 3)).astype(np.uint8)
    parts = cv2.resize(parts, (w, above), interpolation=rng.choice([cv2.INTER_NEAREST, cv2.INTER_LINEAR]))
    grey = rng.randint(80, 150)
    carpet = np.clip(noise.normal(grey, 6, (below, w, 3)), 0, 255).astype(np.uint8)
    img = np.vstack([parts, band, carpet])
    H, W = img.shape[:2]
    for _ in range(rng.choice([0, 0, 0, 1, 2, 4])):                       # game pieces, mostly beside the number
        cv2.circle(img, (rng.randrange(W), rng.choice([rng.randrange(above), rng.randrange(H - below, H)])),
                   rng.randint(10, 26), (235, 220, 40), -1, cv2.LINE_AA)
    j = lambda m: rng.uniform(-m, m)  # noqa: E731
    shear, lean = j(0.35) * h, j(0.16) * W
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = np.float32([[shear + j(18), j(12) - lean / 2], [W + shear + j(18), j(12) + lean / 2],
                      [W + j(18), H + j(12) + lean / 2], [j(18), H + j(12) - lean / 2]])
    dst -= dst.min(axis=0)
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, np.float32(dst)),
                              (int(dst[:, 0].max()), int(dst[:, 1].max())), borderMode=cv2.BORDER_REPLICATE)
    tall = rng.randint(16, 56)
    img = cv2.resize(img, (max(12, int(img.shape[1] * tall / img.shape[0])), tall), interpolation=cv2.INTER_AREA)
    return _degrade(img[..., ::-1].copy(), rng), label


def _degrade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() < 0.35:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.1))
    if rng.random() < 0.15:                                               # motion blur
        k = rng.choice([3, 5])
        img = cv2.filter2D(img, -1, np.full((1, k), 1.0 / k, np.float32))
    if rng.random() < 0.5:
        _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 90)])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """A real crop as it might have been cut or filmed: shifted box, tilt, other light, fewer pixels."""
    h, w = img.shape[:2]
    pad_x, pad_y = int(0.08 * w) + 1, int(0.12 * h) + 1
    img = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    x0, y0 = rng.randint(0, 2 * pad_x), rng.randint(0, 2 * pad_y)
    x1, y1 = img.shape[1] - rng.randint(0, 2 * pad_x), img.shape[0] - rng.randint(0, 2 * pad_y)
    img = img[y0:max(y1, y0 + 8), x0:max(x1, x0 + 8)]
    if rng.random() < 0.5:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-7, 7), 1.0)
        M[0, 1] += rng.uniform(-0.25, 0.25)
        M[0, 2] -= M[0, 1] * h / 2
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.65, 1.35) + rng.uniform(-30, 30)
                  + np.array([rng.uniform(-12, 12) for _ in range(3)], np.float32), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        h, w = img.shape[:2]
        s = rng.uniform(0.6, 0.9)
        img = cv2.resize(cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA),
                         (w, h), interpolation=cv2.INTER_LINEAR)
    return _degrade(img, rng)


class Crops(Dataset):
    """Real crops (rows with crop_path and team; team 0 = unreadable) followed by `n_synth` synthetic ones."""

    def __init__(self, rows: pd.DataFrame, data: Path, train: bool, n_synth: int = 0, seed: int = 0):
        self.paths = [str(data / p) for p in rows["crop_path"]]
        self.labels = [str(int(t)) if int(t) else UNREADABLE for t in rows["team"]]
        self.train, self.n_synth, self.seed = train, n_synth, seed
        self._fonts = None

    def __len__(self):
        return len(self.paths) + self.n_synth

    def __getitem__(self, i):
        rng = random.Random() if self.train else random.Random(i)
        if i >= len(self.paths):
            if self._fonts is None:
                self._fonts = _fonts()
            img, label = synth(random.Random(self.seed * 1_000_003 + i), self._fonts)
        else:
            img, label = cv2.imread(self.paths[i]), self.labels[i]
            if self.train:
                img = augment(img, rng)
        return pixels(img), label


def _collate(batch):
    return torch.from_numpy(np.stack([b[0] for b in batch])), [b[1] for b in batch]


def training_rows(labels: Path, heldout: set[str], neg_repeat: int = 3,
                  per_robot: int = 150) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train rows, validation rows). A few robots make up most of the verified crops (near-identical
    frames), so each (match, robot) gives at most `per_robot` of its own crops and `per_robot` repainted
    ones. Unreadable crops are rare, so they are repeated in training."""
    manual, extra, none, painted = (load_labels(labels, s) for s in ("manual", "extra", "unreadable", "renumbered"))
    rows = pd.concat([manual, extra], ignore_index=True)
    rows = rows[~rows["match_key"].isin(heldout)]
    none = none[~none["match_key"].isin(heldout)].reset_index(drop=True)
    val = rows[rows["match_key"].isin(VAL_MATCHES)]
    none_val = none.sample(frac=0.15, random_state=0)
    skip = set(heldout) | set(VAL_MATCHES)

    def capped(d: pd.DataFrame, robot: str) -> pd.DataFrame:
        d = d[~d["match_key"].isin(skip)]
        return d.sample(frac=1, random_state=0).groupby(["match_key", robot]).head(per_robot)

    parts = [capped(rows, "team")]
    if len(painted):
        parts.append(capped(painted, "source_team"))
    train = pd.concat(parts + [none.drop(none_val.index)] * neg_repeat)
    return train.reset_index(drop=True), pd.concat([val, none_val]).reset_index(drop=True)


@torch.no_grad()
def validate(reader: TrOcrReader, rows: pd.DataFrame, data: Path, thresholds=(0.05, 0.2, 0.5, 0.8)) -> dict:
    """Constrained accuracy (true team first among its alliance), and per quality threshold: the share of
    readable crops used, how accurate those are, and the share of unreadable crops that are (wrongly) used."""
    reader.net.eval()
    teams = rows["team"].astype(int).to_numpy()
    cands = [[int(t) for t in json.loads(a)] if int(tm) else [random_team(random.Random(i * 7 + k)) for k in range(3)]
             for i, (a, tm) in enumerate(zip(rows["alliance_teams"], teams))]
    out = []
    for i in range(0, len(rows), 512):
        crops = [cv2.imread(str(data / p)) for p in rows["crop_path"].iloc[i:i + 512]]
        out += reader.score_batch(crops, cands[i:i + 512])
    quality = np.array([q for _, q in out])
    right = np.array([bool(tm) and c[int(np.argmax(p))] == tm for (p, _), c, tm in zip(out, cands, teams)])
    read = teams > 0
    m = {"acc": float(right[read].mean()), "n_readable": int(read.sum()), "n_unreadable": int((~read).sum())}
    for t in thresholds:
        used = quality >= t
        m[f"q{t}"] = {"readable_used": float(used[read].mean()),
                      "acc_used": float(right[read & used].mean()) if (read & used).any() else None,
                      "unreadable_used": float(used[~read].mean()) if (~read).any() else None}
    return m


def train(out_dir: Path, data: Path, heldout: set[str] = frozenset(), epochs: int = 5, batch: int = 24,
          lr: float = 4e-5, n_synth: int = 25_000, workers: int = 6, init: Path | None = None,
          device: str = "cuda") -> dict:
    from transformers import AutoTokenizer, VisionEncoderDecoderModel

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    cache = data / ".cache" / "huggingface"
    source = {"pretrained_model_name_or_path": str(init)} if init else \
             {"pretrained_model_name_or_path": BASE, "cache_dir": str(cache)}
    tokenizer = AutoTokenizer.from_pretrained(**source)
    reader = TrOcrReader.__new__(TrOcrReader)
    reader.device, reader.batch, reader.tokenizer = device, 64, tokenizer
    net = reader.net = VisionEncoderDecoderModel.from_pretrained(**source, dtype=torch.float32).to(device)
    start = net.generation_config.decoder_start_token_id
    if start is None:
        start = net.config.decoder_start_token_id
    start = tokenizer.eos_token_id if start is None else start
    net.config.decoder_start_token_id, net.config.pad_token_id = start, tokenizer.pad_token_id
    net.generation_config.decoder_start_token_id = start

    tr, va = training_rows(data / "labels" / "ocr", set(heldout))
    log.info("%d training crops (+%d synthetic per epoch), %d validation crops", len(tr), n_synth, len(va))
    ds = Crops(tr, data, True, n_synth)
    loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, collate_fn=_collate,
                        pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05, fused=device == "cuda")
    steps, warm = len(loader) * epochs, min(400, len(loader))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    metrics: dict = {"n_train": len(tr), "n_val": len(va), "val_matches": list(VAL_MATCHES), "epochs": []}
    for ep in range(epochs):
        net.train()
        ds.seed = ep + 1
        total, n = 0.0, 0
        for step, (x, labels) in enumerate(loader):
            ids = encode(tokenizer, labels).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = net(pixel_values=normalise(x.to(device, non_blocking=True)),
                             decoder_input_ids=shifted(ids, start)).logits
            target = ids.masked_fill(ids == tokenizer.pad_token_id, -100)
            loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), target.flatten(),
                                                     ignore_index=-100, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total, n = total + float(loss.detach()), n + 1
            if step % 100 == 0:
                log.info("epoch %d step %d/%d loss %.3f", ep, step, len(loader), total / n)
        m = validate(reader, va, data)
        m["loss"] = total / max(1, n)
        metrics["epochs"].append(m)
        log.info("epoch %d: %s", ep, json.dumps(m))
        weights = {k: (v.half() if v.is_floating_point() else v).cpu() for k, v in net.state_dict().items()}
        net.save_pretrained(out_dir, state_dict=weights)
        tokenizer.save_pretrained(out_dir)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
