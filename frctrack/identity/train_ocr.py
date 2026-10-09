"""OCR training: synthetic bumper numbers for pretraining, then real crops (data/labels/ocr/crops.parquet).

Real crops are split by match (held-out matches never train). Metric: constrained top-1 accuracy,
i.e. the true team ranks first among its alliance's 3 candidates (2 random distractors stand in when
the match schedule is unknown).
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from frctrack.identity.ocr import BLANK, CRNN, H, W, band_crop, candidate_loglik, encode, preprocess

log = logging.getLogger(__name__)

FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_COMPLEX]


def random_team(rng: random.Random) -> int:
    return rng.choice([rng.randint(1, 99), rng.randint(100, 999), rng.randint(1000, 9999), rng.randint(10000, 11999)])


def synth_bumper(team: int, rng: random.Random) -> np.ndarray:
    """A bumper-like crop: number on red/blue fabric, perspective, blur, low resolution."""
    red = rng.random() < 0.5
    base = np.array([rng.randint(20, 70), rng.randint(20, 60), rng.randint(150, 230)] if red else
                    [rng.randint(130, 220), rng.randint(50, 110), rng.randint(10, 50)], np.float32)
    h, w = 120, 360
    img = np.clip(base + np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 8, (h, w, 3)), 0, 255).astype(np.uint8)
    text = str(team)
    font = rng.choice(FONTS)
    thick = rng.randint(6, 12)
    scale = rng.uniform(2.2, 3.2)
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    s = min(1.0, (w - 20) / tw, (h - 20) / th)
    scale *= s
    thick = max(2, int(thick * s))
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x = rng.randint(5, max(6, w - tw - 5))
    y = (h + th) // 2 + rng.randint(-8, 8)
    color = (255, 255, 255) if rng.random() < 0.85 else (20, 20, 20)
    cv2.putText(img, text, (x, y), font, scale, color, thick, cv2.LINE_AA)
    if rng.random() < 0.3:     # logos / sponsor text clutter
        cv2.putText(img, str(rng.randint(0, 99)), (rng.randint(0, w - 40), rng.randint(15, h)),
                    rng.choice(FONTS), 0.6, (200, 200, 200), 1)
    # Robot clutter above the bumper (the crop is the bumper's near face plus some of the robot).
    if rng.random() < 0.8:
        band = rng.randint(10, 45)
        clutter = np.random.default_rng(rng.randint(0, 1 << 30)).integers(0, 255, (band // 6 + 1, w // 12 + 1, 3)).astype(np.uint8)
        clutter = cv2.resize(clutter, (w, band), interpolation=cv2.INTER_NEAREST)
        if rng.random() < 0.5:
            for _ in range(rng.randint(1, 4)):        # yellow game pieces
                cv2.circle(clutter, (rng.randint(0, w), rng.randint(0, band)), rng.randint(6, 14), (40, 220, 235), -1)
        img[:band] = clutter
    # Shear (side faces) and perspective (elevated camera), then crop around the text with jitter.
    sh = rng.uniform(-0.35, 0.35) if rng.random() < 0.5 else 0.0
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    j = lambda m: rng.uniform(-m, m)  # noqa: E731
    dst = np.float32([[j(30) + sh * h, j(15)], [w + j(30) + sh * h, j(15)], [w + j(30), h + j(15)], [j(30), h + j(15)]])
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
    x0 = max(0, x - rng.randint(0, 60))
    x1 = min(w, x + tw + rng.randint(0, 60))
    img = img[rng.randint(0, 10):h - rng.randint(0, 20), x0:x1]
    # Real near-face crops include robot and carpet around the bumper: pad with clutter above/below.
    ch, cw = img.shape[:2]
    top = int(ch * rng.uniform(0.0, 1.0))
    bot = int(ch * rng.uniform(0.0, 0.3))
    if top or bot:
        noise = np.random.default_rng(rng.randint(0, 1 << 30))
        pad_t = cv2.resize(noise.integers(20, 235, (max(1, top // 8), max(1, cw // 10), 3)).astype(np.uint8),
                           (cw, max(1, top)), interpolation=cv2.INTER_NEAREST)
        pad_b = np.full((max(1, bot), cw, 3), rng.randint(70, 130), np.uint8)
        img = np.vstack([pad_t[:top], img, pad_b[:bot]])
    # Low resolution like 720p broadcast bumper faces (crop 12-34 px tall), plus blur and JPEG.
    th_px = rng.randint(12, 34)
    img = cv2.resize(img, (max(4, int(img.shape[1] * th_px / img.shape[0])), th_px), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.0))
    _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 90)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    # Crop jitter, brightness/contrast, slight rotation.
    dx, dy = int(w * rng.uniform(0, 0.08)), int(h * rng.uniform(0, 0.1))
    img = img[rng.randint(0, dy):h - rng.randint(0, dy) or h, rng.randint(0, dx):w - rng.randint(0, dx) or w]
    img = np.clip(img.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), rng.uniform(-6, 6), 1.0)
        img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    return img


class SynthDataset(Dataset):
    def __init__(self, n: int, seed: int = 0):
        self.n, self.seed = n, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1_000_003 + i)
        team = random_team(rng)
        return preprocess(synth_bumper(team, rng)), team


class CropDataset(Dataset):
    def __init__(self, rows: pd.DataFrame, data: Path, train: bool):
        self.paths = [data / p for p in rows["crop_path"]]
        self.teams = rows["team"].astype(int).tolist()
        # Alliance from the candidate list: the team's own alliance (colour used to find the band).
        self.alliances = [None] * len(self.paths)
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = band_crop(cv2.imread(str(self.paths[i])), self.alliances[i])
        if self.train:
            img = augment(img, random.Random())
        return preprocess(img), self.teams[i]


def collate(batch):
    x = torch.from_numpy(np.stack([b[0] for b in batch]))
    targets = [encode(b[1]) for b in batch]
    return x, torch.tensor([d for t in targets for d in t]), torch.tensor([len(t) for t in targets]), \
        torch.tensor([b[1] for b in batch])


def _epoch(net, loader, opt, device, synth_iter=None) -> float:
    """One pass over `loader`; with `synth_iter`, every real batch is concatenated with a synthetic one
    (keeps the reader general instead of memorising the training teams' bumper styles)."""
    net.train()
    tot, n = 0.0, 0
    for x, tgt, tlen, _ in loader:
        if synth_iter is not None:
            sx, stgt, stlen, _ = next(synth_iter)
            x, tgt, tlen = torch.cat([x, sx]), torch.cat([tgt, stgt]), torch.cat([tlen, stlen])
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = net(x)
        T = lp.shape[0]
        loss = F.ctc_loss(lp, tgt.to(device), torch.full((x.shape[0],), T, dtype=torch.long), tlen.to(device),
                          blank=BLANK, zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        tot += float(loss.detach()) * x.shape[0]
        n += x.shape[0]
    return tot / max(1, n)


def _forever(loader):
    while True:
        yield from loader


@torch.no_grad()
def constrained_accuracy(net, loader, device, candidates_of=None, seed: int = 0) -> float:
    """Top-1 among 3 candidates: the alliance (via `candidates_of(team)`) or 2 random distractors."""
    net.eval()
    rng = random.Random(seed)
    hit = n = 0
    for x, _, _, teams in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = net(x.to(device))
        for i, team in enumerate(teams.tolist()):
            cands = candidates_of(team) if candidates_of else None
            if not cands or len(cands) < 2:
                cands = [team] + [random_team(rng) for _ in range(2)]
            ll = candidate_loglik(lp[:, i:i + 1], cands)
            hit += int(cands[int(ll.argmax())] == team)
            n += 1
    return hit / max(1, n)


def train(out_dir: Path, data: Path | None = None, crops: pd.DataFrame | None = None, heldout: set[str] = frozenset(),
          synth_samples: int = 200_000, synth_epochs: int = 8, epochs: int = 40, batch: int = 256, workers: int = 2, device: str = "cuda",
          init: Path | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    net = CRNN().to(device)
    if init is not None and init.exists():
        net.load_state_dict(torch.load(init, map_location=device, weights_only=True))
    metrics: dict = {}
    if synth_samples and init is None:
        ds = SynthDataset(synth_samples)
        loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, collate_fn=collate,
                            persistent_workers=workers > 0, pin_memory=workers > 0)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=len(loader) * synth_epochs)
        for ep in range(synth_epochs):
            ds.seed = ep + 1
            net.train()
            for x, tgt, tlen, _ in loader:
                x = x.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lp = net(x)
                loss = F.ctc_loss(lp, tgt.to(device), torch.full((x.shape[0],), lp.shape[0], dtype=torch.long),
                                  tlen.to(device), blank=BLANK, zero_infinity=True)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                sched.step()
            val = DataLoader(SynthDataset(4096, seed=99), batch_size=batch, collate_fn=collate)
            metrics["synth_acc"] = constrained_accuracy(net, val, device)
            log.info("synth epoch %d loss %.3f constrained acc %.3f", ep, float(loss.detach()), metrics["synth_acc"])
            torch.save(net.state_dict(), out_dir / "synth.pt")     # checkpoint every epoch
    if crops is not None and len(crops):
        crops = crops[~crops["match_key"].isin(heldout)]
        keys = sorted(crops["match_key"].unique())
        val_keys = set(keys[::6]) if len(keys) >= 6 else set(keys[:1])
        tr, va = crops[~crops["match_key"].isin(val_keys)], crops[crops["match_key"].isin(val_keys)]
        half = max(8, batch // 2)
        tl = DataLoader(CropDataset(tr, data, True), batch_size=min(half, max(8, len(tr))), shuffle=True,
                        num_workers=workers, collate_fn=collate, persistent_workers=workers > 0, drop_last=len(tr) > half)
        vl = DataLoader(CropDataset(va, data, False), batch_size=batch, collate_fn=collate)
        synth_iter = _forever(DataLoader(SynthDataset(10 ** 7, seed=7), batch_size=half, shuffle=True,
                                         num_workers=workers, collate_fn=collate, persistent_workers=workers > 0))
        sched_of = _schedule_lookup(crops)
        opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best = constrained_accuracy(net, vl, device, sched_of)          # the starting model is a candidate
        log.info("initial val constrained acc %.3f", best)
        torch.save(net.state_dict(), out_dir / "best.pt")
        for ep in range(epochs):
            loss = _epoch(net, tl, opt, device, synth_iter)
            sched.step()
            acc = constrained_accuracy(net, vl, device, sched_of)
            log.info("real epoch %d loss %.3f val constrained acc %.3f", ep, loss, acc)
            if acc > best:
                best = acc
                torch.save(net.state_dict(), out_dir / "best.pt")
        metrics.update({"real_val_acc": best, "n_train": len(tr), "n_val": len(va), "val_matches": sorted(val_keys)})
        net.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=True))
        metrics["quality_calibration"] = quality_calibration(net, vl, device, sched_of)
    else:
        torch.save(net.state_dict(), out_dir / "best.pt")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    return metrics


@torch.no_grad()
def quality_calibration(net, loader, device, candidates_of=None, target: float = 0.9) -> dict:
    """Accuracy of constrained reads by quality bin, and the lowest quality threshold at which reads
    are >= `target` correct (the value for identity.ocr_min_quality)."""
    net.eval()
    rng = random.Random(0)
    qs, ok = [], []
    for x, _, _, teams in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = net(x.to(device))
        for i, team in enumerate(teams.tolist()):
            cands = candidates_of(team) if candidates_of else None
            if not cands or len(cands) < 2:
                cands = [team] + [random_team(rng) for _ in range(2)]
            ll = candidate_loglik(lp[:, i:i + 1], cands).float().cpu().numpy()
            per_char = ll / np.array([len(str(c)) for c in cands])
            qs.append(float(np.exp(per_char.max())))
            ok.append(cands[int(ll.argmax())] == team)
    qs, ok = np.array(qs), np.array(ok)
    out = {"n": int(len(qs)), "bins": {}}
    for lo in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        sel = qs >= lo
        out["bins"][str(lo)] = {"frac_kept": float(sel.mean()), "acc": float(ok[sel].mean()) if sel.any() else None}
    thr = next((lo for lo in np.linspace(0, 0.95, 20) if (qs >= lo).any() and ok[qs >= lo].mean() >= target), None)
    out["threshold_for_target"] = None if thr is None else float(round(thr, 3))
    return out


def _schedule_lookup(crops: pd.DataFrame):
    """team -> its alliance-mates' numbers in the same match (the real candidate set)."""
    if "alliance_teams" not in crops.columns:
        return None
    m = {}
    for teams, team in zip(crops["alliance_teams"], crops["team"]):
        m[int(team)] = [int(t) for t in json.loads(teams)]
    return m.get
