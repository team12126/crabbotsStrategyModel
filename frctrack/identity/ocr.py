"""Bumper-number reader: a small CRNN (conv + BiGRU) trained with CTC.

It is only ever used as a constrained classifier: for a track of alliance A, each of A's candidate
team numbers is scored by its CTC log-likelihood under the network, and the scores are normalised
over the candidates. Quality is the best candidate's per-character likelihood, so crops where none
of the candidates is legible are ignored by the locker.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H, W = 32, 128           # network input (bumper crops are wide)
BLANK = 10               # CTC blank; digits are 0..9


def band_crop(crop_bgr: np.ndarray, alliance: str | None = None, min_cover: float = 0.25) -> np.ndarray:
    """Tighten a crop to the bumper band that carries the team number: the longest run of rows in
    which >= `min_cover` of the pixels have the alliance colour (red or blue fabric), padded by 20%,
    and the columns spanned by that colour. Returns the input when no band is found."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 6:
        return crop_bgr
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    colored = (sat > 80) & (val > 40)
    red = colored & ((h < 10) | (h > 165))
    blue = colored & (h > 95) & (h < 130)
    mask = red if alliance == "red" else blue if alliance == "blue" else (red if red.sum() >= blue.sum() else blue)
    cover = mask.mean(axis=1)
    best, start = (0, 0, 0), None
    for i, c in enumerate(list(cover) + [0.0]):
        if c >= min_cover and start is None:
            start = i
        elif c < min_cover and start is not None:
            if i - start > best[0]:
                best = (i - start, start, i)
            start = None
    n, a, b = best
    if n < 3:
        return crop_bgr
    pad = max(1, int(0.2 * n))
    a, b = max(0, a - pad), min(crop_bgr.shape[0], b + pad)
    cols = np.where(mask[a:b].mean(axis=0) > 0.15)[0]
    if len(cols) < 4:
        return crop_bgr[a:b]
    c0, c1 = max(0, cols[0] - 2), min(crop_bgr.shape[1], cols[-1] + 3)
    return crop_bgr[a:b, c0:c1]


def preprocess(crop_bgr: np.ndarray) -> np.ndarray:
    """BGR crop -> float32 (3, H, W) in [0, 1], aspect-preserving resize with edge padding."""
    h, w = crop_bgr.shape[:2]
    scale = min(H / h, W / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    img = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    top, left = (H - nh) // 2, (W - nw) // 2
    img = cv2.copyMakeBorder(img, top, H - nh - top, left, W - nw - left, cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0


class CRNN(nn.Module):
    def __init__(self, n_classes: int = 11):
        super().__init__()

        def block(cin, cout, pool):
            return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                    *([nn.MaxPool2d(pool)] if pool else [])]

        self.cnn = nn.Sequential(*block(3, 32, (2, 2)), *block(32, 64, (2, 2)), *block(64, 128, None),
                                 *block(128, 128, (2, 1)), *block(128, 192, None), *block(192, 192, (2, 1)),
                                 nn.Dropout2d(0.1))
        self.rnn = nn.GRU(192 * 2, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.head = nn.Linear(256, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, 3, H, W) -> log-probs (T, B, C) for CTC, T = W / 4."""
        f = self.cnn(x)                                   # (B, 192, 2, W/4)
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)    # (B, T, 384)
        f, _ = self.rnn(f)
        return F.log_softmax(self.head(f).float(), dim=-1).permute(1, 0, 2)


def encode(team: int) -> list[int]:
    return [int(ch) for ch in str(team)]


def candidate_loglik(log_probs: torch.Tensor, candidates: Sequence[int]) -> torch.Tensor:
    """log P(candidate | image) for each candidate. log_probs (T, 1, C) -> (len(candidates),)."""
    T = log_probs.shape[0]
    targets = [torch.tensor(encode(c), dtype=torch.long) for c in candidates]
    lp = log_probs.expand(T, len(candidates), log_probs.shape[2])
    loss = F.ctc_loss(lp, torch.cat(targets).to(lp.device), torch.full((len(candidates),), T, dtype=torch.long),
                      torch.tensor([len(t) for t in targets], dtype=torch.long), blank=BLANK, reduction="none",
                      zero_infinity=False)
    return -loss


def greedy_decode(log_probs: torch.Tensor) -> list[str]:
    """(T, B, C) -> best-path strings (for diagnostics only)."""
    out = []
    for seq in log_probs.argmax(-1).T.tolist():
        s, prev = [], BLANK
        for k in seq:
            if k != prev and k != BLANK:
                s.append(str(k))
            prev = k
        out.append("".join(s))
    return out


class OcrModel:
    def __init__(self, weights: Path, device: str = "cuda"):
        self.device = device
        self.net = CRNN().to(device).eval()
        self.net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))

    @torch.no_grad()
    def score_batch(self, crops: list[np.ndarray], candidates: list[Sequence[int]],
                    alliances: list[str] | None = None) -> list[tuple[np.ndarray, float]]:
        """Per crop: (probabilities over its candidates, quality in [0, 1]). Crops are tightened to the
        alliance-coloured bumper band first."""
        if not crops:
            return []
        crops = [band_crop(c, a) for c, a in zip(crops, alliances or [None] * len(crops))]
        x = torch.from_numpy(np.stack([preprocess(c) for c in crops])).to(self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            lp = self.net(x)
        out = []
        for i, cands in enumerate(candidates):
            ll = candidate_loglik(lp[:, i:i + 1], cands).cpu().numpy()
            p = np.exp(ll - ll.max())
            p /= p.sum()
            per_char = ll / np.array([len(str(c)) for c in cands])
            out.append((p, float(np.exp(per_char.max()))))
        return out

    def score(self, crop: np.ndarray, candidates: Sequence[int], alliance: str | None = None) -> tuple[np.ndarray, float]:
        return self.score_batch([crop], [candidates], [alliance])[0]


def load_reader(model_dir: Path, device: str = "cuda"):
    """The reader stored in `model_dir`: a fine-tuned text transformer (config.json, see trocr.py) or this
    CRNN (best.pt). None when the folder holds neither."""
    if (model_dir / "config.json").exists():
        from frctrack.identity.trocr import TrOcrReader

        return TrOcrReader(model_dir, device)
    if (model_dir / "best.pt").exists():
        return OcrModel(model_dir / "best.pt", device)
    return None

