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
    def score_batch(self, crops: list[np.ndarray], candidates: list[Sequence[int]]) -> list[tuple[np.ndarray, float]]:
        """Per crop: (probabilities over its candidates, quality in [0, 1])."""
        if not crops:
            return []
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

    def score(self, crop: np.ndarray, candidates: Sequence[int]) -> tuple[np.ndarray, float]:
        return self.score_batch([crop], [candidates])[0]
