"""Bumper-number reader built on a pretrained scene-text transformer (TrOCR), fine-tuned on bumper crops
(`train_trocr.py`).

Like the CRNN it is only used as a constrained classifier: each of the alliance's team numbers is scored by
its likelihood under the decoder. The model is also trained to answer UNREADABLE for crops that show no
number, so such crops give every candidate a low likelihood and the reading is ignored (low quality).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch

SIZE = 384              # the pretrained encoder's input; crops are stretched to it, as in its pretraining
UNREADABLE = "?"


def pixels(crop_bgr: np.ndarray) -> np.ndarray:
    """BGR crop -> uint8 RGB (SIZE, SIZE, 3)."""
    return np.ascontiguousarray(cv2.resize(crop_bgr, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)[..., ::-1])


def normalise(batch: torch.Tensor) -> torch.Tensor:
    """uint8 (B, SIZE, SIZE, 3) -> the encoder's input (B, 3, SIZE, SIZE) in [-1, 1]."""
    return batch.permute(0, 3, 1, 2).float() / 127.5 - 1.0


def encode(tokenizer, strings: Sequence[str]) -> torch.Tensor:
    """Token ids with one token per character: [begin, d1, d2, ..., end], padded to the longest. The pretrained
    tokenizer would group digits ("49" "91"), and a reader of chunks cannot read numbers it has not seen."""
    rows = [[tokenizer.bos_token_id, *(tokenizer.convert_tokens_to_ids(c) for c in s), tokenizer.eos_token_id]
            for s in strings]
    n = max(map(len, rows))
    return torch.tensor([r + [tokenizer.pad_token_id] * (n - len(r)) for r in rows])


def shifted(ids: torch.Tensor, start: int) -> torch.Tensor:
    """Decoder inputs for teacher forcing: the targets moved right behind the start token."""
    return torch.cat([torch.full_like(ids[:, :1], start), ids[:, :-1]], dim=1)


class TrOcrReader:
    def __init__(self, path: Path, device: str = "cuda", batch: int = 64):
        from transformers import AutoTokenizer, VisionEncoderDecoderModel

        self.device, self.batch = device, batch
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.net = VisionEncoderDecoderModel.from_pretrained(path, local_files_only=True,
                                                             dtype=torch.float32).to(device).eval()

    @torch.no_grad()
    def log_likelihoods(self, crops: list[np.ndarray], strings: list[list[str]]) -> list[np.ndarray]:
        """Per crop: log P(string | crop) for each of its strings."""
        from transformers.modeling_outputs import BaseModelOutput

        out: list[np.ndarray] = []
        pad = self.tokenizer.pad_token_id
        for i in range(0, len(crops), self.batch):
            part = strings[i:i + self.batch]
            x = torch.from_numpy(np.stack([pixels(c) for c in crops[i:i + self.batch]])).to(self.device)
            ids = encode(self.tokenizer, [s for row in part for s in row]).to(self.device)
            counts = torch.tensor([len(row) for row in part], device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                seen = self.net.encoder(pixel_values=normalise(x)).last_hidden_state
                logits = self.net(encoder_outputs=BaseModelOutput(last_hidden_state=seen.repeat_interleave(counts, dim=0)),
                                  decoder_input_ids=shifted(ids, self.net.config.decoder_start_token_id)).logits
            lp = logits.float().log_softmax(-1).gather(2, ids[..., None])[..., 0]
            total = (lp * (ids != pad)).sum(dim=1).cpu().numpy()
            out.extend(np.split(total, np.cumsum([len(row) for row in part])[:-1]))
        return out

    def score_batch(self, crops: list[np.ndarray], candidates: list[Sequence[int]],
                    alliances: list[str] | None = None) -> list[tuple[np.ndarray, float]]:
        """Per crop: (probabilities over its candidates, quality in [0, 1]). Quality is the best candidate's
        likelihood per token (its digits and the end mark), so one threshold serves numbers of every length, as
        with the CRNN's per-character quality. `alliances` is accepted for the CRNN's interface; this reader sees
        the whole crop."""
        if not crops:
            return []
        out = []
        strings = [[str(int(c)) for c in cands] for cands in candidates]
        for ll, texts in zip(self.log_likelihoods(crops, strings), strings):
            p = np.exp(ll - ll.max())
            best = int(np.argmax(ll))
            out.append((p / p.sum(), float(min(1.0, np.exp(ll[best] / (len(texts[best]) + 1))))))
        return out

    def score(self, crop: np.ndarray, candidates: Sequence[int], alliance: str | None = None) -> tuple[np.ndarray, float]:
        return self.score_batch([crop], [candidates], [alliance])[0]
