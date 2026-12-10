"""What each robot looks like: an embedding of the whole robot, trained so that two pictures of one robot are
close and pictures of its alliance partners are far."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIDE = 128
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def robot_picture(image: np.ndarray, xyxy: np.ndarray, pad: float = 0.06) -> np.ndarray | None:
    """The robot's box with a little margin, fitted into a SIDE x SIDE grey square (BGR)."""
    x1, y1, x2, y2 = xyxy
    px, py = pad * (x2 - x1), pad * (y2 - y1)
    c = image[max(0, int(y1 - py)):int(y2 + py), max(0, int(x1 - px)):int(x2 + px)]
    if c.size == 0:
        return None
    z = SIDE / max(c.shape[:2])
    c = cv2.resize(c, (max(1, round(c.shape[1] * z)), max(1, round(c.shape[0] * z))),
                   interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC)
    out = np.full((SIDE, SIDE, 3), 114, np.uint8)
    y, x = (SIDE - c.shape[0]) // 2, (SIDE - c.shape[1]) // 2
    out[y:y + c.shape[0], x:x + c.shape[1]] = c
    return out


def normalise(batch: torch.Tensor) -> torch.Tensor:
    """uint8 BGR (B, SIDE, SIDE, 3) -> normalised RGB (B, 3, SIDE, SIDE)."""
    x = batch.flip(-1).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


class RobotNet(nn.Module):
    def __init__(self, backbone_weights=None, dim: int = 128):
        super().__init__()
        from torchvision.models import resnet34

        net = resnet34(weights=backbone_weights)
        self.body = nn.Sequential(*list(net.children())[:-2])
        self.head = nn.Linear(1024, dim)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled body features, unit length (B, 1024): what naming compares. Training goes through `head`,
        but what the head throws away (it only has to separate the training robots) still tells new ones apart."""
        f = self.body(x)
        return F.normalize(torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.body(x)
        v = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)
        return F.normalize(self.head(v), dim=1)


class Embedder:
    def __init__(self, weights: Path, device: str = "cuda"):
        self.device = device
        self.net = RobotNet().to(device).eval()
        self.net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))

    @torch.no_grad()
    def __call__(self, pictures: list[np.ndarray], batch: int = 256) -> np.ndarray:
        """Pictures (as from robot_picture) -> unit vectors (N, 1024), each the mean over the picture and its
        mirror image: that steadies the comparison, since a robot is seen from either side."""
        out = []
        for i in range(0, len(pictures), batch):
            x = torch.from_numpy(np.stack(pictures[i:i + batch])).to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                v = self.net.features(normalise(x)) + self.net.features(normalise(x.flip(2)))
            out.append(F.normalize(v.float(), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.net.head.in_features), np.float32)
