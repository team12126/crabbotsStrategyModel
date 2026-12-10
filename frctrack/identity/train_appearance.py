"""Train the appearance model on the pictures collected from runs (robot_pictures.py).

The classes are (event, alliance, team) of pictures whose identity the run decided firmly, so no hand labels are
needed. Each batch takes whole alliances: the negatives that matter (the two partners, same venue and light) are
always present. Matches kept for evaluation, and every team that plays in one, are left out.
"""
from __future__ import annotations

import json
import logging
import pickle
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from frctrack.identity.appearance import SIDE, RobotNet, normalise

log = logging.getLogger(__name__)


def load(folder: Path, skip_matches: set[str], skip_teams: set[int], min_pictures: int = 8):
    """(classes: key -> [(stretch key, jpg bytes)], groups: the classes of each (match, alliance))."""
    classes, groups = defaultdict(list), defaultdict(set)
    for f in sorted(folder.glob("*.pkl")):
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        match = d["match"]
        if match in skip_matches:
            continue
        for c in d["crops"]:
            team = c["team"]
            if team <= 0 or team in skip_teams or not c["locked"] or c["conf"] < 0.99:
                continue
            alliance = "red" if c["tid"] < 3 else "blue"
            key = (match.split("_")[0], alliance, team)
            classes[key].append(((match, c["tracklet"]), c["jpg"]))
            groups[(match, alliance)].add(key)
    classes = {k: v for k, v in classes.items() if len(v) >= min_pictures}
    groups = [sorted(k for k in g if k in classes) for g in groups.values()]
    return classes, [g for g in groups if len(g) >= 2]


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    s = rng.uniform(0.8, 1.15)
    M = cv2.getRotationMatrix2D((SIDE / 2, SIDE / 2), rng.uniform(-10, 10), s)
    M[:, 2] += [rng.uniform(-8, 8), rng.uniform(-8, 8)]
    img = cv2.warpAffine(img, M, (SIDE, SIDE), borderValue=(114, 114, 114))
    img = np.clip(img.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:                                   # something in front: a ball, a person, a field element
        w, h = rng.randint(15, 70), rng.randint(12, 60)
        x, y = rng.randint(0, SIDE - w), rng.randint(0, SIDE - h)
        img[y:y + h, x:x + w] = rng.choice([(40, 220, 235), (60, 60, 60), (200, 200, 200), (114, 114, 114)])
    if rng.random() < 0.3:
        small = rng.randint(48, 96)
        img = cv2.resize(cv2.resize(img, (small, small), interpolation=cv2.INTER_AREA), (SIDE, SIDE))
    return img


class Batches(IterableDataset):
    def __init__(self, classes, groups, n_groups=10, per_class=8, steps=1000, seed=0):
        self.classes, self.groups = classes, groups
        self.n_groups, self.per, self.steps, self.seed = n_groups, per_class, steps, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, n = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.seed * 97 + wid)
        ids = {k: i for i, k in enumerate(sorted(self.classes))}
        for _ in range(self.steps // n):
            keys = []
            for g in rng.sample(self.groups, min(self.n_groups, len(self.groups))):
                keys += [k for k in g if k not in keys]
            xs, ys = [], []
            for k in keys:
                by_tracklet = defaultdict(list)
                for t, jpg in self.classes[k]:
                    by_tracklet[t].append(jpg)
                tracklets = list(by_tracklet)
                rng.shuffle(tracklets)
                for i in range(self.per):                    # spread over tracklets: not near-identical frames
                    jpg = rng.choice(by_tracklet[tracklets[i % len(tracklets)]])
                    xs.append(augment(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), rng))
                    ys.append(ids[k])
            yield torch.from_numpy(np.stack(xs)), torch.tensor(ys)


def supcon(v: torch.Tensor, y: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    sim = v @ v.T / temperature
    eye = torch.eye(len(y), dtype=torch.bool, device=y.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -(logp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()


def train(out: Path, pictures: Path, skip_matches: set[str], skip_teams: set[int], steps: int = 2500,
          lr: float = 1e-4, workers: int = 6, seed: int = 0) -> dict:
    from torchvision.models import ResNet34_Weights

    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    classes, groups = load(pictures, skip_matches, skip_teams)
    n = sum(map(len, classes.values()))
    log.info("%d pictures of %d robots in %d alliance groups", n, len(classes), len(groups))
    net = RobotNet(backbone_weights=ResNet34_Weights.IMAGENET1K_V1).cuda().train()
    loader = DataLoader(Batches(classes, groups, steps=steps, seed=seed), batch_size=None, num_workers=workers)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr * 3, total_steps=steps + workers, pct_start=0.1)
    total, k = 0.0, 0
    for step, (x, y) in enumerate(loader):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = net(normalise(x.cuda(non_blocking=True)))
        loss = supcon(v.float(), y.cuda())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        total, k = total + float(loss.detach()), k + 1
        if step % 250 == 0:
            log.info("step %d loss %.3f", step, total / k)
            total, k = 0.0, 0
            torch.save(net.state_dict(), out / "best.pt")
    torch.save(net.state_dict(), out / "best.pt")
    metrics = {"pictures": n, "robots": len(classes), "steps": steps}
    (out / "metrics.json").write_text(json.dumps(metrics))
    return metrics
