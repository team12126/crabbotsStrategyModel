"""People at the field edge boxed as robots (a referee's hat in front of the carpet reads as a small red robot).

A segmentation model finds the people. A weak robot detection is dropped when its box is mostly one person's
pixels and sits over that person's head and shoulders. A robot partly hidden behind a person keeps its detection:
it shows lower on the body, or most of its box is not person; and a sure detection is never dropped (a dark robot
can pass for a person to the segmentation model).

The model is any ultralytics segmentation checkpoint whose class 0 is "person", at data/models/<detection.person_model>.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from frctrack.detection.infer import Detection


@dataclass(frozen=True)
class Person:
    mask: np.ndarray        # 1 on the person's pixels
    top: float              # the person's box, pixel rows
    bottom: float


def on_a_person(xyxy: np.ndarray, people: list[Person], max_share: float, upper: float) -> bool:
    """Is the box at least `max_share` one person's pixels, with its centre in the `upper` part of that person?"""
    x1, y1, x2, y2 = np.maximum(np.asarray(xyxy).astype(int), 0)
    for p in people:
        part = p.mask[y1:y2, x1:x2]
        if (part.size and part.mean() >= max_share
                and (y1 + y2) / 2 - p.top < upper * max(1.0, p.bottom - p.top)):
            return True
    return False


class PersonFilter:
    def __init__(self, weights: Path, max_share: float = 0.75, max_conf: float = 0.5, upper: float = 0.45,
                 every_n: int = 5, device: int | str = 0):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.max_share, self.max_conf, self.upper, self.every_n, self.device = max_share, max_conf, upper, every_n, device
        self._people: list[Person] | None = None
        self._age = 0

    def find(self, image: np.ndarray) -> list[Person]:
        r = self.model.predict(image, classes=[0], conf=0.2, imgsz=1280, device=self.device, verbose=False)[0]
        out = []
        if r.masks is not None:
            for poly, box in zip(r.masks.xy, r.boxes.xyxy.cpu().numpy()):
                if len(poly) >= 3:
                    mask = np.zeros(image.shape[:2], np.uint8)
                    cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
                    # grown a few pixels: the outlines are tight
                    out.append(Person(cv2.dilate(mask, np.ones((5, 5), np.uint8)), float(box[1]), float(box[3])))
        return out

    def __call__(self, image: np.ndarray, dets: list[Detection], cut: bool = False) -> list[Detection]:
        """`image`: the next processed frame. The people are looked up every `every_n` frames and after a camera
        cut: those along the field edge move slowly."""
        if self._people is None or cut or self._age >= self.every_n:
            self._people, self._age = self.find(image), 0
        self._age += 1
        return [d for d in dets
                if d.conf >= self.max_conf or not on_a_person(d.xyxy, self._people, self.max_share, self.upper)]
