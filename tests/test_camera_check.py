from pathlib import Path

import numpy as np

from frctrack.calibration.field import load_field
from frctrack.output import camera_check


class FlatFloor:
    """A camera looking straight down: 20 pixels to the metre, 10 pixels in from the corner."""

    def to_pixel(self, xy):
        return np.asarray(xy, float) * 20.0 + 10.0


def test_field_lines_are_drawn_where_the_floor_map_puts_them():
    field = load_field(Path(__file__).resolve().parents[1] / "config" / "fields", 2026, "2026.yaml")
    size = (int(field.width * 20) + 30, int(field.length * 20) + 30, 3)
    out = camera_check.draw(np.full(size, 90, np.uint8), FlatFloor(), field)
    mid_y, mid_x = int(field.width * 10) + 10, int(field.length * 10) + 10
    left = out[mid_y, 7:14].astype(int)                         # across the blue wall, x = 0 (pictures are BGR)
    far = int(round(field.length * 20)) + 10
    right = out[mid_y, far - 3:far + 4].astype(int)
    assert (left[:, 0] - left[:, 2]).max() > 100 and (right[:, 2] - right[:, 0]).max() > 100
    assert out[7:14, mid_x].min(axis=1).max() > 200                                    # a side wall, in white
    assert out[mid_y, mid_x].tolist() == [90, 90, 90]                                  # open carpet is left alone
    plain = np.full(size, 90, np.uint8)
    top = np.array([[0, 0], [size[1], 0], [size[1], mid_y], [0, mid_y]], float)         # the calibrated view: upper half
    cut = camera_check.inside(out, plain, top)
    assert (cut[mid_y // 2] == out[mid_y // 2]).all() and (cut[mid_y + 20:] == 90).all()
