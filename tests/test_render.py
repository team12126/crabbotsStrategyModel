import numpy as np
import pandas as pd

from frctrack.output import render
from frctrack.output.render import Painter, draw


def row(t, x, coasting=False, pos_source=0, reacquired=False, team=254):
    return pd.DataFrame([{"track_id": 0, "alliance": "red", "match_time_s": t, "x_m": x, "y_m": 2.0,
                          "is_coasting": coasting, "pos_source": pos_source, "reacquired": reacquired, "team": team}])


def to_pixels(_, xy):
    return np.asarray(xy, float) * 50.0


def test_the_ring_follows_the_track_and_turns_dashed_only_when_unseen_for_a_while():
    p = Painter(to_pixels)
    a = p.items(0, row(0.0, 2.0))[0]
    assert a.label == "254" and not a.estimated and np.allclose(a.ring.mean(axis=0), (100, 100), atol=1)
    assert not p.items(1, row(0.2, 2.1, coasting=True, pos_source=1))[0].estimated     # a blink is not shown
    later = p.items(2, row(0.9, 2.3, coasting=True, pos_source=1))[0]
    assert later.estimated and len(later.trail) == 3


def test_no_trail_across_a_jump_and_a_held_position_expires():
    p = Painter(to_pixels)
    p.items(0, row(0.0, 2.0))
    assert len(p.items(1, row(0.1, 9.0))[0].trail) == 1
    assert len(p.items(2, row(0.2, 9.1, reacquired=True, team=pd.NA))[0].trail) == 1
    assert p.items(3, row(0.3, 9.1, coasting=True, pos_source=2))
    assert not p.items(4, row(2.5, 9.1, coasting=True, pos_source=2))
    assert not p.items(5, row(2.6, np.nan))


def test_it_draws_on_the_picture():
    image = np.zeros((200, 200, 3), np.uint8)
    out = draw(image, Painter(to_pixels).items(0, row(0.0, 2.0)))
    assert out.any() and not image.any()


def test_a_60_fps_video_processed_at_30_starts_at_its_first_tracked_frame(tmp_path, monkeypatch):
    asked = {}

    class Reader:
        fps = 60.0

        def __init__(self, path):
            self.t_from = 0.0

        def __iter__(self):
            asked["t_from"] = self.t_from
            return iter(())

    monkeypatch.setattr("frctrack.ingest.video.VideoReader", Reader)
    render.render_video(tmp_path / "v.mp4", row(0.0, 2.0).assign(frame=600, period="auto"), tmp_path / "out.mp4", fps=30.0)
    assert abs(asked["t_from"] - 9.99) < 1e-6
