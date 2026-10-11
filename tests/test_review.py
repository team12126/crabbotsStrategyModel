import json

import cv2
import numpy as np

from frctrack.detection.dataset import read_labels
from frctrack.detection.review import GREY, MARGIN, apply, render, score_seeds


def _batch(tmp_path, verdicts, key=None):
    img = np.full((720, 1280, 3), 200, np.uint8)
    cv2.imwrite(str(tmp_path / "f.jpg"), img)
    robots = [{"n": 1, "cls": 0, "conf": 0.9, "xyxy": [100, 100, 200, 200]},
              {"n": 2, "cls": 1, "conf": 0.8, "xyxy": [400, 100, 500, 200]},
              {"n": 3, "cls": 0, "conf": 0.2, "xyxy": [700, 100, 800, 200]}]
    items = [{"id": i, "match": f"m{i}", "frame": 10, "path": "f.jpg", "size": [1280, 720], "robots": robots,
              "bumpers": [{"conf": 0.9, "xyxy": [110, 170, 190, 200]}, {"conf": 0.9, "xyxy": [710, 170, 790, 200]}]}
             for i in (1, 2)]
    root = tmp_path / "review" / "b"
    (root / "verdicts").mkdir(parents=True)
    (root / "items.json").write_text(json.dumps(items))
    (root / "key.json").write_text(json.dumps(key or {}))
    (root / "verdicts" / "a.jsonl").write_text("\n".join(json.dumps(v) for v in verdicts))
    return root


def test_apply_drops_recolours_and_greys(tmp_path):
    _batch(tmp_path, [{"id": 1, "bad": [3], "loose": [], "recolor": [2], "missed": [[1000, 500]], "skip": False}])
    st = apply(tmp_path, "b", "rX")
    assert st["written"] == 1 and st["removed"] == 1 and st["recoloured"] == 1 and st["greyed"] == 1
    labs = read_labels(tmp_path / "labels/detect/rX/m1/000010.txt")
    assert sorted(c for c, *_ in labs) == [0, 0, 2]          # robot 1, robot 2 now red, bumper of robot 1 only
    img = cv2.imread(str(tmp_path / "labels/detect/rX_images/m1/000010.jpg"))
    assert abs(int(img[500, 1000, 0]) - GREY) < 6 and abs(int(img[150, 150, 0]) - 200) < 6


def test_seeded_images_scored_and_left_out(tmp_path):
    key = {"2": {"kind": "add", "xyxy": [700, 100, 800, 200]}}
    _batch(tmp_path, [{"id": 1, "bad": [], "loose": [], "recolor": [], "missed": [], "skip": False},
                      {"id": 2, "bad": [3], "loose": [], "recolor": [], "missed": [], "skip": False}], key)
    st = apply(tmp_path, "b", "rX")
    assert st["seeds"] == {"add": {"caught": 1, "of": 1}} and st["written"] == 1


def test_remove_seed_caught_by_missed_point():
    items = {1: {"robots": []}}
    key = {1: {"kind": "remove", "xyxy": [100, 100, 200, 180]}}
    assert score_seeds(items, key, {1: {"missed": [[160, 150]]}})["remove"]["caught"] == 1
    assert score_seeds(items, key, {1: {"missed": [[600, 150]]}})["remove"]["caught"] == 0


def test_render_margin():
    out = render(np.zeros((720, 1280, 3), np.uint8), [{"n": 1, "cls": 1, "xyxy": [10, 10, 50, 50]}])
    assert out.shape == (720 + MARGIN, 1280 + MARGIN, 3)


def test_fix_and_add(tmp_path):
    _batch(tmp_path, [{"id": 1, "bad": [], "loose": [1, 3], "recolor": [], "fix": {"1": [110, 120, 190, 200]},
                       "add": [["blue", 900, 300, 980, 380]], "missed": [], "skip": False}])
    st = apply(tmp_path, "b", "rX")
    assert st["fixed"] == 1 and st["added"] == 1 and st["greyed"] == 1
    labs = read_labels(tmp_path / "labels/detect/rX/m1/000010.txt")
    robots = sorted((c, round(x * 1280), round(y * 720)) for c, x, y, *_ in labs if c < 2)
    assert robots == [(0, 150, 160), (1, 450, 150), (1, 940, 340)]
    img = cv2.imread(str(tmp_path / "labels/detect/rX_images/m1/000010.jpg"))
    assert abs(int(img[150, 750, 0]) - GREY) < 6           # loose box 3 without a fix: greyed


def test_apply_double_keeps_agreed_and_greys_disputed(tmp_path):
    from frctrack.detection.review import apply_double
    root = _batch(tmp_path, [])
    a = {"id": 1, "bad": [], "loose": [], "recolor": [], "fix": {"1": [100, 100, 200, 200]}, "add": [], "missed": [], "skip": False}
    b = {"id": 1, "bad": [3], "loose": [], "recolor": [], "fix": {"1": [104, 100, 204, 200]}, "add": [["red", 1000, 500, 1060, 560]], "missed": [], "skip": False}
    (root / "va").mkdir(); (root / "vb").mkdir()
    (root / "va" / "a.jsonl").write_text(json.dumps(a)); (root / "vb" / "b.jsonl").write_text(json.dumps(b))
    st = apply_double(tmp_path, "b", "tX", ("va", "vb"))
    assert st["written"] == 1 and st["gt_boxes"] == 2           # robot 1 (averaged) and robot 2
    labs = read_labels(tmp_path / "labels/detect/tX/m1/000010.txt")
    assert sorted(round(x * 1280) for _, x, *_ in labs) == [152, 450]
    img = cv2.imread(str(tmp_path / "labels/detect/tX_images/m1/000010.jpg"))
    assert abs(int(img[530, 1030, 0]) - GREY) < 6               # robot only reviewer b added: ignored
    assert abs(int(img[150, 750, 0]) - GREY) < 6                # robot 3, bad for b only: ignored


def test_fuse_boxes_scores_agreement_higher():
    from frctrack.detection.infer import fuse_boxes

    a = (np.array([[100, 100, 200, 200.0], [500, 100, 600, 200.0]]), np.array([0.9, 0.8]), np.array([0, 2]))
    b = (np.array([[104, 100, 204, 200.0], [300, 300, 380, 380.0]]), np.array([0.7, 0.6]), np.array([0, 1]))
    xy, cf, cl = fuse_boxes([a, b])
    robots = sorted(zip(cf[cl != 2], xy[cl != 2][:, 0]), reverse=True)
    assert abs(robots[0][0] - 0.8) < 1e-6 and 100 < robots[0][1] < 104     # both models: (0.9 + 0.7) / 2, box in between
    assert abs(robots[1][0] - 0.3) < 1e-6                                    # only model b: 0.6 / 2
    assert list(cl[cl == 2]) == [2] and abs(cf[cl == 2][0] - 0.4) < 1e-6    # the bumper only model a saw
