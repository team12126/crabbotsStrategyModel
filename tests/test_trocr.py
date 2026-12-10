"""The transformer reader's scoring, loading and training data (no model download, no GPU)."""
import random

import cv2
import numpy as np
import pandas as pd
import torch

from frctrack.identity import ocr, renumber, train_trocr, trocr


def _reader(lls):
    r = trocr.TrOcrReader.__new__(trocr.TrOcrReader)
    r.log_likelihoods = lambda crops, strings: [np.asarray(lls[i], float) for i in range(len(crops))]
    return r


def test_scores_are_probabilities_over_candidates_and_quality_is_the_best_likelihood_per_token():
    crop = np.zeros((20, 60, 3), np.uint8)
    (p, q), (p2, q2) = _reader([np.log([0.8, 0.1, 0.1]), [-20.0, -21.0, -22.0]]).score_batch(
        [crop, crop], [[254, 1114, 27], [254, 1114, 27]])
    assert np.allclose(p, [0.8, 0.1, 0.1]) and abs(q - 0.8 ** 0.25) < 1e-9   # 254: three digits and the end mark
    # a crop the model answers "unreadable" for: candidates may still differ, but all are very unlikely
    assert p2.argmax() == 0 and q2 < 0.01


def test_no_crops_no_reads():
    assert _reader([]).score_batch([], []) == []


def test_pixels_are_square_rgb_and_normalised_to_unit_range():
    crop = np.zeros((20, 60, 3), np.uint8)
    crop[..., 0] = 255                                            # blue in BGR
    px = trocr.pixels(crop)
    assert px.shape == (trocr.SIZE, trocr.SIZE, 3) and px[0, 0].tolist() == [0, 0, 255]
    x = trocr.normalise(torch.from_numpy(px[None]))
    assert x.shape == (1, 3, trocr.SIZE, trocr.SIZE) and float(x.min()) == -1.0 and float(x.max()) == 1.0


class _Tokenizer:
    bos_token_id, pad_token_id, eos_token_id = 0, 1, 2

    def convert_tokens_to_ids(self, c):
        return 10 + "0123456789?".index(c)


def test_numbers_are_encoded_one_token_per_digit():
    assert trocr.encode(_Tokenizer(), ["254", "?"]).tolist() == [[0, 12, 15, 14, 2], [0, 20, 2, 1, 1]]


def test_teacher_forcing_inputs_are_shifted_behind_the_start_token():
    assert trocr.shifted(torch.tensor([[0, 7, 9, 2]]), start=2).tolist() == [[2, 0, 7, 9]]


def test_load_reader_picks_the_model_kind_from_the_folder(tmp_path, monkeypatch):
    assert ocr.load_reader(tmp_path / "none") is None
    crnn = tmp_path / "crnn"
    crnn.mkdir()
    torch.save(ocr.CRNN().state_dict(), crnn / "best.pt")
    assert isinstance(ocr.load_reader(crnn, device="cpu"), ocr.OcrModel)
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text("{}")
    monkeypatch.setattr(trocr, "TrOcrReader", lambda path, device="cuda": ("transformer", path.name))
    assert ocr.load_reader(tmp_path / "transformer") == ("transformer", "transformer")


def _write(labels, subdir, rows):
    (labels / subdir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"crop_path": f"{m}/{subdir}_{i}.jpg", "team": t, "match_key": m, "alliance_teams": "[1, 2, 3]",
                   "source": subdir} for i, (m, t) in enumerate(rows)]).to_parquet(labels / subdir / "a.parquet")


def test_training_rows_split_by_match_and_repeat_unreadable_crops(tmp_path):
    val = train_trocr.VAL_MATCHES[0]
    _write(tmp_path, "manual", [("m1", 1), ("m2", 2), (val, 3), ("held", 1)])
    _write(tmp_path, "extra", [("m3", 2)])
    _write(tmp_path, "unreadable", [("m1", 0)] * 20 + [("held", 0)])
    tr, va = train_trocr.training_rows(tmp_path, {"held"}, neg_repeat=3)
    assert "held" not in set(tr.match_key) | set(va.match_key)
    assert val not in set(tr.match_key[tr.team > 0]) and val in set(va.match_key)
    assert (va.team == 0).sum() == 3 and (tr.team == 0).sum() == 3 * 17
    assert not set(tr.crop_path) & set(va.crop_path)


def test_training_rows_limit_any_one_robot_and_add_repainted_crops(tmp_path):
    val = train_trocr.VAL_MATCHES[0]
    _write(tmp_path, "manual", [("m1", 1)] * 8 + [("m1", 2)] * 2)
    _write(tmp_path, "unreadable", [("m1", 0)] * 10)
    _write(tmp_path, "renumbered", [("m1", 7)] * 6 + [("held", 8), (val, 9)])
    painted = pd.read_parquet(tmp_path / "renumbered" / "a.parquet")
    painted["crop_path"] = "painted_" + painted.crop_path
    painted["source_team"] = 1
    painted.to_parquet(tmp_path / "renumbered" / "a.parquet")
    tr, va = train_trocr.training_rows(tmp_path, {"held"}, neg_repeat=1, per_robot=3)
    counts = tr.team.value_counts()
    assert counts[1] == 3 and counts[2] == 2 and counts[7] == 3
    assert not {8, 9} & set(tr.team) and not {7, 8, 9} & set(va.team)


def test_synthetic_bumpers_are_labelled_with_their_number_or_unreadable():
    fonts = train_trocr._fonts()
    labels = []
    for seed in range(40):
        img, label = train_trocr.synth(random.Random(seed), fonts)
        assert img.dtype == np.uint8 and img.ndim == 3 and 16 <= img.shape[0] <= 56 and img.shape[1] >= 12
        assert label == trocr.UNREADABLE or label.isdigit()
        labels.append(label)
    assert trocr.UNREADABLE in labels and any(x.isdigit() for x in labels)
    assert np.array_equal(train_trocr.synth(random.Random(1), fonts)[0], train_trocr.synth(random.Random(1), fonts)[0])


def _bumper(number="4321"):
    """A red bumper band with a white number on grey carpet, the size of a real crop."""
    img = np.full((44, 110, 3), 120, np.uint8)
    img[10:36, 5:105] = (40, 35, 200)
    cv2.putText(img, number, (24, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)
    return img


def test_repainting_replaces_the_number_and_leaves_the_rest():
    img = _bumper()
    out = renumber.renumber(img, "987", train_trocr._fonts(), random.Random(0))
    assert out is not None and out.shape == img.shape
    change = np.abs(out.astype(int) - img.astype(int)).sum(axis=2)
    assert change[14:34, 28:80].mean() > 40          # the number changed
    assert change[:8].mean() < 20                    # the carpet above did not (only noise)


def test_repainting_needs_a_number():
    plain = _bumper("")
    assert renumber.renumber(plain, "987", train_trocr._fonts(), random.Random(0)) is None


def test_a_repainted_crop_is_kept_only_when_read_as_the_new_number():
    assert renumber.accept("987", "987", "4321") and renumber.accept("98", "987", "4321")
    assert not renumber.accept("4321", "987", "4321") and not renumber.accept("9874321", "987", "4321")

