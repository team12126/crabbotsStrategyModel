"""Reading the six teams of a match off the broadcast scoreboard: the voting over the frames read."""
import numpy as np

from frctrack.ingest import overlay_teams
from frctrack.ingest.overlay_teams import read_frame, vote

BLUE, RED = (4646, 67, 1771), (6838, 3005, 75)


def _frame(blue=BLUE, red=RED, extra=(), colours=("blue", "red")):
    left = [(100 + 60 * i, n, colours[0]) for i, n in enumerate(blue)]
    right = [(800 + 60 * i, n, colours[1]) for i, n in enumerate(red)]
    return {"left": left + list(extra), "right": right}


def test_the_teams_that_keep_showing_up_are_the_alliances():
    frames = [_frame() for _ in range(8)]
    assert vote(frames) == {"blue": list(BLUE), "red": list(RED)}


def test_a_stray_number_in_a_frame_or_two_is_ignored():
    frames = [_frame(extra=[(500, 999, None)]) if i < 2 else _frame() for i in range(10)]
    assert vote(frames) == {"blue": list(BLUE), "red": list(RED)}


def test_a_team_missed_in_some_frames_is_still_found():
    frames = [_frame(blue=BLUE[:2]) if i % 3 == 0 else _frame() for i in range(9)]
    assert vote(frames)["blue"] == list(BLUE)


def test_the_colour_behind_the_digits_says_which_alliance_it_is():
    frames = [_frame(colours=("red", "blue")) for _ in range(6)]
    assert vote(frames) == {"red": list(BLUE), "blue": list(RED)}


def test_two_teams_on_a_side_is_not_enough_and_never_a_guess():
    assert vote([_frame(blue=BLUE[:2]) for _ in range(8)]) is None
    assert vote([_frame() for _ in range(2)]) is None            # too few frames to be sure
    assert vote([{"left": [], "right": []} for _ in range(8)]) is None


def test_the_same_number_on_both_sides_is_a_misread():
    assert vote([_frame(red=(4646, 3005, 75)) for _ in range(8)]) is None


def test_a_number_no_team_has_needs_to_be_read_nearly_every_time():
    seldom = [_frame(blue=(4646, 67, 31999)) if i < 5 else _frame() for i in range(10)]
    assert vote(seldom, known=set(BLUE + RED))["blue"] == list(BLUE)
    always = [_frame(blue=(4646, 67, 31999)) for _ in range(10)]
    assert vote(always, known=set(BLUE + RED))["blue"] == [4646, 67, 31999]


def test_two_numbers_read_about_equally_often_in_one_place_is_not_a_guess():
    flip = [_frame(blue=(4646, 67, 1771 if i % 2 else 1706)) for i in range(10)]
    assert vote(flip) is None


def test_a_constant_junk_digit_beside_the_real_places_is_not_a_team():
    junk = [_frame(extra=[(100 + 60 * 3, 8, "blue")]) for _ in range(8)]
    assert vote(junk) == {"blue": list(BLUE), "red": list(RED)}


def test_a_number_the_overlay_itself_shows_is_never_taken_for_a_team():
    junk = [_frame(blue=(4646, 67, 100)) for _ in range(10)]          # 100 beside the real numbers in every frame
    assert vote(junk) is None


class _Clock:
    _box = (602, 42, 678, 83)          # where the clock is in a 1280x720 picture


def _line(x, text, digit=0.58, height=30):
    """What the text reader returns for a line: its corners (in the magnified strip), the text and a confidence."""
    width = x + digit * len(text) * height
    return ([[x, 40], [width, 40], [width, 40 + height], [x, 40 + height]], text, 0.95)


def _read(monkeypatch, lines, known):
    monkeypatch.setattr(overlay_teams, "_ENGINE", lambda image, use_cls=False: (lines, None))
    return read_frame(_Clock, np.zeros((720, 1280, 3), np.uint8), known)


def test_numbers_beside_the_clock_are_read_left_and_right_of_it(monkeypatch):
    got = _read(monkeypatch, [_line(700, "3313"), _line(1560, "858")], {3313, 858})
    assert [n for _, n, _ in got["left"]] == [3313] and [n for _, n, _ in got["right"]] == [858]


def test_a_title_with_numbers_in_it_is_not_a_team(monkeypatch):
    # "Qualification 30 of 127" above the scoreboard: 127 is a team number too
    got = _read(monkeypatch, [_line(1390, "Qualification30of127", digit=0.6), _line(1560, "858")], {858, 127, 30})
    assert [n for _, n, _ in got["right"]] == [858]


def test_two_numbers_read_as_one_line_are_not_taken_for_a_team(monkeypatch):
    # "166 <logo> 67" read as "16667": 6667 is a team, but the line is wider than the cell of one team
    got = _read(monkeypatch, [_line(1700, "16667", digit=1.09), _line(1560, "858")], {858, 6667})
    assert [n for _, n, _ in got["right"]] == [858]


def test_a_logo_read_as_a_letter_before_the_number_does_not_hide_it(monkeypatch):
    got = _read(monkeypatch, [_line(1560, "9R1706", digit=0.62)], {1706})
    assert [n for _, n, _ in got["right"]] == [1706]
