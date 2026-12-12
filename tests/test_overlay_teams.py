"""Reading the six teams of a match off the broadcast scoreboard: the voting over the frames read."""
from frctrack.ingest.overlay_teams import vote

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
