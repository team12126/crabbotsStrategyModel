import numpy as np
import pytest

from frctrack.config import ClockConfig, SeasonConfig
from frctrack.ingest.match_clock import ClockError, estimate_clock, parse_display

SEASON = SeasonConfig(has_alliance_bumpers=True, has_bumper_numbers=True, typical_resolution=720,
                      camera_style="broadcast", auto_s=20, teleop_s=140)


def synth_reads(start=8.0, pause=4.7, fps=1.5, misreads=0, seed=0):
    """Overlay display (ceil of remaining seconds) sampled at `fps`, frozen before the match and
    during the pause, like the 2026 FIRST overlay."""
    rng = np.random.default_rng(seed)
    tele = start + SEASON.auto_s + pause
    reads = []
    for t in np.arange(0, tele + SEASON.teleop_s + 10, 1 / fps):
        if t < start:
            d = SEASON.auto_s
        elif t < start + SEASON.auto_s:
            d = np.ceil(SEASON.auto_s - (t - start))
        elif t < tele:
            d = SEASON.teleop_s
        elif t < tele + SEASON.teleop_s:
            d = np.ceil(SEASON.teleop_s - (t - tele))
        else:
            d = 0
        reads.append((float(t), float(d)))
    for i in rng.choice(len(reads), misreads, replace=False):
        reads[i] = (reads[i][0], float(rng.integers(1, 140)))
    return reads, tele


@pytest.mark.parametrize("start,pause", [(8.0, 4.7), (0.4, 3.0), (31.2, 5.5)])
def test_clock_recovers_start_and_teleop(start, pause):
    reads, tele = synth_reads(start, pause, misreads=8)
    c = estimate_clock(reads, SEASON, ClockConfig())
    assert c.auto_start_s == pytest.approx(start, abs=0.6)
    assert c.teleop_start_s == pytest.approx(tele, abs=0.6)
    assert c.period(start + 5) == "auto" and c.period(tele + 5) == "teleop"
    assert c.period(start - 1) == "pre" and c.period(tele + SEASON.teleop_s + 2) == "post"
    assert c.match_time(tele + 10) == pytest.approx(SEASON.auto_s + 10, abs=0.6)


def test_clock_without_auto_reads_falls_back_on_pause():
    reads, tele = synth_reads(8.0, 4.7)
    reads = [r for r in reads if r[0] > tele]                   # video starts in teleop
    c = estimate_clock(reads, SEASON, ClockConfig())
    assert c.teleop_start_s == pytest.approx(tele, abs=0.6)
    assert c.auto_start_s < c.teleop_start_s - SEASON.auto_s


def test_clock_needs_reads():
    with pytest.raises(ClockError):
        estimate_clock([(1.0, 20.0), (2.0, 19.0)], SEASON, ClockConfig())


def test_parse_display():
    assert parse_display("2:15") == 135 and parse_display("0:07") == 7 and parse_display("215") == 135
    assert parse_display(":20") is None and parse_display("1:75") is None
