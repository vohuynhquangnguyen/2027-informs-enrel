"""Hand-calculated cases for the four contest metrics."""
import pytest

from enrel.evaluation.metrics import (extreme_f1, interval_coverage, mean_absolute_error, root_mean_squared_error,
                                      winkler_score)

ALPHA = 0.10


def test_mean_absolute_error():
    assert mean_absolute_error([0.0, 3.0, -2.0], [0.0, 2.0, -1.0]) == pytest.approx(2 / 3)


def test_root_mean_squared_error():
    assert root_mean_squared_error([0.0, 3.0], [0.0, 1.0]) == pytest.approx(2 ** 0.5)


def test_winkler_inside_the_interval_is_its_width():
    assert winkler_score([2.4], [1.5], [3.0], ALPHA) == pytest.approx(1.5)


def test_winkler_adds_twenty_times_the_miss():
    assert winkler_score([3.4], [1.5], [3.0], ALPHA) == pytest.approx(9.5)


def test_f1_is_one_when_every_extreme_is_flagged_and_nothing_else():
    assert extreme_f1([0.0, 5.0, 2.0], [-1.0, 6.0, 2.0], 1.0, 4.0) == 1.0


def test_f1_is_zero_when_nothing_is_flagged():
    assert extreme_f1([0.0, 5.0], [2.0, 2.0], 1.0, 4.0) == 0.0


def test_f1_counts_misses_and_false_alarms():
    # one hit, one miss, one false alarm: 2 / (2 + 1 + 1)
    assert extreme_f1([0.0, 5.0, 2.0], [0.0, 2.0, 6.0], 1.0, 4.0) == pytest.approx(0.5)


def test_interval_coverage():
    assert interval_coverage([1.0, 5.0], [0.0, 0.0], [2.0, 2.0]) == 0.5
