import numpy as np
import pytest

from enrel.evaluation.thresholds import thresholds_before
from enrel.features.availability import ForecastWindow
from enrel.intervals.conformal import ResidualArchive

WINDOW = ForecastWindow(origin_day=30)
FORECAST = np.full(48, 2.0)


def test_empty_archive_uses_the_initial_half_width(interval_settings):
    lower, _ = ResidualArchive(interval_settings).interval(FORECAST, WINDOW.hours, WINDOW.forecast_days)
    assert np.allclose(lower, 0.5)


def test_constant_past_errors_set_the_half_width(interval_settings):
    archive = ResidualArchive(interval_settings, past_errors=[np.full(48, 0.3)] * 10)
    _, upper = archive.interval(FORECAST, WINDOW.hours, WINDOW.forecast_days)
    assert np.allclose(upper, 2.3)


def test_archive_keeps_only_the_most_recent_tasks(interval_settings):
    old_and_new = [np.full(48, 5.0)] * 10 + [np.full(48, 0.3)] * interval_settings.calibration_tasks
    archive = ResidualArchive(interval_settings, past_errors=old_and_new)
    _, upper = archive.interval(FORECAST, WINDOW.hours, WINDOW.forecast_days)
    assert np.allclose(upper, 2.3)


def test_thresholds_ignore_prices_from_the_forecast_start():
    prices = np.concatenate([np.arange(168.0), np.full(48, 1000.0)])
    thresholds = thresholds_before(prices, 168, 168, (0.05, 0.95))
    assert thresholds.high == pytest.approx(np.quantile(np.arange(168.0), 0.95))
