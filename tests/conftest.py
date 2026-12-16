"""Synthetic data with the organizer schema, so tests run without the (uncommitted) contest files."""
import numpy as np
import pandas as pd
import pytest

from enrel.data.calendar import DAYS_PER_WEEK, HOURS_PER_DAY, add_time_indices
from enrel.data.schema import EXOGENOUS, HISTORY_COLUMNS
from enrel.intervals.conformal import IntervalSettings
from enrel.settings import ContestRules

SYNTHETIC_DAYS = 70
SEED = 7


def synthetic_history(days=SYNTHETIC_DAYS):
    rng = np.random.default_rng(SEED)
    hours = days * HOURS_PER_DAY
    index = np.arange(hours)
    day = index // HOURS_PER_DAY
    hour = index % HOURS_PER_DAY
    frame = pd.DataFrame({
        "week": day // DAYS_PER_WEEK + 1,
        "weekday": day % DAYS_PER_WEEK + 1,
        "hour": hour,
        "lmp": 2.5 + np.sin(2 * np.pi * hour / HOURS_PER_DAY) + rng.normal(0, 0.3, hours),
        "fuel_price": np.repeat(6 + rng.normal(0, 0.2, days).cumsum() * 0.1, HOURS_PER_DAY),
    })
    for name in EXOGENOUS:
        frame[name] = 5 + np.cos(2 * np.pi * hour / HOURS_PER_DAY) + rng.normal(0, 0.5, hours)
    return add_time_indices(frame[HISTORY_COLUMNS])


@pytest.fixture
def history():
    return synthetic_history()


@pytest.fixture
def make_history():
    return synthetic_history


@pytest.fixture
def rules():
    return ContestRules(forecast_days=2, interval_alpha=0.10, extreme_quantiles=(0.05, 0.95),
                        threshold_window_hours=168)


@pytest.fixture
def interval_settings():
    return IntervalSettings(alpha=0.10, calibration_tasks=42, block_hours=6, min_group_size=48,
                            initial_half_width=1.5)
