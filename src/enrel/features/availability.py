"""What is known when a forecast is made.

A task with origin day o has history up to 23:00 on day o - 1 and forecasts days o and o + 1.
Prices and fuel may only be read from days before o; load and solar are supplied for the
forecast days too. Every feature module reads data through these two objects, and
tests/test_availability.py checks that changing prices or fuel from day o onward leaves
the features unchanged.
"""
from dataclasses import dataclass

import numpy as np

from enrel.data.calendar import HOURS_PER_DAY
from enrel.data.schema import EXOGENOUS, FUEL, TARGET

FORECAST_DAYS = 2
FORECAST_HOURS = FORECAST_DAYS * HOURS_PER_DAY


@dataclass(frozen=True)
class DailyArrays:
    """The hourly series reshaped to one row per day."""

    prices: np.ndarray      # days x 24
    fuel: np.ndarray        # days x 24 (one value per day, repeated)
    exogenous: np.ndarray   # days x 24 x len(EXOGENOUS)
    weekdays: np.ndarray    # days

    @classmethod
    def from_frame(cls, frame):
        return cls(
            prices=frame[TARGET].to_numpy().reshape(-1, HOURS_PER_DAY),
            fuel=frame[FUEL].to_numpy().reshape(-1, HOURS_PER_DAY),
            exogenous=frame[EXOGENOUS].to_numpy().reshape(-1, HOURS_PER_DAY, len(EXOGENOUS)),
            weekdays=frame.weekday.to_numpy()[::HOURS_PER_DAY],
        )

    @property
    def day_count(self):
        return len(self.prices)


@dataclass(frozen=True)
class ForecastWindow:
    """The 48 target hours of the task whose first forecast day is origin_day."""

    origin_day: int

    @property
    def last_known_day(self):
        return self.origin_day - 1

    @property
    def target_days(self):
        return np.repeat(np.arange(self.origin_day, self.origin_day + FORECAST_DAYS), HOURS_PER_DAY)

    @property
    def hours(self):
        return np.tile(np.arange(HOURS_PER_DAY), FORECAST_DAYS)

    @property
    def forecast_days(self):
        # 1 for the first forecast day, 2 for the second
        return self.target_days - self.origin_day + 1

    @property
    def first_hour_index(self):
        return self.origin_day * HOURS_PER_DAY

    def fits_inside(self, arrays):
        return self.origin_day + FORECAST_DAYS <= arrays.day_count
