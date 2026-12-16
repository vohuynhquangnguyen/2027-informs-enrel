"""Past prices, always indexed from the last known day.

"The same hour yesterday" would leak day-1 prices into day-2 targets, so both forecast
days use the same hour of the last known day.
"""
import numpy as np

from enrel.data.calendar import DAYS_PER_WEEK
from enrel.features.availability import FORECAST_HOURS


def price_history_features(arrays, window):
    prices = arrays.prices
    last_day = window.last_known_day
    hours = window.hours
    target_days = window.target_days
    last_week = prices[window.origin_day - DAYS_PER_WEEK:window.origin_day].ravel()
    return {
        "price_last_day": prices[last_day, hours],
        "price_previous_day": prices[last_day - 1, hours],
        "price_last_week": prices[target_days - DAYS_PER_WEEK, hours],
        "price_two_weeks": prices[target_days - 2 * DAYS_PER_WEEK, hours],
        "price_recent_mean": np.full(FORECAST_HOURS, last_week.mean()),
        "price_recent_std": np.full(FORECAST_HOURS, last_week.std()),
        "price_last_day_mean": np.full(FORECAST_HOURS, prices[last_day].mean()),
    }
