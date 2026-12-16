"""Calendar features of the target hours."""
import numpy as np

from enrel.data.calendar import DAYS_PER_YEAR, HOURS_PER_DAY, WEEKEND_DAYS

EVENING_HOURS = [17, 18, 19, 20, 21]


def calendar_features(arrays, window):
    hours = window.hours
    weekdays = arrays.weekdays[window.target_days]
    days = window.target_days
    return {
        "hour": hours,
        "weekday": weekdays,
        "weekend": np.isin(weekdays, WEEKEND_DAYS).astype(float),
        "lead": window.forecast_days,
        "hour_sin": np.sin(2 * np.pi * hours / HOURS_PER_DAY),
        "hour_cos": np.cos(2 * np.pi * hours / HOURS_PER_DAY),
        "annual_sin": np.sin(2 * np.pi * days / DAYS_PER_YEAR),
        "annual_cos": np.cos(2 * np.pi * days / DAYS_PER_YEAR),
    }


def evening_indicator(window):
    return {"evening": np.isin(window.hours, EVENING_HOURS).astype(float)}
