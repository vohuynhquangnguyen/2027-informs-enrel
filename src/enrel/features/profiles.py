"""Features of the supplied load and solar inputs, which are known for the forecast days."""
from dataclasses import dataclass

import numpy as np

from enrel.data.calendar import DAYS_PER_WEEK
from enrel.data.schema import EXOGENOUS
from enrel.features.availability import FORECAST_DAYS

STANDARDIZATION_DAYS = 56     # recent window for means, scales and usual-weekday profiles
MIN_SCALE = 0.01              # keeps standardization finite for a flat input
DAY_PARTS = {"morning": slice(6, 10), "midday": slice(10, 16), "evening": slice(17, 22)}


def supplied_inputs(arrays, window):
    values = arrays.exogenous[window.target_days, window.hours]
    return {name: values[:, j] for j, name in enumerate(EXOGENOUS)}


def profile_features(arrays, window):
    standardized = _standardize(arrays, window)
    columns = {}
    for j, name in enumerate(EXOGENOUS):
        columns.update(_single_input_features(arrays.exogenous[:, :, j], window, name, standardized.values[:, j],
                                              standardized.scale[j]))
    columns.update(_balance_features(standardized.values))
    return columns


@dataclass(frozen=True)
class _Standardized:
    values: np.ndarray   # target hours x inputs
    scale: np.ndarray    # one scale per input


def _standardize(arrays, window):
    # A slice (not an index array) keeps numpy's summation order, so results match the
    # team's original code to the last bit and the fitted trees reproduce exactly.
    recent_days = slice(max(0, window.origin_day - STANDARDIZATION_DAYS), window.origin_day)
    recent = arrays.exogenous[recent_days].reshape(-1, len(EXOGENOUS))
    mean = recent.mean(0)
    scale = np.maximum(recent.std(0), MIN_SCALE)
    values = (arrays.exogenous[window.target_days, window.hours] - mean) / scale
    return _Standardized(values, scale)


def _recent_days(window):
    return np.arange(max(0, window.origin_day - STANDARDIZATION_DAYS), window.origin_day)


def _single_input_features(series, window, name, standardized_values, scale):
    target_values = series[window.target_days, window.hours]
    forecast_hours_in_order = series[window.origin_day:window.origin_day + FORECAST_DAYS].ravel()
    day_profiles = series[window.target_days]
    columns = {
        f"{name}_z": standardized_values,
        f"{name}_change": target_values - series[window.last_known_day, window.hours],
        f"{name}_ramp": np.concatenate([[0.0], np.diff(forecast_hours_in_order)]),
        f"{name}_day_mean": day_profiles.mean(1),
        f"{name}_day_max": day_profiles.max(1),
        f"{name}_day_range": np.ptp(day_profiles, axis=1),
    }
    for part, hours in DAY_PARTS.items():
        columns[f"{name}_{part}"] = day_profiles[:, hours].mean(1)
    columns[f"{name}_weekday_anomaly"] = (target_values - _usual_weekday_profile(series, window)) / scale
    return columns


def _usual_weekday_profile(series, window):
    # For each target day: the average profile of the same weekday over the recent window.
    usual = np.zeros(len(window.target_days))
    recent = _recent_days(window)
    for target_day in np.unique(window.target_days):
        same_weekday = recent[recent % DAYS_PER_WEEK == target_day % DAYS_PER_WEEK]
        usual[window.target_days == target_day] = series[same_weekday].mean(0)
    return usual


def _balance_features(z):
    # Dimensionless indicators of demand left after solar, not physical net load in MW.
    load_local, load_system, solar_local, solar_system = (z[:, j] for j in range(len(EXOGENOUS)))
    return {
        "local_load_solar_balance": load_local - solar_local,
        "system_load_solar_balance": load_system - solar_system,
        "local_load_solar_interaction": load_local * solar_local,
        "system_load_solar_interaction": load_system * solar_system,
        "local_system_load_gap": load_local - load_system,
    }
