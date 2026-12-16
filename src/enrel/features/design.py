"""Assemble the 66 model inputs, in the fixed order the fitted models expect."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from enrel.data.schema import TARGET
from enrel.features.availability import FORECAST_DAYS, DailyArrays, ForecastWindow
from enrel.features.calendar_terms import calendar_features, evening_indicator
from enrel.features.fuel import fuel_features
from enrel.features.price_history import price_history_features
from enrel.features.profiles import profile_features, supplied_inputs

FIRST_ORIGIN_DAY = 28   # price_two_weeks and the 56-day input statistics need four weeks of history


@dataclass(frozen=True)
class OriginFeatures:
    """Inputs for the 48 target hours of one task."""

    frame: pd.DataFrame
    basic_columns: list   # the 20 inputs of the basic model; the first columns of frame


def origin_features(arrays, window):
    if window.origin_day < FIRST_ORIGIN_DAY or not window.fits_inside(arrays):
        raise ValueError(f"Origin day {window.origin_day} lacks the history or target days the features need.")
    basic = {}
    for group in (calendar_features, fuel_features, price_history_features, supplied_inputs):
        basic.update(group(arrays, window))
    columns = dict(basic)
    columns.update(profile_features(arrays, window))
    columns.update(evening_indicator(window))
    frame = pd.DataFrame(columns).astype(float)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Non-finite features at origin day {window.origin_day}: check the inputs.")
    return OriginFeatures(frame, list(basic))


@dataclass(frozen=True)
class FeatureTable:
    """Features of every completed historical task, one row per target hour."""

    features: pd.DataFrame
    basic_columns: list
    origin_days: np.ndarray
    hour_indices: np.ndarray
    targets: np.ndarray

    def training_rows(self, cutoff_day, window_days):
        # Tasks that start within the window and finish before the cutoff day.
        first_origin = max(FIRST_ORIGIN_DAY, cutoff_day - window_days)
        last_origin = cutoff_day - FORECAST_DAYS
        return (self.origin_days >= first_origin) & (self.origin_days <= last_origin)

    def for_origin(self, origin_day):
        rows = self.origin_days == origin_day
        return OriginFeatures(self.features.loc[rows].reset_index(drop=True), self.basic_columns)


def build_feature_table(history):
    arrays = DailyArrays.from_frame(history)
    last_origin = arrays.day_count - FORECAST_DAYS
    frames, origins, hour_indices = [], [], []
    basic_columns = None
    for origin_day in range(FIRST_ORIGIN_DAY, last_origin + 1):
        window = ForecastWindow(origin_day)
        task = origin_features(arrays, window)
        frames.append(task.frame)
        origins.append(np.full(len(task.frame), origin_day))
        hour_indices.append(window.first_hour_index + np.arange(len(task.frame)))
        basic_columns = task.basic_columns
    hour_indices = np.concatenate(hour_indices)
    return FeatureTable(
        features=pd.concat(frames, ignore_index=True),
        basic_columns=basic_columns,
        origin_days=np.concatenate(origins),
        hour_indices=hour_indices,
        targets=history[TARGET].to_numpy()[hour_indices],
    )
