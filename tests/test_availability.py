"""Leakage guards: features may read prices and fuel only from before the forecast starts."""
import numpy as np

from enrel.data.calendar import HOURS_PER_DAY
from enrel.features.availability import DailyArrays, ForecastWindow
from enrel.features.design import build_feature_table, origin_features

ORIGIN_DAY = 40


def features_after_overwriting_from(history, column, value):
    changed = history.copy()
    changed.loc[changed.day_index >= ORIGIN_DAY, column] = value
    return origin_features(DailyArrays.from_frame(changed), ForecastWindow(ORIGIN_DAY)).frame


def original_features(history):
    return origin_features(DailyArrays.from_frame(history), ForecastWindow(ORIGIN_DAY)).frame


def test_features_ignore_prices_from_the_origin_day_on(history):
    assert features_after_overwriting_from(history, "lmp", 999.0).equals(original_features(history))


def test_features_ignore_fuel_from_the_origin_day_on(history):
    assert features_after_overwriting_from(history, "fuel_price", -999.0).equals(original_features(history))


def test_second_forecast_day_uses_the_last_known_day_prices(history):
    last_known_prices = history.lmp.to_numpy()[(ORIGIN_DAY - 1) * HOURS_PER_DAY:ORIGIN_DAY * HOURS_PER_DAY]
    second_day = original_features(history).price_last_day.to_numpy()[HOURS_PER_DAY:]
    assert np.array_equal(second_day, last_known_prices)


def test_there_are_66_features(history):
    assert original_features(history).shape[1] == 66


def test_the_basic_model_uses_the_first_20_features(history):
    task = origin_features(DailyArrays.from_frame(history), ForecastWindow(ORIGIN_DAY))
    assert task.basic_columns == list(task.frame.columns[:20])


def test_training_rows_finish_before_the_cutoff(history):
    table = build_feature_table(history)
    rows = table.training_rows(cutoff_day=ORIGIN_DAY, window_days=364)
    assert table.hour_indices[rows].max() < ORIGIN_DAY * HOURS_PER_DAY
