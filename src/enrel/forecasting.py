"""Forecast one live contest task: the 48 hours after the end of a training file."""
from dataclasses import dataclass

import numpy as np

from enrel.data.calendar import HOURS_PER_DAY, week_of_day
from enrel.data.loading import append_future_inputs
from enrel.evaluation.backtest import replay_tasks
from enrel.features.availability import FORECAST_DAYS, DailyArrays, ForecastWindow
from enrel.features.design import FIRST_ORIGIN_DAY, build_feature_table, origin_features

CALIBRATION_STRIDE_DAYS = 2   # same task spacing as the backtest
REPLAY_MARGIN_TASKS = 7       # extra replayed tasks so the archive is full after weekly refits line up


@dataclass(frozen=True)
class TaskForecast:
    origin_day: int
    forecast: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    calibration_origin_days: list


def forecast_next_task(forecaster, history, future_inputs, rules, interval_settings):
    """Calibrate intervals on recent replayed tasks, refit at the cutoff, then forecast."""
    table = build_feature_table(history)
    cutoff_day = len(history) // HOURS_PER_DAY   # first forecast day = the day after the history ends
    replay_origins = calibration_replay_origins(cutoff_day, interval_settings.calibration_tasks)
    replay = replay_tasks(forecaster, history, table, replay_origins, rules, interval_settings)

    forecaster.fit(table, cutoff_day)
    window = ForecastWindow(cutoff_day)
    arrays = DailyArrays.from_frame(append_future_inputs(history, future_inputs))
    forecast = forecaster.predict(origin_features(arrays, window))
    lower, upper = replay.archive.interval(forecast, window.hours, window.forecast_days)
    used_origins = list(replay_origins)[-interval_settings.calibration_tasks:]
    return TaskForecast(cutoff_day, forecast, lower, upper, used_origins)


def calibration_replay_origins(cutoff_day, calibration_tasks):
    """Completed tasks to replay before the cutoff, starting at the first task of a calendar week."""
    last_complete_origin = cutoff_day - FORECAST_DAYS
    candidates = list(range(FIRST_ORIGIN_DAY, last_complete_origin + 1, CALIBRATION_STRIDE_DAYS))
    candidates = candidates[-(calibration_tasks + REPLAY_MARGIN_TASKS):]
    start = candidates[0]
    while start - CALIBRATION_STRIDE_DAYS >= FIRST_ORIGIN_DAY and \
            week_of_day(start - CALIBRATION_STRIDE_DAYS) == week_of_day(start):
        start -= CALIBRATION_STRIDE_DAYS
    return range(start, candidates[-1] + 1, CALIBRATION_STRIDE_DAYS)
