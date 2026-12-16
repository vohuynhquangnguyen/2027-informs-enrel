"""Replay historical tasks exactly as they would have run live.

Each task's forecast uses only data before its origin day. Models are refit at the first
task of each calendar week, and each task's errors enter the interval archive only after
its forecast is made.
"""
from dataclasses import dataclass

import pandas as pd

from enrel.data.calendar import week_of_day
from enrel.data.schema import TARGET
from enrel.evaluation.metrics import score_forecasts
from enrel.evaluation.thresholds import thresholds_before
from enrel.features.availability import ForecastWindow
from enrel.intervals.conformal import ResidualArchive

TASK_COLUMNS = ["week", "weekday", "hour", "day_index", "hour_index"]


@dataclass(frozen=True)
class BacktestSettings:
    first_origin_day: int
    last_origin_day: int
    origin_stride_days: int
    report_windows: dict    # name -> (first week, last week), inclusive

    def origin_days(self):
        return range(self.first_origin_day, self.last_origin_day + 1, self.origin_stride_days)


@dataclass(frozen=True)
class ReplayResult:
    predictions: pd.DataFrame
    archive: ResidualArchive


def replay_tasks(forecaster, history, table, origin_days, rules, interval_settings):
    archive = ResidualArchive(interval_settings)
    prices = history[TARGET].to_numpy()
    fitted_week = None
    tasks = []
    for origin_day in origin_days:
        if week_of_day(origin_day) != fitted_week:
            forecaster.fit(table, origin_day)
            fitted_week = week_of_day(origin_day)
        tasks.append(_forecast_one_task(forecaster, history, prices, table, origin_day, rules, archive))
    return ReplayResult(pd.concat(tasks, ignore_index=True), archive)


def _forecast_one_task(forecaster, history, prices, table, origin_day, rules, archive):
    window = ForecastWindow(origin_day)
    forecast = forecaster.predict(table.for_origin(origin_day))
    lower, upper = archive.interval(forecast, window.hours, window.forecast_days)
    thresholds = thresholds_before(prices, window.first_hour_index, rules.threshold_window_hours,
                                   rules.extreme_quantiles)
    task = history.iloc[window.first_hour_index:window.first_hour_index + len(forecast)][TASK_COLUMNS].copy()
    actual = prices[task.hour_index.to_numpy()]
    task = task.assign(origin_day=origin_day, forecast_day=window.forecast_days, actual=actual, forecast=forecast,
                       lower=lower, upper=upper, threshold_low=thresholds.low, threshold_high=thresholds.high)
    archive.record(actual, forecast)
    return task


def score_windows(predictions, windows, alpha):
    """One row of scores per named window of task weeks."""
    task_weeks = week_of_day(predictions.origin_day)
    rows = []
    for name, (first_week, last_week) in windows.items():
        in_window = predictions[(task_weeks >= first_week) & (task_weeks <= last_week)]
        rows.append({"window": name, "weeks": f"{first_week}-{last_week}", **score_forecasts(in_window, alpha)})
    return pd.DataFrame(rows)
