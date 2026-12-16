"""Prediction intervals from the absolute errors of recent completed tasks.

For each target hour, the half-width is a finite-sample 90% quantile of past absolute
errors from the same forecast day and 6-hour block. Errors are recorded only after a task
is complete, so an interval never uses the outcome it is predicting.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IntervalSettings:
    alpha: float
    calibration_tasks: int
    block_hours: int
    min_group_size: int
    initial_half_width: float


class ResidualArchive:
    def __init__(self, settings, past_errors=()):
        self._settings = settings
        self._errors = [np.asarray(errors, dtype=float) for errors in past_errors]

    def record(self, actual, forecast):
        self._errors.append(np.abs(np.asarray(actual) - np.asarray(forecast)))

    def recent_errors(self):
        return np.array(self._errors[-self._settings.calibration_tasks:])

    def interval(self, forecast, hours, forecast_days):
        if not self._errors:
            return forecast - self._settings.initial_half_width, forecast + self._settings.initial_half_width
        half_widths = self._half_widths(hours, forecast_days)
        return forecast - half_widths, forecast + half_widths

    def _half_widths(self, hours, forecast_days):
        recent = self._errors[-self._settings.calibration_tasks:]
        errors = np.concatenate(recent)
        past_days = np.tile(forecast_days, len(recent))
        past_blocks = np.tile(hours, len(recent)) // self._settings.block_hours
        half_widths = np.empty(len(hours))
        for j, (hour, day) in enumerate(zip(hours, forecast_days)):
            group = errors[(past_days == day) & (past_blocks == hour // self._settings.block_hours)]
            sample = group if len(group) >= self._settings.min_group_size else errors
            half_widths[j] = self._conformal_quantile(sample)
        return half_widths

    def _conformal_quantile(self, sample):
        # The ceil((n + 1)(1 - alpha)) / n level gives at least 1 - alpha coverage for exchangeable errors.
        level = min(1.0, np.ceil((len(sample) + 1) * (1 - self._settings.alpha)) / len(sample))
        return float(np.quantile(sample, level, method="higher"))
