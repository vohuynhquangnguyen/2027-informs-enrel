"""The official extreme-hour thresholds: percentiles of the week before the forecast starts."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExtremeThresholds:
    low: float
    high: float


def thresholds_before(prices, first_forecast_hour, window_hours, quantiles):
    """Thresholds from the `window_hours` prices just before `first_forecast_hour`; fixed for the whole task."""
    previous_week = np.asarray(prices)[first_forecast_hour - window_hours:first_forecast_hour]
    low, high = np.quantile(previous_week, quantiles)
    return ExtremeThresholds(float(low), float(high))
