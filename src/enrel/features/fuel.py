"""Fuel enters only as its last observed value: the forecast days' fuel price is unknown."""
import numpy as np

from enrel.features.availability import FORECAST_HOURS


def fuel_features(arrays, window):
    last_observed = arrays.fuel[window.last_known_day, -1]
    return {"fuel_last": np.full(FORECAST_HOURS, last_observed)}
