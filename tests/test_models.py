import numpy as np
import pandas as pd

from enrel.data.calendar import HOURS_PER_DAY
from enrel.features.availability import DailyArrays, ForecastWindow
from enrel.features.design import origin_features
from enrel.models.averaged import AveragedForecaster
from enrel.models.baselines import RepeatLastDay
from enrel.models.base import Forecaster
from enrel.models.price_scales import FuelRelativeScale

ORIGIN_DAY = 40


class ConstantForecaster(Forecaster):
    def __init__(self, value):
        self._value = value

    def fit(self, table, cutoff_day):
        pass

    def predict(self, origin_features):
        return np.full(48, self._value)


def test_repeat_last_day_returns_the_last_known_day_twice(history):
    task = origin_features(DailyArrays.from_frame(history), ForecastWindow(ORIGIN_DAY))
    last_day = history.lmp.to_numpy()[(ORIGIN_DAY - 1) * HOURS_PER_DAY:ORIGIN_DAY * HOURS_PER_DAY]
    assert np.array_equal(RepeatLastDay().predict(task), np.tile(last_day, 2))


def test_fuel_relative_scale_round_trips():
    features = pd.DataFrame({"fuel_last": [4.0, 5.0]})
    scale = FuelRelativeScale()
    assert np.allclose(scale.decode(scale.encode(np.array([2.0, 3.0]), features), features), [2.0, 3.0])


def test_fuel_relative_forecast_moves_with_fuel():
    lower_fuel = pd.DataFrame({"fuel_last": [4.0]})
    assert FuelRelativeScale().decode(np.array([0.5]), lower_fuel)[0] == 2.0


def test_averaged_forecaster_takes_the_mean():
    averaged = AveragedForecaster([ConstantForecaster(1.0), ConstantForecaster(3.0)])
    assert np.allclose(averaged.predict(None), 2.0)
