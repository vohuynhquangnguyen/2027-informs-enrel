"""An equal-weight average of other forecasters."""
import numpy as np

from enrel.models.base import Forecaster


class AveragedForecaster(Forecaster):
    def __init__(self, members):
        self._members = members

    def fit(self, table, cutoff_day):
        for member in self._members:
            member.fit(table, cutoff_day)

    def predict(self, origin_features):
        return np.mean([member.predict(origin_features) for member in self._members], axis=0)
