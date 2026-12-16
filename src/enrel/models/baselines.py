"""Persistence baselines: no fitting, past prices only."""
from enrel.models.base import Forecaster


class RepeatLastDay(Forecaster):
    """The last known day's 24 prices, for both forecast days."""

    def fit(self, table, cutoff_day):
        pass

    def predict(self, origin_features):
        return origin_features.frame["price_last_day"].to_numpy()


class SameHoursLastWeek(Forecaster):
    """The prices at the same hours one week before each forecast day."""

    def fit(self, table, cutoff_day):
        pass

    def predict(self, origin_features):
        return origin_features.frame["price_last_week"].to_numpy()
