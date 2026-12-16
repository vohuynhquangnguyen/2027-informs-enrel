"""The interface every forecasting model implements."""
from abc import ABC, abstractmethod


class Forecaster(ABC):
    @abstractmethod
    def fit(self, table, cutoff_day):
        """Learn from the completed tasks in `table` that finish before `cutoff_day`."""

    @abstractmethod
    def predict(self, origin_features):
        """Return 48 point forecasts for the task described by `origin_features`."""
