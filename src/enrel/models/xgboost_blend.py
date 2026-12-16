"""The team's blend of a basic XGBoost model and a recency-weighted XGBoost model."""
from dataclasses import dataclass

from xgboost import XGBRegressor

from enrel.models.base import Forecaster


@dataclass(frozen=True)
class BlendSettings:
    training_window_days: int
    recent_half_life_days: float
    recent_share: float
    seed: int
    xgboost: dict


class RecencyWeightedBlend(Forecaster):
    """(1 - share) x basic model on 20 inputs + share x recency-weighted model on all 66 inputs."""

    def __init__(self, settings, price_scale):
        self._settings = settings
        self._price_scale = price_scale
        self._basic_model = None
        self._recent_model = None

    def fit(self, table, cutoff_day):
        rows = table.training_rows(cutoff_day, self._settings.training_window_days)
        features = table.features.loc[rows]
        targets = self._price_scale.encode(table.targets[rows], features)
        weights = self._recency_weights(table.origin_days[rows], cutoff_day)
        self._basic_model = self._new_regressor().fit(features[table.basic_columns].to_numpy(), targets)
        self._recent_model = self._new_regressor().fit(features.to_numpy(), targets, sample_weight=weights)

    def predict(self, origin_features):
        frame = origin_features.frame
        basic = self._basic_model.predict(frame[origin_features.basic_columns].to_numpy()).astype(float)
        recent = self._recent_model.predict(frame.to_numpy()).astype(float)
        share = self._settings.recent_share
        return self._price_scale.decode((1 - share) * basic + share * recent, frame)

    def _recency_weights(self, origin_days, cutoff_day):
        age_days = cutoff_day - origin_days
        return 2.0 ** (-age_days / self._settings.recent_half_life_days)

    def _new_regressor(self):
        return XGBRegressor(**self._settings.xgboost, objective="reg:squarederror", random_state=self._settings.seed)
