"""Load the YAML files in configs/ into typed settings."""
from dataclasses import dataclass
from pathlib import Path

import yaml

from enrel.evaluation.backtest import BacktestSettings
from enrel.intervals.conformal import IntervalSettings


@dataclass(frozen=True)
class ContestRules:
    forecast_days: int
    interval_alpha: float
    extreme_quantiles: tuple
    threshold_window_hours: int


@dataclass(frozen=True)
class ProjectSettings:
    rules: ContestRules
    intervals: IntervalSettings
    backtest: BacktestSettings


class ConfigCatalog:
    """Reads configs/default.yaml and configs/models/<name>.yaml from one directory."""

    def __init__(self, directory):
        self._directory = Path(directory)

    def project_settings(self):
        raw = self._read(self._directory / "default.yaml")
        contest, intervals, backtest = raw["contest"], raw["intervals"], raw["backtest"]
        return ProjectSettings(
            rules=ContestRules(
                forecast_days=contest["forecast_days"],
                interval_alpha=contest["interval_alpha"],
                extreme_quantiles=tuple(contest["extreme_quantiles"]),
                threshold_window_hours=contest["threshold_window_hours"],
            ),
            intervals=IntervalSettings(alpha=contest["interval_alpha"], **intervals),
            backtest=BacktestSettings(
                first_origin_day=backtest["first_origin_day"],
                last_origin_day=backtest["last_origin_day"],
                origin_stride_days=backtest["origin_stride_days"],
                report_windows={name: tuple(weeks) for name, weeks in backtest["report_windows"].items()},
            ),
        )

    def model_config(self, name):
        return self._read(self._directory / "models" / f"{name}.yaml")

    def model_names(self):
        return sorted(path.stem for path in (self._directory / "models").glob("*.yaml"))

    @staticmethod
    def _read(path):
        with open(path, encoding="utf-8") as handle:
            return yaml.safe_load(handle)
