"""Build a forecaster from its configuration file in configs/models/."""
from enrel.models.averaged import AveragedForecaster
from enrel.models.baselines import RepeatLastDay, SameHoursLastWeek
from enrel.models.price_scales import AbsolutePriceScale, FuelRelativeScale
from enrel.models.xgboost_blend import BlendSettings, RecencyWeightedBlend

PRICE_SCALES = {"absolute": AbsolutePriceScale, "fuel_relative": FuelRelativeScale}


def build_forecaster(model_name, catalog):
    """`catalog.model_config(name)` returns the parsed YAML of configs/models/<name>.yaml."""
    config = catalog.model_config(model_name)
    return _BUILDERS[config["kind"]](config, catalog)


def _build_repeat_last_day(config, catalog):
    return RepeatLastDay()


def _build_same_hours_last_week(config, catalog):
    return SameHoursLastWeek()


def _build_blend(config, catalog):
    settings = BlendSettings(
        training_window_days=config["training_window_days"],
        recent_half_life_days=config["recent_half_life_days"],
        recent_share=config["recent_share"],
        seed=config["seed"],
        xgboost=dict(config["xgboost"]),
    )
    return RecencyWeightedBlend(settings, PRICE_SCALES[config["price_scale"]]())


def _build_average(config, catalog):
    return AveragedForecaster([build_forecaster(member, catalog) for member in config["members"]])


_BUILDERS = {
    "repeat_last_day": _build_repeat_last_day,
    "same_hours_last_week": _build_same_hours_last_week,
    "recency_weighted_blend": _build_blend,
    "average": _build_average,
}
