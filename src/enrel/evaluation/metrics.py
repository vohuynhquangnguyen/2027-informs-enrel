"""The four contest metrics, implemented once for every comparison in the project."""
import numpy as np


def mean_absolute_error(actual, forecast):
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(forecast))))


def root_mean_squared_error(actual, forecast):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(forecast)) ** 2)))


def outside_range(values, low, high):
    values = np.asarray(values)
    return (values < np.asarray(low)) | (values > np.asarray(high))


def extreme_f1(actual, forecast, low, high):
    """Pooled F1 of flagging extreme hours: a forecast flags an hour when it falls outside [low, high]."""
    is_extreme = outside_range(actual, low, high)
    is_flagged = outside_range(forecast, low, high)
    true_positives = np.sum(is_extreme & is_flagged)
    misses_and_false_alarms = np.sum(is_extreme ^ is_flagged)
    denominator = 2 * true_positives + misses_and_false_alarms
    return 0.0 if denominator == 0 else float(2 * true_positives / denominator)


def winkler_score(actual, lower, upper, alpha):
    actual, lower, upper = (np.asarray(values, dtype=float) for values in (actual, lower, upper))
    penalty = 2 / alpha
    missed_by = np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0)
    return float(np.mean(upper - lower + penalty * missed_by))


def interval_coverage(actual, lower, upper):
    actual = np.asarray(actual)
    return float(np.mean((actual >= np.asarray(lower)) & (actual <= np.asarray(upper))))


def score_forecasts(frame, alpha):
    """Scores of a frame with columns actual, forecast, lower, upper, threshold_low, threshold_high."""
    return {
        "MAE": mean_absolute_error(frame.actual, frame.forecast),
        "RMSE": root_mean_squared_error(frame.actual, frame.forecast),
        "F1": extreme_f1(frame.actual, frame.forecast, frame.threshold_low, frame.threshold_high),
        "Winkler": winkler_score(frame.actual, frame.lower, frame.upper, alpha),
        "coverage": interval_coverage(frame.actual, frame.lower, frame.upper),
        "mean_width": float(np.mean(frame.upper - frame.lower)),
        "bias": float(np.mean(frame.actual - frame.forecast)),
        "tasks": int(frame.origin_day.nunique()),
    }
