"""Read organizer files and reject anything the forecasting code cannot handle safely."""
import numpy as np
import pandas as pd

from enrel.data.calendar import HOURS_PER_DAY, add_time_indices
from enrel.data.schema import FUTURE_COLUMNS, HISTORY_COLUMNS, TIME_COLUMNS, UNKNOWN_IN_FUTURE

# Features need 28 days of history and the model needs completed training tasks after that.
MIN_HISTORY_DAYS = 126
FUTURE_HOURS = 48


class InputFileError(ValueError):
    pass


def load_history(path):
    """A training file: complete days from week 1, Sunday 00:00, with every column filled."""
    frame = _read_validated(path, HISTORY_COLUMNS)
    if frame.hour_index.iloc[0] != 0:
        raise InputFileError(f"{path}: history must start at week 1, Sunday 00:00.")
    if len(frame) % HOURS_PER_DAY:
        raise InputFileError(f"{path}: history must end at 23:00 of its last day.")
    if len(frame) < MIN_HISTORY_DAYS * HOURS_PER_DAY:
        raise InputFileError(f"{path}: at least {MIN_HISTORY_DAYS} days of history are needed.")
    return frame


def load_future_inputs(path):
    """A test file: the 48 forecast hours with their supplied load and solar values."""
    raw = pd.read_csv(path)
    _reject_supplied_unknowns(raw, path)
    frame = _read_validated(path, FUTURE_COLUMNS, raw)
    if len(frame) != FUTURE_HOURS or frame.hour.iloc[0] != 0:
        raise InputFileError(f"{path}: expected {FUTURE_HOURS} consecutive hours starting at 00:00.")
    return frame


def append_future_inputs(history, future):
    """History followed by the forecast hours, whose price and fuel stay unknown (NaN)."""
    if future.hour_index.iloc[0] != len(history):
        raise InputFileError("The forecast hours must start right after the last history hour.")
    future = future.assign(**{column: np.nan for column in UNKNOWN_IN_FUTURE})
    return pd.concat([history, future[history.columns]], ignore_index=True)


def _read_validated(path, columns, raw=None):
    raw = pd.read_csv(path) if raw is None else raw
    missing = sorted(set(columns) - set(raw.columns))
    if missing:
        raise InputFileError(f"{path}: missing columns {missing}.")
    frame = raw[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all():
        raise InputFileError(f"{path}: every value must be present and finite.")
    frame = _with_integer_time_columns(frame, path)
    frame = add_time_indices(frame)
    _require_consecutive_hours(frame, path)
    return frame


def _reject_supplied_unknowns(raw, path):
    for column in UNKNOWN_IN_FUTURE:
        if column in raw and raw[column].notna().any():
            raise InputFileError(f"{path}: {column} must be blank for forecast hours.")


def _with_integer_time_columns(frame, path):
    for column in TIME_COLUMNS:
        if not np.equal(frame[column], np.floor(frame[column])).all():
            raise InputFileError(f"{path}: {column} must hold whole numbers.")
    frame = frame.astype({column: int for column in TIME_COLUMNS})
    valid = (frame.week >= 1) & frame.weekday.between(1, 7) & frame.hour.between(0, 23)
    if not valid.all():
        raise InputFileError(f"{path}: expected week >= 1, weekday 1 (Sunday) to 7, hour 0 to 23.")
    return frame


def _require_consecutive_hours(frame, path):
    steps = np.diff(frame.hour_index.to_numpy())
    if not np.all(steps == 1):
        raise InputFileError(f"{path}: hours must be unique and consecutive.")
