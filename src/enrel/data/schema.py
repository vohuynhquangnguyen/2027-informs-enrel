"""Column names used by the organizer files."""

TIME_COLUMNS = ["week", "weekday", "hour"]
TARGET = "lmp"
FUEL = "fuel_price"
EXOGENOUS = ["load_local", "load_system", "solar_local", "solar_system"]

HISTORY_COLUMNS = TIME_COLUMNS + [TARGET] + EXOGENOUS + [FUEL]
FUTURE_COLUMNS = TIME_COLUMNS + EXOGENOUS
UNKNOWN_IN_FUTURE = [TARGET, FUEL]

POINT_FORECAST = "point forecast"
LOWER_BOUND = "lower bound"
UPPER_BOUND = "upper bound"
SUBMISSION_COLUMNS = TIME_COLUMNS + [POINT_FORECAST, LOWER_BOUND, UPPER_BOUND]
