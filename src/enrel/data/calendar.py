"""Time units and the day/hour indices that all time arithmetic relies on."""

HOURS_PER_DAY = 24
DAYS_PER_WEEK = 7
HOURS_PER_WEEK = HOURS_PER_DAY * DAYS_PER_WEEK
DAYS_PER_YEAR = 365.25

SUNDAY, SATURDAY = 1, 7
WEEKEND_DAYS = (SUNDAY, SATURDAY)


def add_time_indices(frame):
    """Add day_index (0 = week 1, Sunday) and hour_index, and sort by time."""
    frame = frame.copy()
    frame["day_index"] = (frame.week - 1) * DAYS_PER_WEEK + frame.weekday - 1
    frame["hour_index"] = frame.day_index * HOURS_PER_DAY + frame.hour
    return frame.sort_values("hour_index").reset_index(drop=True)


def week_of_day(day_index):
    return day_index // DAYS_PER_WEEK + 1
