"""Cut a historical task out of a training file, in the same format as a contest task.

    python scripts/make_rehearsal_task.py --last-week 104 --last-weekday 3

Writes data/raw/rehearsal_w104_d3/ with train.csv (history to 23:00 of the given day),
test.csv (the next 48 hours' load and solar), sample_submission.csv, and actuals.csv,
so scripts/forecast_task.py can be rehearsed and scored before the real tasks arrive.
"""
import argparse
from pathlib import Path

from enrel.data.calendar import DAYS_PER_WEEK, HOURS_PER_DAY
from enrel.data.loading import load_history
from enrel.data.schema import FUTURE_COLUMNS, HISTORY_COLUMNS, SUBMISSION_COLUMNS, TARGET, TIME_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]
FORECAST_HOURS = 2 * HOURS_PER_DAY
TUESDAY = 3


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--last-week", type=int, required=True)
    parser.add_argument("--last-weekday", type=int, default=TUESDAY, help="1 = Sunday ... 7 = Saturday")
    parser.add_argument("--source", type=Path, default=REPO_ROOT / "data" / "raw" / "initial" / "train.csv")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    full_history = load_history(arguments.source)
    last_day = (arguments.last_week - 1) * DAYS_PER_WEEK + arguments.last_weekday - 1
    cutoff_hour = (last_day + 1) * HOURS_PER_DAY
    if cutoff_hour + FORECAST_HOURS > len(full_history):
        raise SystemExit("The source file does not contain the 48 hours after that day.")

    forecast_hours = full_history.iloc[cutoff_hour:cutoff_hour + FORECAST_HOURS]
    task_dir = REPO_ROOT / "data" / "raw" / f"rehearsal_w{arguments.last_week}_d{arguments.last_weekday}"
    task_dir.mkdir(parents=True, exist_ok=True)
    full_history.iloc[:cutoff_hour][HISTORY_COLUMNS].to_csv(task_dir / "train.csv", index=False)
    forecast_hours[FUTURE_COLUMNS].to_csv(task_dir / "test.csv", index=False)
    forecast_hours[TIME_COLUMNS].reindex(columns=SUBMISSION_COLUMNS).to_csv(task_dir / "sample_submission.csv",
                                                                            index=False)
    forecast_hours[TIME_COLUMNS + [TARGET]].to_csv(task_dir / "actuals.csv", index=False)
    print(f"Wrote {task_dir}")


if __name__ == "__main__":
    main()
