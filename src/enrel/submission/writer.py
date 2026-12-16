"""Turn a task forecast into the organizer's submission format, with checks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from enrel.data.schema import LOWER_BOUND, POINT_FORECAST, SUBMISSION_COLUMNS, TIME_COLUMNS, UPPER_BOUND

SUBMISSION_FILE = "submission.csv"
METADATA_FILE = "metadata.json"


class SubmissionError(ValueError):
    pass


def build_submission(future_inputs, forecast, lower, upper):
    submission = future_inputs[TIME_COLUMNS].reset_index(drop=True).assign(
        **{POINT_FORECAST: forecast, LOWER_BOUND: lower, UPPER_BOUND: upper})
    _check_values(submission)
    return submission[SUBMISSION_COLUMNS]


def check_matches_template(submission, template):
    if list(template.columns) != SUBMISSION_COLUMNS:
        raise SubmissionError(f"Template columns {list(template.columns)} differ from {SUBMISSION_COLUMNS}.")
    if not np.array_equal(template[TIME_COLUMNS].to_numpy(), submission[TIME_COLUMNS].to_numpy()):
        raise SubmissionError("Template hours differ from the forecast hours.")


def write_submission(submission, directory, metadata):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    submission.to_csv(directory / SUBMISSION_FILE, index=False)
    (directory / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return directory / SUBMISSION_FILE


def _check_values(submission):
    values = submission[[POINT_FORECAST, LOWER_BOUND, UPPER_BOUND]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise SubmissionError("Forecasts and bounds must be finite.")
    if (submission[LOWER_BOUND] > submission[UPPER_BOUND]).any():
        raise SubmissionError("A lower bound exceeds its upper bound.")
