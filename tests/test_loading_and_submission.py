import numpy as np
import pandas as pd
import pytest

from enrel.data.loading import InputFileError, append_future_inputs, load_future_inputs, load_history
from enrel.data.schema import FUTURE_COLUMNS, HISTORY_COLUMNS, SUBMISSION_COLUMNS
from enrel.submission.writer import SubmissionError, build_submission, check_matches_template

HISTORY_DAYS = 130


@pytest.fixture
def files(tmp_path, make_history):
    full = make_history(HISTORY_DAYS + 2)
    cutoff = HISTORY_DAYS * 24
    full.iloc[:cutoff][HISTORY_COLUMNS].to_csv(tmp_path / "train.csv", index=False)
    full.iloc[cutoff:][FUTURE_COLUMNS].to_csv(tmp_path / "test.csv", index=False)
    return tmp_path


def test_history_rejects_a_missing_column(files):
    pd.read_csv(files / "train.csv").drop(columns="fuel_price").to_csv(files / "broken.csv", index=False)
    with pytest.raises(InputFileError):
        load_history(files / "broken.csv")


def test_future_inputs_reject_supplied_prices(files):
    pd.read_csv(files / "test.csv").assign(lmp=1.0).to_csv(files / "leaky.csv", index=False)
    with pytest.raises(InputFileError):
        load_future_inputs(files / "leaky.csv")


def test_future_prices_are_unknown_after_appending(files):
    combined = append_future_inputs(load_history(files / "train.csv"), load_future_inputs(files / "test.csv"))
    assert combined.lmp.iloc[-48:].isna().all()


def test_submission_uses_the_organizer_columns(files):
    future = load_future_inputs(files / "test.csv")
    submission = build_submission(future, np.ones(48), np.zeros(48), np.full(48, 2.0))
    assert list(submission.columns) == SUBMISSION_COLUMNS


def test_submission_rejects_an_inverted_interval(files):
    future = load_future_inputs(files / "test.csv")
    with pytest.raises(SubmissionError):
        build_submission(future, np.ones(48), np.full(48, 2.0), np.zeros(48))


def test_submission_rejects_a_template_for_other_hours(files):
    future = load_future_inputs(files / "test.csv")
    submission = build_submission(future, np.ones(48), np.zeros(48), np.full(48, 2.0))
    shifted = submission.assign(hour=(submission.hour + 1) % 24)
    with pytest.raises(SubmissionError):
        check_matches_template(submission, shifted)
