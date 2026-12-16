"""Forecast one contest task and write the submission with a record of how it was made.

    python scripts/forecast_task.py --task task_01 --model blend_recent_50

Reads data/raw/<task>/{train.csv, test.csv, sample_submission.csv} and writes
submissions/<task>/{submission.csv, metadata.json}.
"""
import argparse
import hashlib
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from enrel.data.loading import load_future_inputs, load_history
from enrel.forecasting import forecast_next_task
from enrel.models.registry import build_forecaster
from enrel.settings import ConfigCatalog
from enrel.submission.writer import build_submission, check_matches_template, write_submission

REPO_ROOT = Path(__file__).resolve().parents[1]
THREAD_LIMIT = 4
RECORDED_PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost", "enrel"]


def parse_arguments(catalog):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, help="folder name under data/raw, e.g. task_01")
    parser.add_argument("--model", required=True, choices=catalog.model_names())
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--submissions-dir", type=Path, default=REPO_ROOT / "submissions")
    parser.add_argument("--train-file", default="train.csv")
    parser.add_argument("--test-file", default="test.csv")
    parser.add_argument("--template-file", default="sample_submission.csv")
    return parser.parse_args()


def main():
    catalog = ConfigCatalog(REPO_ROOT / "configs")
    arguments = parse_arguments(catalog)
    settings = catalog.project_settings()
    task_dir = arguments.data_dir / arguments.task
    paths = {role: task_dir / name for role, name in
             [("train", arguments.train_file), ("test", arguments.test_file), ("template", arguments.template_file)]}

    history = load_history(paths["train"])
    future_inputs = load_future_inputs(paths["test"])
    forecaster = build_forecaster(arguments.model, catalog)
    with threadpool_limits(limits=THREAD_LIMIT):
        task_forecast = forecast_next_task(forecaster, history, future_inputs, settings.rules, settings.intervals)

    submission = build_submission(future_inputs, task_forecast.forecast, task_forecast.lower, task_forecast.upper)
    check_matches_template(submission, pd.read_csv(paths["template"]))
    metadata = provenance(arguments, catalog, paths, task_forecast)
    written = write_submission(submission, arguments.submissions_dir / arguments.task, metadata)
    print(submission.round(3).to_string(index=False))
    print(f"Wrote {written}")


def provenance(arguments, catalog, paths, task_forecast):
    return {
        "task": arguments.task,
        "model": arguments.model,
        "model_config": catalog.model_config(arguments.model),
        "origin_day": task_forecast.origin_day,
        "calibration_origin_days": task_forecast.calibration_origin_days,
        "input_sha256": {role: sha256_of(path) for role, path in paths.items()},
        "git_commit": current_commit(),
        "git_uncommitted_changes": has_uncommitted_changes(),
        "package_versions": {name: version(name) for name in RECORDED_PACKAGES},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_commit():
    result = run_git("rev-parse", "--verify", "HEAD")
    return result.stdout.strip() if result.returncode == 0 else "unknown (no commit or not a git checkout)"


def has_uncommitted_changes():
    # A submission made from uncommitted code cannot be reproduced from the commit alone.
    result = run_git("status", "--porcelain", "--untracked-files=no")
    return result.returncode != 0 or bool(result.stdout.strip())


def run_git(*arguments):
    return subprocess.run(["git", *arguments], cwd=REPO_ROOT, capture_output=True, text=True)


if __name__ == "__main__":
    main()
