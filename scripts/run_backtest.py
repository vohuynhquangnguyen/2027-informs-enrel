"""Replay the configured historical tasks for one model and score them.

    python scripts/run_backtest.py --model blend_recent_50
"""
import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from enrel.data.loading import load_history
from enrel.evaluation.backtest import replay_tasks, score_windows
from enrel.features.design import build_feature_table
from enrel.models.registry import build_forecaster
from enrel.settings import ConfigCatalog

REPO_ROOT = Path(__file__).resolve().parents[1]
THREAD_LIMIT = 4   # matches the team's recorded runs


def parse_arguments(catalog):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=catalog.model_names())
    parser.add_argument("--history", type=Path, default=REPO_ROOT / "data" / "raw" / "initial" / "train.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "backtests")
    return parser.parse_args()


def main():
    catalog = ConfigCatalog(REPO_ROOT / "configs")
    arguments = parse_arguments(catalog)
    settings = catalog.project_settings()
    history = load_history(arguments.history)
    table = build_feature_table(history)
    forecaster = build_forecaster(arguments.model, catalog)

    with threadpool_limits(limits=THREAD_LIMIT):
        result = replay_tasks(forecaster, history, table, settings.backtest.origin_days(), settings.rules,
                              settings.intervals)

    scores = score_windows(result.predictions, settings.backtest.report_windows, settings.rules.interval_alpha)
    output = arguments.output / arguments.model
    output.mkdir(parents=True, exist_ok=True)
    result.predictions.to_csv(output / "hourly_predictions.csv", index=False)
    scores.to_csv(output / "scores.csv", index=False)
    print(scores.round(4).to_string(index=False))
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
