# 2027 INFORMS ENRE Energy Analytics Challenge

Code for the INFORMS ENRE 2026-27 Energy Analytics Challenge (PG&E and Amperon). Each contest task gives two years of hourly history and asks for the next 48 hourly locational marginal prices (LMP), each with a 90% prediction interval. Forecasts are ranked equally on MAE, RMSE, F1 for extreme hours, and the Winkler interval score.

## Contest timeline

| Date | Event |
| --- | --- |
| Nov 17, 2026 to Jan 11, 2027 | Model building on `train.csv` |
| Tuesdays Jan 12, 19, 26 and Feb 2, 2027 | Task 1 to 4 released (new train file, test file, sample submission) |
| The following Monday, 11:59 pm ET | Forecast for that task due |
| Feb 15, 2027, 11:59 pm ET | Methods report (at most 10 pages) and final code with a detailed README |

## Current models

Backtest on the team's protocol: a 48-hour task every second day, history strictly before each task, models refit weekly, intervals calibrated on the previous 42 tasks. The team chose models on weeks 65-84 and reports weeks 85-104; weeks 97-104 are the most recent and closest in season to the contest.

| Model (`configs/models/`) | Window | MAE | RMSE | F1 | Winkler | Coverage |
| --- | --- | --- | --- | --- | --- | --- |
| `blend_recent_50` (current) | weeks 65-84 | 0.291 | 0.401 | 0.710 | 1.873 | 94.4% |
| | weeks 85-104 | 0.285 | 0.375 | 0.576 | 1.629 | 88.7% |
| | weeks 97-104 | 0.297 | 0.388 | 0.487 | 1.641 | 87.2% |
| `fuel_relative_blend` | weeks 65-84 | 0.301 | 0.414 | 0.711 | 1.912 | 93.4% |
| | weeks 85-104 | 0.288 | 0.377 | 0.600 | 1.627 | 89.3% |
| | weeks 97-104 | 0.284 | 0.373 | 0.550 | 1.586 | 88.8% |
| `fuel_hedged_blend` | weeks 65-84 | 0.293 | 0.403 | 0.712 | 1.874 | 93.8% |
| | weeks 85-104 | 0.282 | 0.371 | 0.593 | 1.605 | 89.2% |
| | weeks 97-104 | 0.284 | 0.374 | 0.536 | 1.592 | 88.2% |
| `repeat_last_day` | weeks 85-104 | 0.411 | 0.562 | 0.341 | 2.410 | 90.3% |
| `same_hours_last_week` | weeks 85-104 | 0.508 | 0.674 | 0.309 | 2.958 | 90.3% |

These numbers come from Linux. XGBoost gives slightly different trees on different operating systems, so the team's Windows run scored 0.288 / 0.379 / 0.570 / 1.632 for `blend_recent_50` on weeks 85-104. Treat differences below about 0.005 in MAE or 0.01 in Winkler as ties.

`blend_recent_50` is the team's frozen model. `fuel_relative_blend` learns price divided by the last fuel price, so a fall in fuel carries straight into the forecast. It helps in the recent low-fuel weeks but is worse in summer. `fuel_hedged_blend` averages the two. Neither alternative has been through the team's selection procedure yet.

## Setup

Python 3.12 or later. From the repository root:

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,notebooks]"
pytest
```

The pinned versions in `pyproject.toml` are the ones used for the recorded results. With a newer scikit-learn, XGBoost 3.0.2 cannot save models, so install into a fresh environment.

The organizers' files are not in this repository. Put them under `data/raw/` as described in [`data/README.md`](data/README.md).

## Everyday commands

Backtest a model and score it on the windows in `configs/default.yaml` (about a minute per XGBoost model):

```
python scripts/run_backtest.py --model blend_recent_50
```

Rehearse a contest task on history (week 104, Wednesday-Thursday), then forecast it:

```
python scripts/make_rehearsal_task.py --last-week 104 --last-weekday 3
python scripts/forecast_task.py --task rehearsal_w104_d3 --model blend_recent_50 --submissions-dir outputs/rehearsals
```

Forecast a real task once its files are in `data/raw/task_01/`:

```
python scripts/forecast_task.py --task task_01 --model blend_recent_50
```

This writes `submissions/task_01/submission.csv` in the organizers' format, checked against their template, and `metadata.json` recording the model, its configuration, the input file hashes, the git commit and package versions. Commit both after submitting.

## How a forecast is made

1. **Load and check the files** (`enrel.data.loading`). The history must be complete hours from week 1, Sunday 00:00; the test file must hold the 48 following hours, with `lmp` and `fuel_price` blank.
2. **Build features for every past task** (`enrel.features`). For a task whose history ends on day *o - 1*, prices and fuel come only from days before *o*; load and solar come from the forecast days too, because the organizers supply them. Both forecast days use the same hour of the last known day as their latest price, so Thursday never sees Wednesday's unknown prices. There are 66 features: 20 for the basic model plus 46 transformations of load and solar.
3. **Calibrate the interval** (`enrel.intervals`). The model replays the last 42 completed tasks before the cutoff. Each hour's half-width is a 90% quantile of their absolute errors, taken from the same forecast day and 6-hour block.
4. **Refit at the cutoff and forecast** (`enrel.models`, `enrel.forecasting`). The blend averages an XGBoost model on the 20 basic features with an XGBoost model on all 66, whose training examples lose half their weight every 56 days.
5. **Write the submission** (`enrel.submission`) with its provenance record.

The backtest (`enrel.evaluation.backtest`) runs steps 2-4 for each historical task in turn. The scoring code (`enrel.evaluation.metrics`, `enrel.evaluation.thresholds`) is the single implementation of the four contest metrics and the official extreme-hour thresholds (5th and 95th percentiles of the previous 168 hours).

## Adding a model

1. Write a class with `fit(table, cutoff_day)` and `predict(origin_features)` (see `enrel.models.base.Forecaster`).
2. Register a builder for its `kind` in `enrel.models.registry`.
3. Add `configs/models/<name>.yaml` and run `scripts/run_backtest.py --model <name>`.

Nothing else changes: backtests, intervals, scoring and submissions work the same for every model.

## Repository layout

```
configs/            contest rules, evaluation windows, one file per model
data/               organizer files (not committed); see data/README.md
src/enrel/
  data/             loading and validation, time indices, column names
  features/         what is known at forecast time, and the 66 features
  models/           forecaster interface, baselines, XGBoost blend, price scales
  intervals/        interval calibration from past errors
  evaluation/       contest metrics, extreme-hour thresholds, backtest
  submission/       organizer-format output and checks
  forecasting.py    one live task, start to finish
scripts/            command-line entry points
notebooks/          01_eda.ipynb: consolidated exploratory analysis
tests/              unit tests on synthetic data, including leakage checks
submissions/        what was sent for each task, with its metadata
reports/            methods report and its figures
outputs/            generated files (not committed)
```

## Reproducibility

- Port of the team's November 2026 code: on the same machine and package versions it reproduces the team's `forecast.py` backtest (7,392 hourly forecasts and interval bounds) and deployment forecasts exactly.
- Results depend slightly on the operating system, as noted above. Within one machine, runs repeat exactly.
- The notebook is committed without outputs, because it displays rows of the organizers' data; run it locally.

## Known limitations

- The loader expects every training file to start at week 1, Sunday 00:00, as the November file does. If a task file starts elsewhere, `load_history` stops with an error, and the time indexing in `enrel.data.calendar` needs a small change.
- In the most recent weeks, when fuel fell to its lowest level, the current model has over-forecast by about 0.17 on average. See the fuel-relative models above.
