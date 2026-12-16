# Data

The organizers' files are not committed: this repository is public and the data were shared with registered teams only. Ask the team leader for them and place them like this:

```
data/
└── raw/
    ├── initial/            # files from the November 2026 release
    │   ├── train.csv
    │   └── sample_submission.csv
    ├── task_01/            # each Tuesday release, January 12 to February 2, 2027
    │   ├── train.csv       # history up to 23:00 of the day before the forecast
    │   ├── test.csv        # the 48 forecast hours: week, weekday, hour, load and solar
    │   └── sample_submission.csv
    ├── task_02/
    ├── task_03/
    └── task_04/
```

If a release uses other file names, keep them and pass `--train-file`, `--test-file` or `--template-file` to `scripts/forecast_task.py`.

`scripts/make_rehearsal_task.py` writes practice tasks cut from `initial/train.csv` into folders named `rehearsal_w<week>_d<weekday>`, with an extra `actuals.csv` for scoring.

## Columns

| Column | Meaning |
| --- | --- |
| `week` | 1, 2, ... from the start of the file |
| `weekday` | 1 = Sunday ... 7 = Saturday |
| `hour` | 0 to 23 |
| `lmp` | locational marginal price, the target (transformed scale) |
| `load_local`, `load_system`, `solar_local`, `solar_system` | supplied for the forecast hours too |
| `fuel_price` | one value per day; not supplied for the forecast hours |

All values are on the organizers' transformed scales.
