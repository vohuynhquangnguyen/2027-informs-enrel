# Submissions

One folder per contest task, holding exactly what was sent to the organizers:

- `submission.csv`: week, weekday, hour, point forecast, lower bound, upper bound (48 rows).
- `metadata.json`: the model and its configuration, SHA-256 hashes of the input files, the git commit and whether the working tree had uncommitted changes, package versions and the time it was made.

Both files are written by `scripts/forecast_task.py`. Commit them right after submitting, from a clean working tree, so every submission can be traced to the code that made it.
