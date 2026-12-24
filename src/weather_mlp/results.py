"""Storage and summaries of the results of single runs.

A run is one variant of an experiment trained with one seed. Its files are kept
in the directory ``<results>/<experiment>/<variant>/seed_<k>``.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import tomli_w

CONFIG_FILE = "config.toml"
META_FILE = "meta.json"
METRICS_FILE = "metrics.json"
HISTORY_FILE = "history.csv"
PREDICTIONS_FILE = "predictions.csv.gz"

RUN_LEVELS = ["experiment", "variant", "seed"]
INFO_COLUMNS = ["n_parameters", "best_epoch", "git_commit", "git_dirty"]


def run_dir(results_dir: Path, experiment: str, variant: str, seed: int | None) -> Path:
    """Return the directory of one run; deterministic runs are stored as seed 0."""
    return Path(results_dir) / experiment / variant / f"seed_{seed or 0}"


def save_run(
    directory: Path,
    config: dict,
    meta: dict,
    metrics: dict[str, dict],
    predictions: pd.DataFrame,
    history: pd.DataFrame | None = None,
) -> None:
    """Write the configuration, metadata, metrics and predictions of one run.

    ``metrics`` maps split names to metric values. ``predictions`` has the
    columns ``split``, ``output`` (``temperature`` or ``wind``), ``target`` and
    ``prediction`` and is indexed by (city, date of day ``O``). ``history`` has
    one row per training epoch and is only given for models trained in epochs.
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / CONFIG_FILE).write_text(tomli_w.dumps(config), encoding="utf-8")
    for name, content in ((META_FILE, meta), (METRICS_FILE, metrics)):
        text = json.dumps(content, indent=2)
        (directory / name).write_text(text + "\n", encoding="utf-8")
    predictions.to_csv(directory / PREDICTIONS_FILE)
    if history is not None:
        history.to_csv(directory / HISTORY_FILE)


def load_predictions(directory: Path) -> pd.DataFrame:
    """Read the predictions of one run written by :func:`save_run`."""
    return pd.read_csv(
        directory / PREDICTIONS_FILE,
        index_col=["city", "date"],
        parse_dates=["date"],
    )


def load_history(directory: Path) -> pd.DataFrame:
    """Read the training history of one run, one row per epoch."""
    return pd.read_csv(directory / HISTORY_FILE, index_col="epoch")


def find_runs(results_dir: Path, experiment: str) -> dict[tuple[str, int], Path]:
    """Return the directories of all runs of an experiment by (variant, seed)."""
    root = Path(results_dir) / experiment
    runs = {
        (path.parent.parent.name, int(path.parent.name.removeprefix("seed_"))): (
            path.parent
        )
        for path in root.glob(f"*/seed_*/{METRICS_FILE}")
    }
    if not runs:
        raise FileNotFoundError(f"No results of experiment {experiment!r} in {root}")
    return dict(sorted(runs.items()))


def load_metrics(
    results_dir: Path, experiments: Sequence[str], split: str = "val"
) -> pd.DataFrame:
    """Return the metrics of all runs of the experiments on one split.

    The result has one row per (experiment, variant, seed) and one column per
    metric, followed by the number of parameters, the best epoch and the program
    version. Values that do not exist for a run are missing.
    """
    rows = []
    for experiment in experiments:
        for (variant, seed), directory in find_runs(results_dir, experiment).items():
            metrics = json.loads((directory / METRICS_FILE).read_text("utf-8"))
            meta = json.loads((directory / META_FILE).read_text("utf-8"))
            if split not in metrics:
                continue
            rows.append(
                dict(zip(RUN_LEVELS, (experiment, variant, seed), strict=True))
                | metrics[split]
                | {name: meta.get(name) for name in INFO_COLUMNS}
            )
    if not rows:
        raise ValueError(f"No run has metrics of the split {split!r}")
    frame = pd.DataFrame(rows).set_index(RUN_LEVELS)
    return frame[[c for c in frame if c not in INFO_COLUMNS] + INFO_COLUMNS]


def summarize_metrics(runs: pd.DataFrame) -> pd.DataFrame:
    """Return the mean and standard deviation over seeds for every variant.

    The columns are ``runs`` (number of seeds), ``n_parameters``, and
    ``<metric>_mean`` and ``<metric>_std`` for every metric and the best epoch.
    The sample standard deviation is missing for a single run.
    """
    groups = runs.groupby(level=["experiment", "variant"], sort=False)
    summary = {"runs": groups.size(), "n_parameters": groups["n_parameters"].first()}
    metrics = [c for c in runs if c not in INFO_COLUMNS]
    for name in [*metrics, "best_epoch"]:
        values = runs[name].astype(float).groupby(level=[0, 1], sort=False)
        summary[f"{name}_mean"] = values.mean()
        summary[f"{name}_std"] = values.std()
    return pd.DataFrame(summary)
