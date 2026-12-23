"""Storage of the results of single runs."""

import json
from pathlib import Path

import pandas as pd
import tomli_w

CONFIG_FILE = "config.toml"
META_FILE = "meta.json"
METRICS_FILE = "metrics.json"
PREDICTIONS_FILE = "predictions.csv.gz"


def run_dir(results_dir: Path, experiment: str, variant: str, seed: int | None) -> Path:
    """Return the directory of one run; deterministic runs are stored as seed 0."""
    return Path(results_dir) / experiment / variant / f"seed_{seed or 0}"


def save_run(
    directory: Path,
    config: dict,
    meta: dict,
    metrics: dict[str, dict],
    predictions: pd.DataFrame,
) -> None:
    """Write the configuration, metadata, metrics and predictions of one run.

    ``metrics`` maps split names to metric values. ``predictions`` has one row
    per window with the columns ``split``, ``target`` and ``prediction`` and is
    indexed by (city, date of day ``O``).
    """
    directory.mkdir(parents=True, exist_ok=True)
    (directory / CONFIG_FILE).write_text(tomli_w.dumps(config), encoding="utf-8")
    for name, content in ((META_FILE, meta), (METRICS_FILE, metrics)):
        text = json.dumps(content, indent=2)
        (directory / name).write_text(text + "\n", encoding="utf-8")
    predictions.to_csv(directory / PREDICTIONS_FILE)


def load_predictions(directory: Path) -> pd.DataFrame:
    """Read the predictions of one run written by :func:`save_run`."""
    return pd.read_csv(
        directory / PREDICTIONS_FILE,
        index_col=["city", "date"],
        parse_dates=["date"],
    )
