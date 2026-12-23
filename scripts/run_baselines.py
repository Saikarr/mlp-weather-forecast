"""Evaluate the reference predictors on the validation and test windows.

Every predictor is stored as one run: configuration, metadata, metrics and
predictions. The decision threshold of the wind predictors is chosen on the
validation split.

Usage:
    uv run python scripts/run_baselines.py [--data-dir data] [--results-dir results]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from weather_mlp.baselines import (
    SMOOTHING_DAYS,
    predict_temperature_climatology,
    predict_temperature_persistence,
    predict_wind_climatology,
    predict_wind_persistence,
)
from weather_mlp.daily import (
    DEFAULT_MIN_HOURS,
    TEMPERATURE_TARGET,
    WIND_TARGET,
    build_all_daily,
)
from weather_mlp.experiment import run_dir, save_run
from weather_mlp.metrics import temperature_metrics, wind_metrics, youden_threshold
from weather_mlp.reproducibility import run_metadata
from weather_mlp.windows import TARGET_LAG, build_windows, day_values

EXPERIMENT = "e00_baselines"
EVALUATED_SPLITS = ("val", "test")

# Variant name -> (task, prediction function, parameters stored in the config).
BASELINES = {
    "temp_persistence": ("temp", predict_temperature_persistence, {}),
    "temp_climatology": (
        "temp",
        predict_temperature_climatology,
        {"smoothing_days": SMOOTHING_DAYS},
    ),
    "wind_persistence": ("wind", predict_wind_persistence, {}),
    "wind_climatology": ("wind", predict_wind_climatology, {}),
}
TARGET_COLUMNS = {"temp": TEMPERATURE_TARGET, "wind": WIND_TARGET}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def evaluate(task: str, predictions: pd.DataFrame) -> dict[str, dict]:
    """Compute the metrics of every split for one predictor."""
    parts = {
        split: predictions[predictions["split"] == split] for split in EVALUATED_SPLITS
    }
    if task == "temp":
        return {
            split: temperature_metrics(part["target"], part["prediction"])
            for split, part in parts.items()
        }
    threshold = youden_threshold(parts["val"]["target"], parts["val"]["prediction"])
    return {
        split: wind_metrics(part["target"], part["prediction"], threshold)
        for split, part in parts.items()
    }


def run_baselines(daily: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Evaluate and store all reference predictors, return a summary table."""
    windows = build_windows(daily)
    windows = windows[np.isin(windows["split"], EVALUATED_SPLITS)]
    meta = run_metadata(seed=None)

    summary = []
    for variant, (task, predict, parameters) in BASELINES.items():
        predictions = windows.assign(
            target=day_values(daily, windows.index, TARGET_LAG, [TARGET_COLUMNS[task]])[
                :, 0
            ],
            prediction=predict(daily, windows.index, **parameters),
        )
        metrics = evaluate(task, predictions)
        config = {
            "experiment": EXPERIMENT,
            "variant": variant,
            "task": task,
            "data": {"min_hours": DEFAULT_MIN_HOURS},
            "model": {"type": variant, **parameters},
        }
        save_run(
            run_dir(results_dir, EXPERIMENT, variant, seed=None),
            config,
            meta,
            metrics,
            predictions,
        )
        summary += [
            {"variant": variant, "split": split, **values}
            for split, values in metrics.items()
        ]
    return pd.DataFrame(summary).set_index(["variant", "split"])


def main() -> None:
    args = parse_args()
    summary = run_baselines(build_all_daily(args.data_dir), args.results_dir)
    for prefix in ("temp", "wind"):
        rows = summary[summary.index.get_level_values("variant").str.startswith(prefix)]
        print(rows.dropna(axis=1, how="all").round(3).to_string(), "\n")
    print(f"Results saved in {args.results_dir / EXPERIMENT}")


if __name__ == "__main__":
    main()
