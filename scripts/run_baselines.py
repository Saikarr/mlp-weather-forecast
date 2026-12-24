"""Evaluate the reference predictors on the validation and test windows.

The predictors are persistence, climatology and linear models: linear and
logistic regression trained like a network without hidden layers, once for
every seed. Every predictor and seed is stored as one run. The decision
threshold of the wind predictors is chosen on the validation split.

Usage:
    uv run python scripts/run_baselines.py
        [--workers 1] [--data-dir data] [--results-dir results]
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
from weather_mlp.config import DEFAULT_SEEDS, Experiment, RunConfig
from weather_mlp.daily import (
    DEFAULT_MIN_HOURS,
    TEMPERATURE_TARGET,
    WIND_TARGET,
    build_all_daily,
)
from weather_mlp.experiment import evaluate_predictions, run_experiment
from weather_mlp.reproducibility import run_metadata
from weather_mlp.results import load_metrics, run_dir, save_run, summarize_metrics
from weather_mlp.windows import TARGET_LAG, build_windows, day_values

EXPERIMENT = "e00_baselines"
EVALUATED_SPLITS = ("val", "test")

# Variant name -> (task, prediction function, parameters stored in the config).
SIMPLE_PREDICTORS = {
    "temp_persistence": ("temp", predict_temperature_persistence, {}),
    "temp_climatology": (
        "temp",
        predict_temperature_climatology,
        {"smoothing_days": SMOOTHING_DAYS},
    ),
    "wind_persistence": ("wind", predict_wind_persistence, {}),
    "wind_climatology": ("wind", predict_wind_climatology, {}),
}
# Task -> (name of the output, column of the daily table with its true values).
OUTPUTS = {"temp": ("temperature", TEMPERATURE_TARGET), "wind": ("wind", WIND_TARGET)}
# Variant name -> task of a network without hidden layers.
LINEAR_MODELS = {"temp_linear": "temp", "wind_logistic": "wind"}
# Larger than the default, because linear models need more steps to converge.
LINEAR_LEARNING_RATE = 1e-3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--workers", type=int, default=1, help="number of runs executed in parallel"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


def run_simple_predictors(daily: pd.DataFrame, results_dir: Path) -> None:
    """Evaluate and store persistence and climatology."""
    windows = build_windows(daily)
    windows = windows[np.isin(windows["split"], EVALUATED_SPLITS)]
    meta = run_metadata(seed=None)
    for variant, (task, predictor, parameters) in SIMPLE_PREDICTORS.items():
        output, column = OUTPUTS[task]
        predictions = windows.assign(
            output=output,
            target=day_values(daily, windows.index, TARGET_LAG, [column])[:, 0],
            prediction=predictor(daily, windows.index, **parameters),
        )
        config = {
            "experiment": {"name": EXPERIMENT, "variant": variant},
            "data": {"min_hours": DEFAULT_MIN_HOURS},
            "target": {"task": task},
            "model": {"type": variant.removeprefix(f"{task}_"), **parameters},
        }
        save_run(
            run_dir(results_dir, EXPERIMENT, variant, seed=None),
            config,
            meta,
            evaluate_predictions(predictions),
            predictions,
        )


def run_linear_models(data_dir: Path, results_dir: Path, workers: int) -> None:
    """Train, evaluate and store the linear models for every seed."""
    variants = {
        variant: RunConfig.from_dict(
            {
                "target": {"task": task},
                "model": {"type": "mlp", "hidden_sizes": []},
                "training": {"learning_rate": LINEAR_LEARNING_RATE},
            }
        )
        for variant, task in LINEAR_MODELS.items()
    }
    experiment = Experiment(EXPERIMENT, DEFAULT_SEEDS, variants)
    runs = run_experiment(experiment, data_dir, results_dir, workers, EVALUATED_SPLITS)
    for variant, seed, result in runs:
        print(f"{variant}, seed {seed}: best epoch {result.info['best_epoch']}")


def main() -> None:
    args = parse_args()
    run_simple_predictors(build_all_daily(args.data_dir), args.results_dir)
    run_linear_models(args.data_dir, args.results_dir, args.workers)

    for split in EVALUATED_SPLITS:
        summary = summarize_metrics(load_metrics(args.results_dir, [EXPERIMENT], split))
        for metric in ("hit_rate", "auc"):
            columns = [f"{metric}_mean", f"{metric}_std"]
            print(f"\n{split}")
            print(summary[columns].dropna(how="all").round(4).to_string())
    print(f"\nResults saved in {args.results_dir / EXPERIMENT}")


if __name__ == "__main__":
    main()
