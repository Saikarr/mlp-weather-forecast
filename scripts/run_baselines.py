"""Evaluate the reference predictors on the validation and test windows.

The predictors are persistence, climatology and linear models: linear and
logistic regression trained like a network without hidden layers, once for
every seed. Every predictor and seed is stored as one run: configuration,
metadata, metrics, predictions and, for trained models, the training history.
The decision threshold of the wind predictors is chosen on the validation split.

Usage:
    uv run python scripts/run_baselines.py [--data-dir data] [--results-dir results]
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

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
from weather_mlp.features import FeatureConfig, build_datasets
from weather_mlp.io import load_cities
from weather_mlp.metrics import temperature_metrics, wind_metrics, youden_threshold
from weather_mlp.models import MLP
from weather_mlp.reproducibility import run_metadata
from weather_mlp.training import TrainingConfig, predict, train
from weather_mlp.windows import TARGET_LAG, build_windows, day_values

EXPERIMENT = "e00_baselines"
EVALUATED_SPLITS = ("val", "test")
SEEDS = range(5)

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
# Variant name -> (task, loss) of a network without hidden layers.
LINEAR_MODELS = {"temp_linear": ("temp", "mse"), "wind_logistic": ("wind", "bce")}
TARGET_COLUMNS = {"temp": TEMPERATURE_TARGET, "wind": WIND_TARGET}
OUTPUT_NAMES = {"temp": "temperature", "wind": "wind"}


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


def summarize(variant: str, seed: int, metrics: dict[str, dict]) -> list[dict]:
    """Return one summary row per split."""
    return [
        {"variant": variant, "split": split, "seed": seed, **values}
        for split, values in metrics.items()
    ]


def with_targets(daily: pd.DataFrame, windows: pd.DataFrame, task: str) -> pd.DataFrame:
    """Add the true target values of day ``O`` to a table of windows."""
    targets = day_values(daily, windows.index, TARGET_LAG, [TARGET_COLUMNS[task]])
    return windows.assign(target=targets[:, 0])


def run_simple_predictors(
    daily: pd.DataFrame, windows: pd.DataFrame, results_dir: Path
) -> list[dict]:
    """Evaluate and store persistence and climatology."""
    windows = windows[np.isin(windows["split"], EVALUATED_SPLITS)]
    meta = run_metadata(seed=None)

    summary = []
    for variant, (task, predictor, parameters) in BASELINES.items():
        predictions = with_targets(daily, windows, task).assign(
            prediction=predictor(daily, windows.index, **parameters)
        )
        metrics = evaluate(task, predictions)
        config = {
            "experiment": EXPERIMENT,
            "variant": variant,
            "task": task,
            "data": {"min_hours": DEFAULT_MIN_HOURS},
            "model": {"type": variant, **parameters},
        }
        directory = run_dir(results_dir, EXPERIMENT, variant, seed=None)
        save_run(directory, config, meta, metrics, predictions)
        summary += summarize(variant, 0, metrics)
    return summary


def run_linear_models(
    daily: pd.DataFrame, windows: pd.DataFrame, cities: pd.DataFrame, results_dir: Path
) -> list[dict]:
    """Train, evaluate and store the linear models for every seed."""
    features, training = FeatureConfig(), TrainingConfig()
    _, datasets = build_datasets(daily, windows, cities, features)
    n_inputs = datasets["train"].input_matrix().shape[1]

    summary = []
    for variant, (task, loss) in LINEAR_MODELS.items():
        config = {
            "experiment": EXPERIMENT,
            "variant": variant,
            "task": task,
            "data": {"min_hours": DEFAULT_MIN_HOURS, **asdict(features)},
            "model": {"type": "mlp", "hidden_sizes": []},
            "training": {"loss": loss, **asdict(training)},
        }
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = MLP(n_inputs, [])
            result = train(
                model, task, datasets["train"], datasets["val"], training, seed=seed
            )
            predictions = pd.concat(
                with_targets(daily, windows.loc[datasets[split].windows], task).assign(
                    prediction=predict(model, datasets[split], task)[OUTPUT_NAMES[task]]
                )
                for split in EVALUATED_SPLITS
            )
            metrics = evaluate(task, predictions)
            save_run(
                run_dir(results_dir, EXPERIMENT, variant, seed),
                config,
                run_metadata(seed) | {"best_epoch": result.best_epoch},
                metrics,
                predictions,
                result.history,
            )
            summary += summarize(variant, seed, metrics)
    return summary


def main() -> None:
    args = parse_args()
    daily = build_all_daily(args.data_dir)
    windows = build_windows(daily)
    cities = load_cities(args.data_dir)
    summary = pd.DataFrame(
        run_simple_predictors(daily, windows, args.results_dir)
        + run_linear_models(daily, windows, cities, args.results_dir)
    )

    for prefix in ("temp", "wind"):
        rows = summary[summary["variant"].str.startswith(prefix)]
        groups = rows.drop(columns="seed").groupby(["variant", "split"], sort=False)
        print(f"Mean over seeds ({prefix})")
        print(groups.mean().dropna(axis=1, how="all").round(3).to_string())
        spread = groups.std().dropna(how="all").dropna(axis=1, how="all")
        print("Standard deviation over seeds")
        print(spread.round(4).to_string(), "\n")
    print(f"Results saved in {args.results_dir / EXPERIMENT}")


if __name__ == "__main__":
    main()
