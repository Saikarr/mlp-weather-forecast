"""Training and evaluation of the variants of an experiment."""

import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from weather_mlp.config import Experiment, RunConfig
from weather_mlp.daily import build_all_daily
from weather_mlp.features import Dataset, FeatureConfig, build_datasets
from weather_mlp.io import load_cities
from weather_mlp.metrics import temperature_metrics, wind_metrics, youden_threshold
from weather_mlp.models import build_model, count_parameters
from weather_mlp.reproducibility import run_metadata, set_seed
from weather_mlp.results import run_dir, save_run
from weather_mlp.training import TrainingResult, predict, train, train_two_stage
from weather_mlp.windows import build_windows

EVALUATED_SPLITS = ("train", "val")


@dataclass(frozen=True)
class RunResult:
    """Outcome of training one configuration with one seed."""

    metrics: dict[str, dict[str, float]]
    predictions: pd.DataFrame
    history: pd.DataFrame
    info: dict
    """Best epoch, number of parameters and duration of the training."""


@lru_cache(maxsize=1)
def load_tables(data_dir: Path, min_hours: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the daily table and the table of cities, kept in memory."""
    return build_all_daily(data_dir, min_hours), load_cities(data_dir)


@lru_cache(maxsize=2)
def load_datasets(
    data_dir: Path, features: FeatureConfig, min_hours: int
) -> dict[str, Dataset]:
    """Build the encoded windows of all splits from the source files.

    When ``features.skipped_day`` is not empty, windows without these values are
    left out. The last results are kept in memory.
    """
    daily, cities = load_tables(data_dir, min_hours)
    windows = build_windows(daily, skipped_columns=features.skipped_day)
    return build_datasets(daily, windows, cities, features)[1]


def predictions_table(
    dataset: Dataset, split: str, predictions: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Put the predictions of ``temperature`` and ``wind`` next to their targets."""
    targets = {"temperature": dataset.temperature_celsius, "wind": dataset.wind}
    return pd.concat(
        pd.DataFrame(
            {
                "split": split,
                "output": output,
                "target": targets[output],
                "prediction": values,
            },
            index=dataset.windows,
        )
        for output, values in predictions.items()
    )


def evaluate_predictions(
    table: pd.DataFrame, wind_threshold: float | None = None
) -> dict[str, dict[str, float]]:
    """Compute the metrics of every split of a table of predictions.

    The same decision threshold for strong wind is used for all splits. Unless
    it is given, it is chosen on the validation split.
    """
    metrics = {split: {} for split in table["split"].unique()}
    for output, rows in table.groupby("output", sort=False):
        parts = {
            split: (part["target"].to_numpy(), part["prediction"].to_numpy())
            for split, part in rows.groupby("split", sort=False)
        }
        if output == "temperature":
            for split, pair in parts.items():
                metrics[split] |= temperature_metrics(*pair)
        else:
            threshold = wind_threshold
            if threshold is None:
                threshold = youden_threshold(*parts["val"])
            for split, pair in parts.items():
                metrics[split] |= wind_metrics(*pair, threshold)
    return metrics


def fit_model(
    config: RunConfig,
    train_set: Dataset,
    val_set: Dataset | None,
    seed: int,
    epochs: Mapping[str, int] | None = None,
) -> tuple[nn.Module, dict[str, TrainingResult]]:
    """Create a network and train it.

    ``seed`` controls the initial weights and the order of the training windows.
    The result ``main`` describes the training on day ``O``, two-stage models may
    also have ``first``. ``epochs`` limits the number of epochs of these
    trainings. Without validation windows they last exactly that long.
    """
    set_seed(seed)
    model = build_model(
        config.model,
        train_set.weather.shape[1:],
        train_set.static.shape[1],
        train_set.skipped_day.shape[1],
    )
    epochs = epochs or {}
    training = config.training
    if "main" in epochs:
        training = replace(training, max_epochs=epochs["main"])
    arguments = (model, config.task, train_set, val_set, training)
    options = {"loss": config.loss, "seed": seed}
    if config.model.type != "two_stage":
        return model, {"main": train(*arguments, **options)}
    options |= {"mode": config.model.mode, "first_max_epochs": epochs.get("first")}
    return model, train_two_stage(*arguments, **options)


def run_single(
    config: RunConfig,
    datasets: dict[str, Dataset],
    seed: int,
    splits: Sequence[str] = EVALUATED_SPLITS,
) -> RunResult:
    """Train one network and evaluate it on the given splits.

    ``seed`` controls the initial weights and the order of the training windows.
    """
    start = time.perf_counter()
    model, trainings = fit_model(config, datasets["train"], datasets["val"], seed)
    result = trainings["main"]
    seconds = time.perf_counter() - start

    use_true_day = config.model.mode == "true_day"
    predictions = pd.concat(
        predictions_table(
            datasets[split],
            split,
            predict(model, datasets[split], config.task, use_true_day),
        )
        for split in splits
    )
    info = {
        "best_epoch": result.best_epoch,
        "n_parameters": count_parameters(model),
        "training_seconds": round(seconds, 2),
    }
    return RunResult(
        evaluate_predictions(predictions), predictions, result.history, info
    )


def run_and_save(
    experiment: str,
    variant: str,
    config: RunConfig,
    seed: int,
    data_dir: Path,
    results_dir: Path,
    splits: Sequence[str] = EVALUATED_SPLITS,
) -> RunResult:
    """Train one variant with one seed and store the run.

    Predictions of the training windows are not stored. The network is trained on
    one processor thread, so that the result does not depend on how many runs
    are executed at the same time.
    """
    torch.set_num_threads(1)
    meta = run_metadata(seed)
    datasets = load_datasets(Path(data_dir), config.features, config.min_hours)
    result = run_single(config, datasets, seed, splits)
    save_run(
        run_dir(results_dir, experiment, variant, seed),
        {"experiment": {"name": experiment, "variant": variant}, **config.to_dict()},
        meta | result.info,
        result.metrics,
        result.predictions[result.predictions["split"] != "train"],
        result.history,
    )
    return result


def run_experiment(
    experiment: Experiment,
    data_dir: Path,
    results_dir: Path,
    workers: int = 1,
    splits: Sequence[str] = EVALUATED_SPLITS,
) -> Iterator[tuple[str, int, RunResult]]:
    """Run every variant with every seed and yield (variant, seed, result).

    With more than one worker the runs are distributed among processes. The
    results do not depend on the number of workers.
    """
    jobs = [
        (experiment.name, variant, config, seed, data_dir, results_dir, splits)
        for variant, config in experiment.variants.items()
        for seed in experiment.seeds
    ]
    if workers == 1:
        for job in jobs:
            yield job[1], job[3], run_and_save(*job)
        return
    with ProcessPoolExecutor(min(workers, len(jobs))) as executor:
        results = executor.map(run_and_save, *zip(*jobs, strict=True))
        for job, result in zip(jobs, results, strict=True):
            yield job[1], job[3], result
