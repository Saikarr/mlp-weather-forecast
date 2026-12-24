"""Final training of chosen configurations and their evaluation on test windows.

Every network is trained in two phases with the same seed:

- ``train``: it learns from the training windows and stops early on the
  validation windows, which gives the number of epochs,
- ``refit``: a new network learns from the training and validation windows
  together for the number of epochs found before.

The predictions of the networks with different seeds are then averaged, which
gives one forecast for every phase.
"""

import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from weather_mlp.baselines import predict_temperature_city_regression
from weather_mlp.config import Experiment, RunConfig
from weather_mlp.daily import TEMPERATURE_TARGET
from weather_mlp.experiment import (
    RunResult,
    evaluate_predictions,
    fit_model,
    load_tables,
    predictions_table,
)
from weather_mlp.features import Dataset, FeatureConfig, FeatureEncoder
from weather_mlp.models import count_parameters
from weather_mlp.reproducibility import run_metadata
from weather_mlp.results import run_dir, save_run
from weather_mlp.training import predict
from weather_mlp.windows import TARGET_LAG, build_windows, day_values

# Phase -> splits whose windows the network learns from.
PHASES = {"train": ("train",), "refit": ("train", "val")}
EVALUATED_SPLITS = ("val", "test")
AVERAGE_SUFFIX = "mean"
CITY_REGRESSION = "temp_city_regression"


@dataclass(frozen=True)
class PhaseData:
    """Encoded windows of one phase.

    ``learning`` are the windows used to fit the encoding and the network,
    ``stopping`` those used for early stopping, if there are any. ``evaluated``
    holds, for every split that the network does not learn from, all its windows.
    """

    learning: Dataset
    stopping: Dataset | None
    evaluated: dict[str, Dataset]


def _in_splits(windows: pd.DataFrame, splits: Sequence[str]) -> pd.MultiIndex:
    return windows.index[windows["split"].isin(splits).to_numpy()]


def _evaluated_splits(phase: str) -> list[str]:
    return [split for split in EVALUATED_SPLITS if split not in PHASES[phase]]


@lru_cache(maxsize=2)
def load_phases(
    data_dir: Path, features: FeatureConfig, min_hours: int
) -> dict[str, PhaseData]:
    """Encode the windows of both phases, each with its own statistics.

    Values of day ``X`` listed in ``features.skipped_day`` are required only of
    the windows used in training. They are unknown when a forecast is made, so
    the evaluated windows do not have to contain them.
    """
    daily, cities = load_tables(data_dir, min_hours)
    complete = build_windows(daily, skipped_columns=features.skipped_day)
    every = build_windows(daily)
    without_day_x = replace(features, skipped_day=())
    phases = {}
    for phase, splits in PHASES.items():
        learning = _in_splits(complete, splits)
        encoder = FeatureEncoder(cities, features).fit(daily, learning)
        # The same windows give the same statistics of the inputs and targets.
        forecasting = FeatureEncoder(cities, without_day_x).fit(daily, learning)
        phases[phase] = PhaseData(
            learning=encoder.transform(daily, learning),
            stopping=None
            if "val" in splits
            else encoder.transform(daily, _in_splits(complete, ["val"])),
            evaluated={
                split: forecasting.transform(daily, _in_splits(every, [split]))
                for split in _evaluated_splits(phase)
            },
        )
    return phases


def train_phases(
    config: RunConfig, phases: dict[str, PhaseData], seed: int
) -> dict[str, RunResult]:
    """Train and evaluate the networks of both phases.

    The threshold for strong wind chosen on the validation split in the first
    phase is also used in the second one.
    """
    if config.model.mode == "true_day":
        raise ValueError("A final model cannot use the true day X")
    results = {}
    epochs, threshold = None, None
    for phase, data in phases.items():
        start = time.perf_counter()
        model, trainings = fit_model(config, data.learning, data.stopping, seed, epochs)
        seconds = time.perf_counter() - start

        predictions = pd.concat(
            predictions_table(dataset, split, predict(model, dataset, config.task))
            for split, dataset in data.evaluated.items()
        )
        metrics = evaluate_predictions(predictions, threshold)
        info = {
            "best_epoch": trainings["main"].best_epoch,
            "n_parameters": count_parameters(model),
            "training_seconds": round(seconds, 2),
        }
        if "first" in trainings:
            info["first_best_epoch"] = trainings["first"].best_epoch
        results[phase] = RunResult(
            metrics, predictions, trainings["main"].history, info
        )
        epochs = {name: training.best_epoch for name, training in trainings.items()}
        if "val" in metrics:
            threshold = metrics["val"].get("threshold")
    return results


def average_predictions(tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Average the predictions of several networks for the same windows."""
    first = tables[0]
    for table in tables[1:]:
        same_rows = table.index.equals(first.index) and all(
            table[column].equals(first[column])
            for column in ("split", "output", "target")
        )
        if not same_rows:
            raise ValueError("The predictions describe different windows")
    mean = np.mean([table["prediction"].to_numpy() for table in tables], axis=0)
    return first.assign(prediction=mean)


def _train_and_save(
    experiment: str,
    variant: str,
    config: RunConfig,
    seed: int,
    data_dir: Path,
    results_dir: Path,
) -> dict[str, RunResult]:
    """Train both phases of one variant with one seed and store them."""
    torch.set_num_threads(1)
    meta = run_metadata(seed)
    phases = load_phases(Path(data_dir), config.features, config.min_hours)
    results = train_phases(config, phases, seed)
    for phase, result in results.items():
        name = f"{variant}_{phase}"
        header = {"name": experiment, "variant": name, "learned_from": PHASES[phase]}
        save_run(
            run_dir(results_dir, experiment, name, seed),
            {"experiment": header, **config.to_dict()},
            meta | result.info,
            result.metrics,
            result.predictions,
            result.history,
        )
    return results


def _average_and_save(
    experiment: str,
    variant: str,
    config: RunConfig,
    seeds: Sequence[int],
    runs: Sequence[dict[str, RunResult]],
    results_dir: Path,
) -> None:
    """Average the networks of one variant in both phases and store the results."""
    threshold = None
    for phase in PHASES:
        networks = [run[phase] for run in runs]
        predictions = average_predictions([run.predictions for run in networks])
        metrics = evaluate_predictions(predictions, threshold)
        if "val" in metrics:
            threshold = metrics["val"].get("threshold")
        name = f"{variant}_{phase}_{AVERAGE_SUFFIX}"
        header = {"name": experiment, "variant": name, "learned_from": PHASES[phase]}
        n_parameters = sum(run.info["n_parameters"] for run in networks)
        save_run(
            run_dir(results_dir, experiment, name, seed=None),
            {"experiment": header | {"seeds": seeds}, **config.to_dict()},
            run_metadata(seed=None) | {"n_parameters": n_parameters},
            metrics,
            predictions,
        )


def run_city_regression(
    experiment: str, data_dir: Path, results_dir: Path, min_hours: int
) -> None:
    """Evaluate and store the separate linear regressions of all cities."""
    daily, _ = load_tables(Path(data_dir), min_hours)
    windows = build_windows(daily)
    for phase, splits in PHASES.items():
        evaluated = windows[windows["split"].isin(_evaluated_splits(phase))]
        target = day_values(daily, evaluated.index, TARGET_LAG, [TEMPERATURE_TARGET])
        predictions = evaluated.assign(
            output="temperature",
            target=target[:, 0],
            prediction=predict_temperature_city_regression(
                daily, evaluated.index, _in_splits(windows, splits)
            ),
        )
        name = f"{CITY_REGRESSION}_{phase}"
        header = {"name": experiment, "variant": name, "learned_from": splits}
        config = {
            "experiment": header,
            "data": {"min_hours": min_hours},
            "target": {"task": "temp"},
            "model": {"type": "city_regression"},
        }
        save_run(
            run_dir(results_dir, experiment, name, seed=None),
            config,
            run_metadata(seed=None),
            evaluate_predictions(predictions),
            predictions,
        )


def run_final(
    experiment: Experiment, data_dir: Path, results_dir: Path, workers: int = 1
) -> None:
    """Train, average, evaluate and store all variants of an experiment.

    A variant is stored under four names: ``<variant>_<phase>`` holds the single
    networks and ``<variant>_<phase>_mean`` their averaged forecast. The results
    do not depend on the number of workers.
    """
    jobs = [
        (experiment.name, variant, config, seed, data_dir, results_dir)
        for variant, config in experiment.variants.items()
        for seed in experiment.seeds
    ]
    if workers == 1:
        results = [_train_and_save(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(min(workers, len(jobs))) as executor:
            results = list(executor.map(_train_and_save, *zip(*jobs, strict=True)))

    n_seeds = len(experiment.seeds)
    for number, (variant, config) in enumerate(experiment.variants.items()):
        runs = results[number * n_seeds : (number + 1) * n_seeds]
        _average_and_save(
            experiment.name, variant, config, experiment.seeds, runs, results_dir
        )
