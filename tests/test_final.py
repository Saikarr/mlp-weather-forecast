import json

import numpy as np
import pandas as pd
import pytest

from weather_mlp import final
from weather_mlp.config import Experiment, RunConfig
from weather_mlp.experiment import load_tables, predictions_table
from weather_mlp.features import FeatureConfig
from weather_mlp.final import (
    average_predictions,
    load_phases,
    run_city_regression,
    run_final,
    train_phases,
)
from weather_mlp.metrics import temperature_metrics
from weather_mlp.results import find_runs, load_metrics, load_predictions, run_dir
from weather_mlp.training import predict

FAST = {"max_epochs": 6, "patience": 2, "batch_size": 32, "learning_rate": 0.01}
FROZEN = {"type": "two_stage", "first_sizes": [8], "hidden_sizes": [8]}
CONFIGS = {
    "temp": {"target": {"task": "temp"}, "model": {"hidden_sizes": [8]}},
    "wind": {"target": {"task": "wind"}, "model": {"hidden_sizes": [8]}},
    "temp_frozen": {
        "data": {"normalization": "standard_per_city"},
        "target": {"task": "temp", "temperature": "delta", "skipped_day": ["temp_max"]},
        "model": FROZEN | {"mode": "frozen"},
    },
}


def config(name: str) -> RunConfig:
    return RunConfig.from_dict(CONFIGS[name] | {"training": FAST})


def phases_of(run: RunConfig, data_dir) -> dict:
    return load_phases(data_dir, run.features, run.min_hours)


def test_second_phase_learns_from_training_and_validation_windows(
    small_data_dir,
) -> None:
    phases = phases_of(config("temp"), small_data_dir)

    first, second = phases["train"], phases["refit"]
    validation = first.stopping.windows
    assert second.learning.windows.equals(first.learning.windows.union(validation))
    assert second.stopping is None
    assert set(first.evaluated) == {"val", "test"}
    assert set(second.evaluated) == {"test"}
    test = second.evaluated["test"].windows
    assert test.equals(first.evaluated["test"].windows)
    assert len(test.intersection(second.learning.windows)) == 0
    # The encoding is fitted again, so the same day has other encoded values.
    encoded = [phase.evaluated["test"].weather for phase in (first, second)]
    assert not np.allclose(*encoded)


def test_forecasts_do_not_need_values_of_day_x(small_data_dir, monkeypatch) -> None:
    daily, cities = load_tables(small_data_dir, 18)
    daily = daily.copy()
    # Day X of one validation window and of one test window.
    days = [("Beta", pd.Timestamp(date)) for date in ("2016-01-10", "2017-01-10")]
    daily.loc[days, "wind_speed_max"] = np.nan
    monkeypatch.setattr(final, "load_tables", lambda *_: (daily, cities))
    load_phases.cache_clear()

    features = FeatureConfig(skipped_day=("wind_speed_max",))
    phases = load_phases(small_data_dir, features, 18)
    load_phases.cache_clear()

    val, test = [("Beta", day + pd.Timedelta(days=1)) for _, day in days]
    assert val in phases["train"].evaluated["val"].windows
    assert val not in phases["train"].stopping.windows
    assert val not in phases["refit"].learning.windows
    assert test in phases["refit"].evaluated["test"].windows
    # Windows with a complete day X are encoded in the same way in both roles.
    stopping = phases["train"].stopping
    evaluated = phases["train"].evaluated["val"]
    rows = evaluated.windows.get_indexer(stopping.windows)
    np.testing.assert_array_equal(evaluated.weather[rows], stopping.weather)
    np.testing.assert_array_equal(evaluated.static[rows], stopping.static)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_second_phase_repeats_number_of_epochs_and_threshold(
    name, small_data_dir
) -> None:
    run = config(name)

    results = train_phases(run, phases_of(run, small_data_dir), seed=0)

    first, second = results["train"], results["refit"]
    assert set(first.metrics) == {"val", "test"}
    assert set(second.metrics) == {"test"}
    assert second.info["best_epoch"] == first.info["best_epoch"]
    assert len(second.history) == first.info["best_epoch"]
    if name == "temp_frozen":
        assert second.info["first_best_epoch"] == first.info["first_best_epoch"]
    if name == "wind":
        threshold = first.metrics["val"]["threshold"]
        assert second.metrics["test"]["threshold"] == threshold
    predictions = [
        run.predictions.query("split == 'test'")["prediction"]
        for run in results.values()
    ]
    assert not np.allclose(*predictions)


def test_test_period_does_not_influence_networks(small_data_dir, monkeypatch) -> None:
    run = config("temp")
    expected = train_phases(run, phases_of(run, small_data_dir), seed=0)
    daily, cities = load_tables(small_data_dir, 18)
    changed = daily.copy()
    in_test = changed.index.get_level_values("date") >= pd.Timestamp("2016-12-01")
    changed.loc[in_test, "temp_mean"] += 5.0
    monkeypatch.setattr(final, "load_tables", lambda *_: (changed, cities))
    load_phases.cache_clear()

    phases = load_phases(small_data_dir, run.features, run.min_hours)
    load_phases.cache_clear()
    results = train_phases(run, phases, seed=0)

    for phase, result in results.items():
        pd.testing.assert_frame_equal(result.history, expected[phase].history)


def test_true_day_x_is_not_allowed_in_final_model(small_data_dir) -> None:
    run = RunConfig.from_dict(
        CONFIGS["temp_frozen"] | {"model": FROZEN | {"mode": "true_day"}}
    )

    with pytest.raises(ValueError, match="true day X"):
        train_phases(run, {}, seed=0)


def test_predictions_are_averaged_window_by_window(small_data_dir) -> None:
    dataset = phases_of(config("temp"), small_data_dir)["refit"].evaluated["test"]
    target = dataset.temperature_celsius
    tables = [
        predictions_table(dataset, "test", {"temperature": target + error})
        for error in (3.0, -4.0, 2.5)
    ]

    average = average_predictions(tables)

    np.testing.assert_allclose(average["prediction"], target + 0.5)
    np.testing.assert_array_equal(average["target"], target)
    # The errors cancel out, although every single network misses every day.
    assert temperature_metrics(target, tables[0]["prediction"])["hit_rate"] == 0
    assert temperature_metrics(target, average["prediction"])["hit_rate"] == 1


def test_predictions_of_different_windows_are_not_averaged(small_data_dir) -> None:
    dataset = phases_of(config("temp"), small_data_dir)["refit"].evaluated["test"]
    values = {"temperature": dataset.temperature_celsius}
    table = predictions_table(dataset, "test", values)

    for other in (table.iloc[::-1], table.assign(split="val"), table.iloc[1:]):
        with pytest.raises(ValueError, match="different windows"):
            average_predictions([table, other])


def test_final_results_do_not_depend_on_number_of_workers(
    small_data_dir, tmp_path
) -> None:
    variants = {name: config(name) for name in ("temp_frozen", "wind")}
    experiment = Experiment("final", (0, 1), variants)

    for workers in (1, 2):
        run_final(experiment, small_data_dir, tmp_path / str(workers), workers)

    runs = find_runs(tmp_path / "1", "final")
    assert set(runs) == {
        (f"{variant}_{phase}", seed)
        for variant in variants
        for phase in ("train", "refit")
        for seed in (0, 1)
    } | {
        (f"{variant}_{phase}_mean", 0)
        for variant in variants
        for phase in ("train", "refit")
    }
    for (variant, seed), directory in runs.items():
        other = run_dir(tmp_path / "2", "final", variant, seed)
        pd.testing.assert_frame_equal(
            load_predictions(directory), load_predictions(other)
        )
    for variant in variants:
        for phase in ("train", "refit"):
            single = [
                load_predictions(runs[f"{variant}_{phase}", seed]) for seed in (0, 1)
            ]
            mean = load_predictions(runs[f"{variant}_{phase}_mean", 0])
            expected = (single[0]["prediction"] + single[1]["prediction"]) / 2
            np.testing.assert_allclose(mean["prediction"], expected)
    # The averaged forecast has one threshold, chosen in the first phase.
    test = load_metrics(tmp_path / "1", ["final"], "test")["threshold"]["final"]
    assert test["wind_train_mean", 0] == test["wind_refit_mean", 0]
    meta = json.loads((runs["wind_refit_mean", 0] / "meta.json").read_text("utf-8"))
    assert meta["seed"] is None


def test_city_regression_is_stored_for_both_phases(small_data_dir, tmp_path) -> None:
    run_city_regression("final", small_data_dir, tmp_path, 18)

    phases = phases_of(config("temp"), small_data_dir)
    for phase, splits in (("train", {"val", "test"}), ("refit", {"test"})):
        name = f"{final.CITY_REGRESSION}_{phase}"
        table = load_predictions(run_dir(tmp_path, "final", name, 0))
        assert set(table["split"]) == splits
        for split in splits:
            dataset = phases[phase].evaluated[split]
            part = table[table["split"] == split]
            assert part.index.equals(dataset.windows)
            np.testing.assert_allclose(part["target"], dataset.temperature_celsius)


def test_final_model_is_the_one_that_makes_stored_predictions(small_data_dir) -> None:
    run = config("temp")
    phases = phases_of(run, small_data_dir)

    results = train_phases(run, phases, seed=3)
    epochs = {"main": results["train"].info["best_epoch"]}
    model, _ = final.fit_model(run, phases["refit"].learning, None, 3, epochs)

    predicted = predict(model, phases["refit"].evaluated["test"], "temp")
    np.testing.assert_allclose(
        results["refit"].predictions["prediction"], predicted["temperature"]
    )
