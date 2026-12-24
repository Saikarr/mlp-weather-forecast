import numpy as np
import pandas as pd
import pytest

from weather_mlp.config import Experiment, RunConfig
from weather_mlp.experiment import (
    evaluate_predictions,
    load_datasets,
    run_experiment,
    run_single,
)
from weather_mlp.features import FeatureConfig
from weather_mlp.metrics import roc_auc, youden_threshold
from weather_mlp.results import load_predictions, run_dir

FAST = {"max_epochs": 2, "batch_size": 64}
TWO_STAGE = {"type": "two_stage", "first_sizes": [8], "hidden_sizes": [8]}
MODELS = {
    "temp_mlp": {"target": {"task": "temp"}, "model": {"hidden_sizes": [8]}},
    "wind_blocks": {
        "data": {"aggregation": "blocks"},
        "target": {"task": "wind"},
        "model": {"type": "blocks", "encoder_sizes": [4], "hidden_sizes": [8]},
    },
    "multitask": {
        "target": {"task": "multitask"},
        "model": {"type": "multitask", "head_sizes": [], "hidden_sizes": [8]},
    },
    "temp_frozen": {
        "target": {"task": "temp", "skipped_day": ["temp_mean"]},
        "model": TWO_STAGE | {"mode": "frozen"},
    },
    "wind_true_day": {
        "target": {"task": "wind", "skipped_day": ["temp_mean", "wind_speed_max"]},
        "model": TWO_STAGE | {"mode": "true_day"},
    },
}


def config(name: str) -> RunConfig:
    return RunConfig.from_dict(MODELS[name] | {"training": FAST})


def example_table() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    parts = []
    for split, n in (("val", 40), ("test", 30)):
        temperature = rng.normal(size=n)
        wind = (rng.random(n) > 0.5).astype(float)
        for output, target in (("temperature", temperature), ("wind", wind)):
            prediction = target + rng.normal(size=n)
            columns = {"target": target, "prediction": prediction}
            parts.append(pd.DataFrame({"split": split, "output": output, **columns}))
    return pd.concat(parts, ignore_index=True)


def test_metrics_of_both_outputs_are_computed_for_every_split() -> None:
    table = example_table()

    metrics = evaluate_predictions(table)

    assert set(metrics) == {"val", "test"}
    test = table[(table["split"] == "test") & (table["output"] == "temperature")]
    error = (test["prediction"] - test["target"]).abs()
    assert metrics["test"]["mae"] == pytest.approx(error.mean())
    assert metrics["test"]["hit_rate"] == pytest.approx((error <= 2).mean())
    test = table[(table["split"] == "test") & (table["output"] == "wind")]
    assert metrics["test"]["auc"] == roc_auc(test["target"], test["prediction"])


def test_wind_threshold_comes_from_validation_windows() -> None:
    table = example_table()
    val = table[(table["split"] == "val") & (table["output"] == "wind")]

    metrics = evaluate_predictions(table)

    expected = youden_threshold(val["target"].to_numpy(), val["prediction"].to_numpy())
    assert metrics["val"]["threshold"] == metrics["test"]["threshold"] == expected


@pytest.mark.parametrize("name", list(MODELS))
def test_every_kind_of_model_can_be_trained(name, small_data_dir) -> None:
    run = config(name)
    datasets = load_datasets(small_data_dir, run.features, run.min_hours)

    result = run_single(run, datasets, seed=0)

    n_outputs = 2 if run.task == "multitask" else 1
    n_windows = len(datasets["train"]) + len(datasets["val"])
    assert len(result.predictions) == n_outputs * n_windows
    assert set(result.metrics) == {"train", "val"}
    assert ("hit_rate" in result.metrics["val"]) == (run.task != "wind")
    assert ("auc" in result.metrics["val"]) == (run.task != "temp")
    # The stored predictions belong to the best epoch.
    best = result.history.loc[result.info["best_epoch"]]
    for metric in ("hit_rate", "auc"):
        if metric in result.metrics["val"]:
            assert result.metrics["val"][metric] == pytest.approx(best[f"val_{metric}"])


def test_windows_without_day_x_are_left_out_only_when_it_is_used(
    small_data_dir, monkeypatch
) -> None:
    from weather_mlp import experiment

    daily, cities = experiment._load_tables(small_data_dir, 18)
    daily = daily.copy()
    daily.loc[("Beta", pd.Timestamp("2016-01-10")), "wind_speed_max"] = np.nan
    monkeypatch.setattr(experiment, "_load_tables", lambda *_: (daily, cities))
    load_datasets.cache_clear()

    without = load_datasets(small_data_dir, FeatureConfig(), 18)["val"].windows
    features = FeatureConfig(skipped_day=("wind_speed_max",))
    complete = load_datasets(small_data_dir, features, 18)["val"].windows
    load_datasets.cache_clear()

    removed = without.difference(complete)
    assert list(removed) == [("Beta", pd.Timestamp("2016-01-11"))]


def test_results_do_not_depend_on_number_of_workers(small_data_dir, tmp_path) -> None:
    variants = {"temp_mlp": config("temp_mlp")}
    experiment = Experiment("e99", (0, 1), variants)

    for workers in (1, 2):
        directory = tmp_path / str(workers)
        runs = list(run_experiment(experiment, small_data_dir, directory, workers))
        assert [(variant, seed) for variant, seed, _ in runs] == [
            ("temp_mlp", 0),
            ("temp_mlp", 1),
        ]

    tables = [
        load_predictions(run_dir(tmp_path / name, "e99", "temp_mlp", seed))
        for seed in (0, 1)
        for name in ("1", "2")
    ]
    pd.testing.assert_frame_equal(tables[0], tables[1])
    pd.testing.assert_frame_equal(tables[2], tables[3])
    assert not tables[0]["prediction"].equals(tables[2]["prediction"])
