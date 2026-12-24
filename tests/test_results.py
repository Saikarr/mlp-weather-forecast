import json
import tomllib

import pandas as pd
import pytest

from weather_mlp.reproducibility import run_metadata
from weather_mlp.results import (
    find_runs,
    load_history,
    load_metrics,
    load_predictions,
    run_dir,
    save_run,
    summarize_metrics,
)


def example_predictions() -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [["Alpha", "Beta"], pd.date_range("2016-01-05", periods=2)],
        names=["city", "date"],
    )
    return pd.DataFrame(
        {
            "split": ["val"] * 4,
            "output": ["temperature"] * 4,
            "target": [1.25, -3.5, 0.0, 12.0],
            "prediction": [1.0, -3.0, 0.1 + 0.2, 1 / 3],
        },
        index=index,
    )


def test_run_dir_layout(tmp_path) -> None:
    assert run_dir(tmp_path, "e01", "mse", 3) == tmp_path / "e01" / "mse" / "seed_3"
    assert run_dir(tmp_path, "e00", "x", None) == tmp_path / "e00" / "x" / "seed_0"


def test_saved_run_can_be_read_back(tmp_path) -> None:
    directory = run_dir(tmp_path, "e00", "example", None)
    config = {"task": "temp", "model": {"type": "example", "days": 31}}
    metrics = {"val": {"hit_rate": 0.5, "mae": 1.25}}
    predictions = example_predictions()

    save_run(directory, config, run_metadata(seed=None), metrics, predictions)

    assert tomllib.loads((directory / "config.toml").read_text("utf-8")) == config
    assert json.loads((directory / "metrics.json").read_text("utf-8")) == metrics
    loaded = load_predictions(directory)
    pd.testing.assert_index_equal(loaded.index, predictions.index, check_names=True)
    assert list(loaded["split"]) == ["val"] * 4
    # Full precision, so that metrics can be recomputed exactly from the file.
    assert list(loaded["prediction"]) == list(predictions["prediction"])
    assert list(loaded["target"]) == list(predictions["target"])


def test_training_history_is_stored_when_given(tmp_path) -> None:
    index = pd.RangeIndex(1, 4, name="epoch")
    history = pd.DataFrame({"val_loss": [0.9, 0.5, 1 / 3]}, index=index)
    metrics = {"val": {"hit_rate": 0.5}}

    save_run(tmp_path / "a", {}, {}, metrics, example_predictions(), history)
    save_run(tmp_path / "b", {}, {}, metrics, example_predictions())

    loaded = load_history(tmp_path / "a")
    pd.testing.assert_frame_equal(loaded, history, check_index_type=False)
    assert not (tmp_path / "b" / "history.csv").exists()


def save_example(root, variant: str, seed: int, val: dict, **meta) -> None:
    directory = run_dir(root, "e99", variant, seed)
    info = {
        "n_parameters": 10,
        "best_epoch": 4,
        "git_commit": "abc",
        "git_dirty": False,
    }
    save_run(directory, {}, info | meta, {"val": val}, example_predictions())


def test_metrics_of_all_runs_are_collected(tmp_path) -> None:
    save_example(tmp_path, "wind_a", 0, {"auc": 0.7})
    save_example(tmp_path, "temp_a", 10, {"hit_rate": 0.6}, best_epoch=8)
    save_example(tmp_path, "temp_a", 2, {"hit_rate": 0.5})

    runs = load_metrics(tmp_path, ["e99"])

    assert list(find_runs(tmp_path, "e99")) == [
        ("temp_a", 2),
        ("temp_a", 10),
        ("wind_a", 0),
    ]
    assert list(runs.index) == [
        ("e99", "temp_a", 2),
        ("e99", "temp_a", 10),
        ("e99", "wind_a", 0),
    ]
    assert runs.loc[("e99", "temp_a", 10), "hit_rate"] == 0.6
    assert runs.loc[("e99", "temp_a", 10), "best_epoch"] == 8
    assert pd.isna(runs.loc[("e99", "wind_a", 0), "hit_rate"])


def test_summary_has_mean_and_sample_deviation_over_seeds(tmp_path) -> None:
    for seed, hit_rate in enumerate([0.5, 0.6, 0.7]):
        save_example(tmp_path, "temp_a", seed, {"hit_rate": hit_rate})
    save_example(tmp_path, "temp_b", 0, {"hit_rate": 0.4})

    summary = summarize_metrics(load_metrics(tmp_path, ["e99"]))

    first = summary.loc[("e99", "temp_a")]
    assert first["runs"] == 3
    assert first["n_parameters"] == 10
    assert first["hit_rate_mean"] == pytest.approx(0.6)
    assert first["hit_rate_std"] == pytest.approx(0.1)
    assert summary.loc[("e99", "temp_b"), "hit_rate_mean"] == 0.4
    assert pd.isna(summary.loc[("e99", "temp_b"), "hit_rate_std"])


def test_missing_results_are_reported(tmp_path) -> None:
    save_example(tmp_path, "temp_a", 0, {"hit_rate": 0.4})

    with pytest.raises(FileNotFoundError, match="e98"):
        load_metrics(tmp_path, ["e99", "e98"])
    with pytest.raises(ValueError, match="split 'test'"):
        load_metrics(tmp_path, ["e99"], split="test")
