import json
import tomllib

import pandas as pd

from weather_mlp.experiment import load_predictions, run_dir, save_run
from weather_mlp.reproducibility import run_metadata


def example_predictions() -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [["Alpha", "Beta"], pd.date_range("2016-01-05", periods=2)],
        names=["city", "date"],
    )
    return pd.DataFrame(
        {
            "split": ["val"] * 4,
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

    loaded = pd.read_csv(tmp_path / "a" / "history.csv", index_col="epoch")
    pd.testing.assert_frame_equal(loaded, history, check_index_type=False)
    assert not (tmp_path / "b" / "history.csv").exists()


def test_run_metadata_identifies_program_and_data_split() -> None:
    meta = run_metadata(seed=7)

    assert meta["seed"] == 7
    assert set(meta["packages"]) == {"weather-mlp", "numpy", "pandas", "torch"}
    assert meta["split_ranges"]["val"] == ["2015-12-01", "2016-11-30"]
    assert json.loads(json.dumps(meta)) == meta
    assert meta["git_commit"] is None or len(meta["git_commit"]) == 40
