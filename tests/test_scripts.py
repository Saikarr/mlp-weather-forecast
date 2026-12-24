"""End-to-end tests of the command line scripts on small random data."""

import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from weather_mlp.config import RunConfig
from weather_mlp.experiment import evaluate_predictions
from weather_mlp.results import load_history, load_predictions

SCRIPTS = Path(__file__).parents[1] / "scripts"

EXPERIMENT = """
[experiment]
name = "e99_small"
bases = ["base.toml"]
seeds = [0, 1]

[[variants]]
name = "minmax"
data = { normalization = "minmax" }

[[variants]]
name = "both"
target = { task = "multitask" }
model = { type = "multitask", head_sizes = [] }
"""
BASE = """
[experiment]
name = "base"

[target]
task = "temp"

[model]
hidden_sizes = [8]

[training]
max_epochs = 3
batch_size = 64
"""
VARIANTS = ("temp_minmax", "multitask_both")


def run_script(name: str, monkeypatch, *arguments: object) -> None:
    specification = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", [name, *map(str, arguments)])
    module.main()


@pytest.fixture
def results(small_data_dir, tmp_path, monkeypatch) -> Path:
    """Results of a small experiment with two variants and two seeds."""
    (tmp_path / "base.toml").write_text(BASE, encoding="utf-8")
    config = tmp_path / "experiment.toml"
    config.write_text(EXPERIMENT, encoding="utf-8")
    directory = tmp_path / "results"
    paths = ("--data-dir", small_data_dir, "--results-dir", directory)
    run_script("run_experiment", monkeypatch, "--config", config, *paths)
    return directory


def test_experiment_from_configuration_to_figures(
    results, small_data_dir, tmp_path, monkeypatch
) -> None:
    for variant in VARIANTS:
        for seed in (0, 1):
            run = results / "e99_small" / variant / f"seed_{seed}"
            meta = json.loads((run / "meta.json").read_text("utf-8"))
            assert meta["seed"] == seed
            assert len(load_history(run)) == 3
            # The stored configuration is complete and describes the same run.
            stored = tomllib.loads((run / "config.toml").read_text("utf-8"))
            assert stored.pop("experiment") == {"name": "e99_small", "variant": variant}
            assert RunConfig.from_dict(stored).to_dict() == stored
            # The metrics can be computed again from the stored predictions.
            predictions = load_predictions(run)
            assert set(predictions["split"]) == {"val"}
            metrics = json.loads((run / "metrics.json").read_text("utf-8"))
            assert set(metrics) == {"train", "val"}
            assert evaluate_predictions(predictions)["val"] == metrics["val"]

    paths = ("--results-dir", results)
    baselines = (*paths, "--data-dir", small_data_dir)
    run_script("run_baselines", monkeypatch, *baselines)
    names = ("e99_small", "e00_baselines")
    tables = tmp_path / "tables"
    run_script("summarize_results", monkeypatch, *names, *paths, "--tables-dir", tables)
    summary = pd.read_csv(results / "e99_small" / "summary_val.csv", index_col=[0, 1])
    assert summary.loc[("e99_small", "temp_minmax"), "runs"] == 2
    assert ("e00_baselines", "wind_logistic") in summary.index
    table = (tables / "e99_small_temp.tex").read_text("utf-8")
    assert r"\texttt{temp\_minmax}" in table
    assert r"\texttt{multitask\_both}" in table
    assert "wind" not in table

    figures = tmp_path / "figures"
    options = ("--reference", "e00_baselines", *paths, "--figures-dir", figures)
    run_script("make_plots", monkeypatch, "e99_small", *options)
    run_script("make_plots", monkeypatch, "e00_baselines", *options)
    expected = {
        f"{name}_{figure}.pdf"
        for name in names
        for figure in (
            "comparison_temp",
            "comparison_wind",
            "curves_temp",
            "curves_wind",
            "errors",
            "scatter",
            "roc",
        )
    }
    assert {path.name for path in figures.iterdir()} == expected


def test_invalid_configuration_stops_before_training(tmp_path, monkeypatch) -> None:
    (tmp_path / "good.toml").write_text(BASE, encoding="utf-8")
    (tmp_path / "bad.toml").write_text(BASE + "epochs = 3\n", encoding="utf-8")
    results = tmp_path / "results"
    files = (tmp_path / "good.toml", tmp_path / "bad.toml")

    with pytest.raises(ValueError, match="Unknown key training.epochs"):
        run_script(
            "run_experiment", monkeypatch, "--config", *files, "--results-dir", results
        )
    assert not results.exists()
