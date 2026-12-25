"""End-to-end tests of the command line scripts on small random data."""

import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from weather_mlp.config import RunConfig
from weather_mlp.experiment import evaluate_predictions
from weather_mlp.results import load_history, load_predictions, run_dir, save_run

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


def load_script(name: str, monkeypatch) -> ModuleType:
    specification = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(specification)
    # Dataclasses look for their module among the imported ones.
    monkeypatch.setitem(sys.modules, name, module)
    specification.loader.exec_module(module)
    return module


def run_script(name: str, monkeypatch, *arguments: object) -> None:
    module = load_script(name, monkeypatch)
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

    # Only the figures of the task of the chosen variant are drawn.
    chosen = tmp_path / "chosen"
    options = ("--variants", "temp_minmax", *paths, "--figures-dir", chosen)
    run_script("make_plots", monkeypatch, "e99_small", *options)
    assert {path.name for path in chosen.iterdir()} == {
        name for name in expected if "e99" in name and "wind" not in name
    } - {"e99_small_roc.pdf"}


def test_final_evaluation_stores_averaged_forecasts(
    small_data_dir, tmp_path, monkeypatch, capsys
) -> None:
    (tmp_path / "final.toml").write_text(
        BASE.replace('"base"', '"final"\nseeds = [0, 1]'), encoding="utf-8"
    )
    directory = tmp_path / "results"
    paths = ("--data-dir", small_data_dir, "--results-dir", directory)

    run_script(
        "evaluate_final", monkeypatch, "--config", tmp_path / "final.toml", *paths
    )

    output = capsys.readouterr().out
    names = {path.name for path in (directory / "final").iterdir()}
    assert names == {
        f"{model}_{phase}{suffix}"
        for phase in ("train", "refit")
        for model, suffix in (
            ("temp_base", ""),
            ("temp_base", "_mean"),
            ("temp_city_regression", ""),
        )
    }
    assert all(name in output for name in names)
    options = ("--split", "test", "--results-dir", directory)
    tables = ("--tables-dir", tmp_path / "tables")
    run_script("summarize_results", monkeypatch, "final", *options, *tables)
    summary = pd.read_csv(directory / "final" / "summary_test.csv", index_col=[0, 1])
    assert summary.loc[("final", "temp_base_refit"), "runs"] == 2

    # Networks of the second phase have no validation curves.
    figures = tmp_path / "figures"
    options = (*options, "--figures-dir", figures)
    shown = ("temp_base_refit", "temp_base_refit_mean")
    run_script("make_plots", monkeypatch, "final", "--variants", *shown, *options)
    assert {path.name for path in figures.iterdir()} == {
        f"final_{figure}_test.pdf"
        for figure in ("comparison_temp", "curves_temp", "errors", "scatter")
    }
    with pytest.raises(SystemExit, match="Unknown variants: temp_other"):
        run_script(
            "make_plots", monkeypatch, "final", "--variants", "temp_other", *options
        )


def test_errors_of_final_models_are_analyzed(
    small_data_dir, tmp_path, monkeypatch
) -> None:
    for task in ("temp", "wind"):
        text = BASE.replace('"base"', f'"{task}"').replace('"temp"', f'"{task}"')
        (tmp_path / f"{task}.toml").write_text(text, encoding="utf-8")
    config = tmp_path / "final.toml"
    config.write_text(
        '[experiment]\nname = "final"\nbases = ["temp.toml", "wind.toml"]\n'
        'seeds = [0, 1]\n\n[[variants]]\nname = "final"\n',
        encoding="utf-8",
    )
    results = tmp_path / "results"
    paths = ("--data-dir", small_data_dir, "--results-dir", results)
    run_script("evaluate_final", monkeypatch, "--config", config, *paths)

    tables, figures = tmp_path / "tables", tmp_path / "figures"
    options = ("--tables-dir", tables, "--figures-dir", figures)
    run_script("analyze_errors", monkeypatch, *paths, *options)

    assert {path.name for path in tables.iterdir()} == {
        f"final_{name}_test.tex" for name in ("cities", "seasons", "largest_errors")
    }
    assert {path.name for path in figures.iterdir()} == {
        f"final_{name}_test.pdf"
        for name in ("cities", "difficulty", "changes", "calibration", "wind_share")
    }
    # All tables describe the same windows as the stored metrics.
    run = results / "final" / "temp_final_refit_mean" / "seed_0"
    metrics = json.loads((run / "metrics.json").read_text("utf-8"))["test"]
    for name in ("cities", "seasons", "changes"):
        path = results / "final" / f"errors_{name}_test.csv"
        table = pd.read_csv(path, index_col="group")
        average = (table["n"] * table["hit_rate"]).sum() / table["n"].sum()
        assert average == pytest.approx(metrics["hit_rate"])
    summary = pd.read_csv(
        results / "final" / "errors_summary_test.csv", index_col="quantity"
    )["value"]
    calm = summary["share of calm days"]
    hits = calm * summary["hit rate on calm days"]
    hits += (1 - calm) * summary["hit rate on other days"]
    assert hits == pytest.approx(metrics["hit_rate"])
    assert "zima" in (tables / "final_seasons_test.tex").read_text("utf-8")
    assert "Alpha" in (tables / "final_cities_test.tex").read_text("utf-8")


def save_random_run(
    directory: Path, outputs: tuple[str, ...], random: np.random.Generator
) -> None:
    """Store a run with random predictions of 30 days of two cities."""
    parts = []
    for split, start in (("val", "2016-01-01"), ("test", "2017-01-01")):
        days = pd.date_range(start, periods=30)
        index = pd.MultiIndex.from_product(
            [["Alpha", "Beta"], days], names=["city", "date"]
        )
        for output in outputs:
            target = random.normal(10, 5, len(index))
            prediction = target + random.normal(0, 3, len(index))
            if output == "wind":
                target = (target > 10).astype(float)
                prediction = 1 / (1 + np.exp(10 - prediction))
            table = {"target": target, "prediction": prediction}
            parts.append(pd.DataFrame(table, index).assign(split=split, output=output))
    predictions = pd.concat(parts)[["split", "output", "target", "prediction"]]
    columns = [
        f"{split}_{name}"
        for split in ("train", "val")
        for name in ("loss", "hit_rate", "auc")
    ]
    save_run(
        directory,
        config={},
        meta={"n_parameters": 10, "best_epoch": 2, "git_commit": "0", "git_dirty": 0},
        metrics=evaluate_predictions(predictions),
        predictions=predictions,
        history=pd.DataFrame(
            random.random((4, len(columns))),
            columns=columns,
            index=pd.RangeIndex(1, 5, name="epoch"),
        ),
    )


def test_report_shows_stored_results(small_data_dir, tmp_path, monkeypatch) -> None:
    report = load_script("make_report", monkeypatch)
    names = {
        (series.experiment, f"{task}_{variant}")
        for series in report.SERIES.values()
        for variant in series.variants.values()
        for task in ("temp", "wind")
        if not variant.startswith("weight")
    }
    names |= {("e07_multitask", f"multitask_weight_{w}") for w in report.WIND_WEIGHTS}
    names |= {("e08_key_variants", f"temp_{v}") for v in report.KEY_VARIANTS.values()}
    names |= {
        ("e08_skipped_day", f"{task}_{variant}")
        for variant in report.SKIPPED_DAY_VARIANTS.values()
        for task in ("temp", "wind")
    }
    names |= {("e08_repeatability", f"{task}_base") for task in ("temp", "wind")}
    names |= {
        ("e16_combinations", pattern.format(row))
        for pattern in report.COMBINATION_COLUMNS.values()
        for row in report.COMBINATION_ROWS.values()
    }
    names |= {
        source
        for _, sources in report.FINAL_MODELS.values()
        for source in sources.values()
    }
    names |= {source for row in report.BASELINES.values() for source in row.values()}
    names |= {
        ("final", f"{task}_{variant}")
        for variant in report.FINAL_STEPS.values()
        for task in ("temp", "wind")
    }
    random = np.random.default_rng(0)
    results = tmp_path / "results"
    outputs = {
        "temp": ("temperature",),
        "wind": ("wind",),
        "multitask": ("temperature", "wind"),
    }
    for experiment, variant in sorted(names):
        for seed in (0, 1):
            save_random_run(
                run_dir(results, experiment, variant, seed),
                outputs[variant.split("_")[0]],
                random,
            )

    monkeypatch.setattr(report, "BOOTSTRAP_SAMPLES", 20)
    target = tmp_path / "report"
    arguments = ("--data-dir", small_data_dir, "--results-dir", results)
    monkeypatch.setattr(
        sys, "argv", ["make_report", *map(str, arguments), "--report-dir", str(target)]
    )
    report.main()

    tables = {path.stem.removeprefix("report_") for path in target.glob("tables/*")}
    assert tables == set(report.SERIES) | {
        "e00",
        "e08_key_variants",
        "e08_skipped_day",
        "e16",
        "final",
        "final_steps",
        "final_intervals",
    }
    assert {p.stem.removeprefix("report_") for p in target.glob("figures/*")} == {
        "autocorrelation",
        "wind_in_time",
        "base_curves",
        "target_curves",
        "e06_errors",
        "e07",
        "e08",
        "final",
        "forecasts",
    }

    # The table shows the mean over seeds of the stored metrics.
    text = (target / "tables" / "report_e01.tex").read_text("utf-8")
    hits = [
        json.loads(
            (
                run_dir(results, "e01_losses", "temp_mae", seed) / "metrics.json"
            ).read_text("utf-8")
        )["val"]["hit_rate"]
        for seed in (0, 1)
    ]
    row = next(line for line in text.splitlines() if line.startswith("  MAE &"))
    assert f"${100 * np.mean(hits):.1f} \\pm {100 * np.std(hits, ddof=1):.1f}$" in row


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
