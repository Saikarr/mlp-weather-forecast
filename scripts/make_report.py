"""Create the tables and figures of the final report from stored results.

Unlike ``make_plots.py``, which draws any experiment, this script knows the
experiments described in the report and gives their variants readable Polish
names. No network is trained. The files are called ``report_<name>``:

- data: strong wind in time and autocorrelation,
- experiments: a table of every series, learning curves and comparisons,
- final models: results on the test split, their intervals and forecasts.

Usage:
    uv run python scripts/make_report.py [--data-dir data]
        [--results-dir results] [--report-dir docs/report]
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from weather_mlp.baselines import temperature_climatology
from weather_mlp.comparison import block_bootstrap, paired_differences
from weather_mlp.daily import (
    DEFAULT_MIN_HOURS,
    STRONG_WIND_THRESHOLD,
    TEMPERATURE_TARGET,
    WIND_TARGET,
)
from weather_mlp.experiment import load_tables
from weather_mlp.metrics import HIT_THRESHOLD_C, roc_auc, roc_curve
from weather_mlp.reporting import (
    format_number,
    latex_table,
    save_figure,
    style_axes,
)
from weather_mlp.results import (
    find_runs,
    load_history,
    load_metrics,
    load_predictions,
    run_dir,
)
from weather_mlp.windows import INPUT_LAGS, SPLIT_RANGES, split_labels

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
GRAY, DARK = "#777777", "#444444"
SPLIT_COLORS = {"train": BLUE, "val": ORANGE, "test": GREEN}
SPLIT_NAMES = {"train": "uczący", "val": "walidacyjny", "test": "testowy"}
DENSITY_COLORS = LinearSegmentedColormap.from_list("density", ["#dbe8fb", "#0f3f8c"])

# Width of a figure that fills the text width of the report, in inches.
WIDTH = 6.4

# A day has weak wind when no hour reaches this speed.
WEAK_WIND_MS = 2.5
FORECAST_CITIES = ("Nahariyya", "New York", "Kansas City")
FORECAST_RANGE = ("2017-01-01", "2017-03-31")

DAYS_PER_BLOCK = 7
BOOTSTRAP_SAMPLES = 1000

# Column -> (header, task, metric, multiplier, decimal places).
METRIC_COLUMNS = {
    "hits": (r"Trafienia [\%]", "temp", "hit_rate", 100, 1),
    "mae": (r"MAE [$^{\circ}$C]", "temp", "mae", 1, 2),
    "rmse": (r"RMSE [$^{\circ}$C]", "temp", "rmse", 1, 2),
    "bias": (r"Obciążenie [$^{\circ}$C]", "temp", "bias", 1, 2),
    "auc": ("AUC", "wind", "auc", 1, 3),
}
# Columns of the tables that compare models of both tasks.
RESULT_COLUMNS = ("hits", "mae", "rmse", "auc")
RESULT_HEADER = [METRIC_COLUMNS[column][0] for column in RESULT_COLUMNS]


@dataclass(frozen=True)
class Series:
    """Variants of one experiment shown in the report, in the given order.

    ``variants`` maps Polish names to the names in the results without the
    prefix of the task. ``columns`` are keys of ``METRIC_COLUMNS`` or
    ``parameters`` and ``epoch``.
    """

    experiment: str
    variants: dict[str, str]
    columns: tuple[str, ...]


BOTH_TASKS = ("parameters", "hits", "mae", "rmse", "auc")
TEMPERATURE_ONLY = ("hits", "mae", "rmse", "bias", "epoch")

SERIES = {
    "learning_rate": Series(
        "learning_rate",
        {
            r"$\eta = 10^{-3}$": "1e-3",
            r"$\eta = 3 \cdot 10^{-4}$": "3e-4",
            r"$\eta = 10^{-4}$": "1e-4",
        },
        ("hits", "rmse", "auc", "epoch"),
    ),
    "e01": Series(
        "e01_losses",
        {
            "MSE (baza)": "mse",
            r"Huber, $\delta = 8$": "huber_8",
            r"Huber, $\delta = 4$": "huber_4",
            r"Huber, $\delta = 2$": "huber_2",
            r"Huber, $\delta = 1$": "huber_1",
            r"Huber, $\delta = 0.5$": "huber_0.5",
            "MAE": "mae",
        },
        TEMPERATURE_ONLY,
    ),
    "e02": Series(
        "e02_normalization",
        {
            "brak normalizacji": "none",
            "min-max": "minmax",
            "standaryzacja globalna (baza)": "standard",
            "standaryzacja per miasto": "per_city",
            "per miasto, cel też per miasto": "per_city_target",
        },
        ("hits", "mae", "rmse", "auc"),
    ),
    "e03": Series(
        "e03_city_encoding",
        {
            "brak kodu miasta": "none",
            "współrzędne geograficzne": "coordinates",
            "one-hot (baza)": "one_hot",
        },
        BOTH_TASKS,
    ),
    "e04": Series(
        "e04_temperature_target",
        {
            "wartość, skala globalna (baza)": "standard",
            "zmiana temperatury": "delta",
            "wartość, skala per miasto": "per_city",
        },
        TEMPERATURE_ONLY,
    ),
    "e05": Series(
        "e05_aggregation",
        {
            "spłaszczone dni (baza)": "flatten",
            "średnia i trend": "mean_trend",
            "sama średnia": "mean",
            "bloki dni 16-4": "blocks_16_4",
            "bloki dni 16-8": "blocks_16_8",
        },
        BOTH_TASKS,
    ),
    "e06": Series(
        "e06_skipped_day",
        {
            "bez dnia X (baza)": "direct",
            "pierwsza sieć zamrożona": "frozen",
            "uczenie łączne": "joint",
            "prawdziwy dzień X": "true_day",
        },
        BOTH_TASKS,
    ),
    "e07": Series(
        "e07_multitask",
        {
            "osobne modele (baza)": "separate",
            r"wspólny, $\lambda = 0.03$": "weight_0.03",
            r"wspólny, $\lambda = 0.1$": "weight_0.1",
            r"wspólny, $\lambda = 0.3$": "weight_0.3",
            r"wspólny, $\lambda = 1$": "weight_1",
            r"wspólny, $\lambda = 3$": "weight_3",
        },
        BOTH_TASKS,
    ),
}
WIND_WEIGHTS = (0.03, 0.1, 0.3, 1, 3)

# Comparisons repeated with 20 seeds, always with the first variant.
KEY_VARIANTS = {
    "konfiguracja bazowa": "base",
    "MAE": "mae",
    "cel jako zmiana": "delta",
    "wejścia per miasto": "inputs_per_city",
    "cel per miasto": "target_per_city",
    "wejścia i cel per miasto": "both_per_city",
    "współrzędne zamiast one-hot": "coordinates",
    "średnia i trend": "mean_trend",
    "bloki dni 16-4": "blocks_16_4",
    "bloki dni 16-8": "blocks_16_8",
}
SKIPPED_DAY_VARIANTS = {
    "bez dnia X (baza)": "direct",
    "sieć kontrolna": "no_day_x",
    "pierwsza sieć zamrożona": "frozen",
    "uczenie łączne": "joint",
}

COMBINATION_ROWS = {
    "globalne / wartość": "global",
    "globalne / zmiana": "delta",
    "per miasto / wartość per miasto": "city",
    "per miasto / zmiana": "city_delta",
}
COMBINATION_COLUMNS = {
    "MSE": "temp_mse_{}",
    "MAE": "temp_mae_{}",
    "MSE i dzień X": "temp_mse_{}_x",
    "MAE i dzień X": "temp_mae_{}_x",
}

# Name -> experiment and variant of the temperature and strong wind model.
BASELINES = {
    "klimatologia": {
        "temp": ("e00_baselines", "temp_climatology"),
        "wind": ("e00_baselines", "wind_climatology"),
    },
    "persistence": {
        "temp": ("e00_baselines", "temp_persistence"),
        "wind": ("e00_baselines", "wind_persistence"),
    },
    "regresja liniowa / logistyczna": {
        "temp": ("e00_baselines", "temp_linear"),
        "wind": ("e00_baselines", "wind_logistic"),
    },
    "regresja liniowa per miasto": {"temp": ("final", "temp_city_regression_train")},
    "sieć bazowa (20 ziaren)": {
        "temp": ("e08_repeatability", "temp_base"),
        "wind": ("e08_repeatability", "wind_base"),
    },
}

# Name -> training data, then the source of the model of each task.
FINAL_MODELS = {
    "klimatologia": (
        "uczący",
        {
            "temp": ("e00_baselines", "temp_climatology"),
            "wind": ("e00_baselines", "wind_climatology"),
        },
    ),
    "persistence": (
        "-",
        {
            "temp": ("e00_baselines", "temp_persistence"),
            "wind": ("e00_baselines", "wind_persistence"),
        },
    ),
    "regresja liniowa / logistyczna": (
        "uczący",
        {
            "temp": ("e00_baselines", "temp_linear"),
            "wind": ("e00_baselines", "wind_logistic"),
        },
    ),
    "regresja liniowa per miasto": (
        "oba",
        {"temp": ("final", "temp_city_regression_refit")},
    ),
} | {
    name: (
        "oba",
        {task: ("final", f"{task}_{variant}") for task in ("temp", "wind")},
    )
    for name, variant in {
        "sieć bazowa, pojedyncza": "base_refit",
        "sieć bazowa, średnia z 20": "base_refit_mean",
        "sieć końcowa, pojedyncza": "final_refit",
        "sieć końcowa, średnia z 20": "final_refit_mean",
    }.items()
}
FINAL_STEPS = {
    ("bazowy, pojedynczy", "uczący"): "base_train",
    ("końcowy, pojedynczy", "uczący"): "final_train",
    ("końcowy, pojedynczy", "oba"): "final_refit",
    ("końcowy, średnia z 20", "uczący"): "final_train_mean",
    ("końcowy, średnia z 20", "oba"): "final_refit_mean",
}
# Models compared with the averaged final model of the same task.
INTERVAL_REFERENCES = {
    "średnia z 20 sieci bazowych": {
        "temp": ("final", "temp_base_refit_mean"),
        "wind": ("final", "wind_base_refit_mean"),
    },
    "regresja liniowa per miasto": {"temp": ("final", "temp_city_regression_refit")},
    "regresja liniowa / logistyczna": {
        "temp": ("e00_baselines", "temp_linear"),
        "wind": ("e00_baselines", "wind_logistic"),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--report-dir", type=Path, default=Path("docs/report"))
    return parser.parse_args()


# ---------------------------------------------------------------- results


def runs_of(metrics: pd.DataFrame, variant: str, task: str) -> pd.DataFrame | None:
    """Return the runs of a variant that predicts the output of the given task."""
    for prefix in (task, "multitask"):
        name = f"{prefix}_{variant}"
        if name in metrics.index.get_level_values("variant"):
            return metrics.xs(name, level="variant")
    return None


def histories_of(results_dir: Path, experiment: str, variant: str) -> list:
    """Return the training histories of all seeds of a variant."""
    return [
        load_history(path)
        for (name, _), path in find_runs(results_dir, experiment).items()
        if name == variant
    ]


def predictions_of(
    results_dir: Path, experiment: str, variant: str, split: str, seed: int = 0
) -> pd.DataFrame:
    table = load_predictions(run_dir(results_dir, experiment, variant, seed))
    return table[table["split"] == split]


# ---------------------------------------------------------------- tables


def mean_and_spread(values: pd.Series, factor: float, places: int) -> str:
    """Format the mean over seeds with the standard deviation, if there is one."""
    values = factor * values
    mean = format_number(values.mean(), places)
    if len(values) < 2:
        return f"${mean}$"
    return rf"${mean} \pm {format_number(values.std(), places)}$"


def series_table(series: Series, metrics: pd.DataFrame) -> str:
    """Return one row per variant with the results of both of its networks."""
    header = ["Wariant"]
    for column in series.columns:
        other = {"parameters": "Parametry", "epoch": "Epoka"}
        header.append(other.get(column) or METRIC_COLUMNS[column][0])
    rows = []
    for label, variant in series.variants.items():
        runs = {task: runs_of(metrics, variant, task) for task in ("temp", "wind")}
        present = [table for table in runs.values() if table is not None]
        cells = [label]
        for column in series.columns:
            if column == "parameters":
                separate = variant == "separate"
                count = f"{int(present[0]['n_parameters'].iloc[0])}"
                cells.append(rf"$2 \times {count}$" if separate else count)
            elif column == "epoch":
                epochs = [f"{table['best_epoch'].mean():.0f}" for table in present]
                cells.append(" / ".join(epochs))
            else:
                _, task, metric, factor, places = METRIC_COLUMNS[column]
                table = runs[task]
                cells.append(
                    "-"
                    if table is None
                    else mean_and_spread(table[metric], factor, places)
                )
        rows.append(cells)
    return latex_table(header, rows)


def model_cells(
    sources: dict[str, tuple[str, str]], metrics: dict[str, pd.DataFrame]
) -> list[str]:
    """Return the ``RESULT_COLUMNS`` of a model, "-" for a task it does not solve."""
    cells = []
    for column in RESULT_COLUMNS:
        _, task, metric, factor, places = METRIC_COLUMNS[column]
        if task not in sources:
            cells.append("-")
            continue
        experiment, variant = sources[task]
        runs = metrics[experiment].xs(variant, level="variant")
        cells.append(mean_and_spread(runs[metric], factor, places))
    return cells


def baselines_table(results_dir: Path) -> str:
    """Compare the base network with the reference predictors."""
    experiments = {source[0] for row in BASELINES.values() for source in row.values()}
    metrics = {name: load_metrics(results_dir, [name]) for name in experiments}
    rows = [
        [label, *model_cells(sources, metrics)] for label, sources in BASELINES.items()
    ]
    return latex_table(["Predyktor", *RESULT_HEADER], rows)


def signed(value: float, places: int) -> str:
    text = format_number(value, places)
    return f"${text}$" if text.startswith("-") else f"$+{text}$"


def differences_table(
    metrics: pd.DataFrame, variants: dict[str, str], outputs: tuple[str, ...]
) -> str:
    """Compare variants with the first one, seed by seed."""
    header = ["Wariant"]
    comparisons = {}
    for column in outputs:
        name, task, metric, factor, places = METRIC_COLUMNS[column]
        header += [name, "Różnica", "Lepszy dla"]
        values = pd.concat(
            {
                label: factor * runs_of(metrics, variant, task)[metric].droplevel(0)
                for label, variant in variants.items()
            },
            names=["variant"],
        )
        baseline = next(iter(variants))
        comparisons[column] = values, paired_differences(values, baseline), places
    rows = []
    for label in variants:
        cells = [label]
        for values, differences, places in comparisons.values():
            cells.append(mean_and_spread(values.loc[label], 1, places))
            if label not in differences.index:
                cells += ["-", "-"]
                continue
            row = differences.loc[label]
            # One more decimal place, since the differences are small.
            error = format_number(row["standard_error"], places + 1)
            difference = signed(row["difference"], places + 1).removesuffix("$")
            cells.append(rf"{difference} \pm {error}$")
            cells.append(f"{int(row['wins'])}/{int(row['seeds'])}")
        rows.append(cells)
    return latex_table(header, rows)


def combinations_table(metrics: pd.DataFrame) -> str:
    """Return the hit rates of all combinations, the best one in bold."""
    hits = 100 * metrics["hit_rate"].droplevel("experiment")
    best = hits.groupby(level="variant").mean().idxmax()
    rows = []
    for label, name in COMBINATION_ROWS.items():
        cells = [label]
        for pattern in COMBINATION_COLUMNS.values():
            variant = pattern.format(name)
            text = mean_and_spread(hits.loc[variant], 1, 1)
            cells.append(rf"$\mathbf{{{text[1:-1]}}}$" if variant == best else text)
        rows.append(cells)
    return latex_table(["Skale wejść / cel", *COMBINATION_COLUMNS], rows)


def final_table(metrics: dict[str, pd.DataFrame]) -> str:
    """Return the results of the models on the test split, the last one in bold."""
    rows = [
        [name, data, *model_cells(sources, metrics)]
        for name, (data, sources) in FINAL_MODELS.items()
    ]
    rows[-1] = [
        rf"$\mathbf{{{cell[1:-1]}}}$" if cell.startswith("$") else rf"\textbf{{{cell}}}"
        for cell in rows[-1]
    ]
    return latex_table(["Model", "Uczony na", *RESULT_HEADER], rows)


def steps_table(val: pd.DataFrame, test: pd.DataFrame) -> str:
    """Show how every decision changes the results on both splits."""
    rows = []
    for (model, data), variant in FINAL_STEPS.items():
        cells = [model, data]
        for column in ("hits", "auc"):
            _, task, metric, factor, places = METRIC_COLUMNS[column]
            for metrics in (val, test):
                # Models that learned from the validation split are not evaluated on it.
                name = f"{task}_{variant}"
                known = name in metrics.index.get_level_values("variant")
                values = metrics.xs(name, level="variant")[metric] if known else None
                cells.append(
                    format_number(factor * values.mean(), places) if known else "-"
                )
        rows.append(cells)
    header = [
        "Model",
        "Uczony na",
        r"Trafienia wal. [\%]",
        r"Trafienia test. [\%]",
        "AUC wal.",
        "AUC test.",
    ]
    return latex_table(header, rows)


def intervals_table(results_dir: Path) -> str:
    """Compare the final models with others, with weekly bootstrap intervals."""

    def hit_rate(table: pd.DataFrame) -> Callable[[np.ndarray], float]:
        hits = (table["prediction"] - table["target"]).abs() <= HIT_THRESHOLD_C
        values = hits.to_numpy()
        return lambda rows: 100 * values[rows].mean()

    def auc(table: pd.DataFrame) -> Callable[[np.ndarray], float]:
        labels, scores = (table[c].to_numpy() for c in ("target", "prediction"))
        return lambda rows: roc_auc(labels[rows], scores[rows])

    tasks = {"temp": (hit_rate, 1), "wind": (auc, 3)}
    rows = []
    for name, references in INTERVAL_REFERENCES.items():
        cells = [name]
        for task, (score_of, places) in tasks.items():
            if task not in references:
                cells.append("-")
                continue
            final = predictions_of(
                results_dir, "final", f"{task}_final_refit_mean", "test"
            )
            other = predictions_of(results_dir, *references[task], "test")
            if not final.index.equals(other.index):
                raise ValueError(f"{name} and the final model have other windows")
            dates = pd.DatetimeIndex(final.index.get_level_values("date"))
            weeks = (dates - dates.min()).days.to_numpy() // DAYS_PER_BLOCK
            of_final, of_other = score_of(final), score_of(other)

            def difference(rows, of_final=of_final, of_other=of_other) -> float:
                return of_final(rows) - of_other(rows)

            samples = block_bootstrap(difference, weeks, BOOTSTRAP_SAMPLES)
            low, high = np.quantile(samples, [0.025, 0.975])
            cells.append(
                f"{signed(difference(np.arange(len(final))), places)} "
                f"({format_number(low, places)} do {format_number(high, places)})"
            )
        rows.append(cells)
    return latex_table(["Model końcowy wobec", "Trafienia [pp.]", "AUC"], rows)


# ---------------------------------------------------------------- data figures


def plot_wind_in_time(daily: pd.DataFrame) -> plt.Figure:
    """Draw the shares of days with strong and weak wind in consecutive months."""
    speed = daily["wind_speed_max"].dropna()
    months = pd.DatetimeIndex(speed.index.get_level_values("date")).to_period("M")
    panels = (
        ("silny wiatr [% dni]", speed >= STRONG_WIND_THRESHOLD),
        ("słaby wiatr [% dni]", speed < WEAK_WIND_MS),
    )
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(WIDTH, 2.9),
        sharex=True,
        height_ratios=[1.5, 1],
        layout="constrained",
    )
    for ax, (label, selected) in zip(axes, panels, strict=True):
        share = 100 * selected.groupby(months).mean()
        split = split_labels(share.index.to_timestamp())
        style_axes(ax)
        ax.plot(share.index.to_timestamp(), share, color="#c4c4c4", lw=1)
        for name, color in SPLIT_COLORS.items():
            part = share[split == name]
            times = part.index.to_timestamp()
            ax.plot(times, part, color=color, marker="o", ms=4, lw=1.6)
            if ax is axes[0]:
                ax.annotate(
                    f"zbiór {SPLIT_NAMES[name]}",
                    (times[len(times) // 2], 1),
                    xycoords=("data", "axes fraction"),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=DARK,
                )
        ax.set_ylim(bottom=0)
        ax.set_ylabel(label, fontsize=8)
    return fig


def autocorrelation(daily: pd.DataFrame, max_lag: int = 7) -> pd.DataFrame:
    """Return the mean autocorrelation of the training days of all cities."""
    start, end = SPLIT_RANGES["train"]
    days = pd.date_range(start, end)
    tables = {
        "temperatura": daily[TEMPERATURE_TARGET].unstack("city").reindex(days),
        "silny wiatr": daily[WIND_TARGET].astype(float).unstack("city").reindex(days),
    }
    climatology = temperature_climatology(daily)
    normal = climatology.loc[np.minimum(days.day_of_year, 365)].set_axis(days)
    tables["odchylenie temperatury od normy"] = tables["temperatura"] - normal
    return pd.DataFrame(
        {
            name: {
                lag: np.mean([table[city].autocorr(lag) for city in table])
                for lag in range(1, max_lag + 1)
            }
            for name, table in tables.items()
        }
    )


def plot_autocorrelation(table: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.6, 2.3), layout="constrained")
    style_axes(ax)
    names = ["temperatura", "odchylenie temperatury od normy", "silny wiatr"]
    for name, color in zip(names, (BLUE, ORANGE, GREEN), strict=True):
        ax.plot(table.index, table[name], marker="o", ms=5, color=color, label=name)
    ax.axvline(min(INPUT_LAGS), color=GRAY, ls="--", lw=1)
    ax.set_xlabel("przesunięcie [dni]", fontsize=9)
    ax.set_ylabel("autokorelacja", fontsize=9)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(1, 0.82))
    return fig


# ---------------------------------------------------------------- result figures


def draw_curve(
    ax: plt.Axes, histories: list, column: str, factor: float, color: str, label: str
) -> None:
    """Draw the mean and standard deviation over seeds in consecutive epochs."""
    n_epochs = min(len(history) for history in histories)
    values = factor * np.stack(
        [history[column].to_numpy()[:n_epochs] for history in histories]
    )
    epochs = np.arange(1, n_epochs + 1)
    mean, std = values.mean(axis=0), values.std(axis=0)
    ax.plot(epochs, mean, color=color, lw=1.8, label=label)
    ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.2, lw=0)
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))


def plot_base_curves(results_dir: Path) -> plt.Figure:
    """Draw the loss and the main metric of the base networks of both tasks."""
    panels = (
        ("temp_base", "loss", 1, "koszt (MSE)"),
        ("temp_base", "hit_rate", 100, "trafienia [%]"),
        ("wind_base", "loss", 1, "koszt (BCE)"),
        ("wind_base", "auc", 1, "AUC"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.6), layout="constrained")
    for ax, (variant, name, factor, label) in zip(axes.flat, panels, strict=True):
        histories = histories_of(results_dir, "e08_repeatability", variant)
        style_axes(ax)
        for split in ("train", "val"):
            draw_curve(
                ax,
                histories,
                f"{split}_{name}",
                factor,
                SPLIT_COLORS[split],
                f"zbiór {SPLIT_NAMES[split]}",
            )
        ax.set_xlabel("epoka", fontsize=9)
        ax.set_ylabel(label, fontsize=9)
    axes[0, 0].set_title("temperatura, koszt", fontsize=9)
    axes[0, 1].set_title("temperatura, miara główna", fontsize=9)
    axes[1, 0].set_title("silny wiatr, koszt", fontsize=9)
    axes[1, 1].set_title("silny wiatr, miara główna", fontsize=9)
    axes[0, 0].legend(fontsize=8, frameon=False)
    return fig


def plot_target_curves(results_dir: Path) -> plt.Figure:
    """Draw the hit rates of temperature models that learn different targets."""
    fig, ax = plt.subplots(figsize=(4.6, 2.6), layout="constrained")
    style_axes(ax)
    variants = {
        "zmiana, MSE": "temp_delta",
        "wartość, MSE (baza)": "temp_base",
        "wartość, MAE": "temp_mae",
    }
    for color, (name, variant) in zip(
        (BLUE, ORANGE, GREEN), variants.items(), strict=True
    ):
        histories = histories_of(results_dir, "e08_key_variants", variant)
        draw_curve(ax, histories, "val_hit_rate", 100, color, name)
    ax.set_xlabel("epoka", fontsize=9)
    ax.set_ylabel("trafienia [%]", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    return fig


def plot_key_variants(metrics: pd.DataFrame, linear_hits: float) -> plt.Figure:
    """Draw every seed as a dot, with the mean and standard deviation above.

    The dashed line is the hit rate of the linear regression, in percent.
    """
    fig, ax = plt.subplots(
        figsize=(5.2, 0.27 * len(KEY_VARIANTS) + 0.8), layout="constrained"
    )
    style_axes(ax, grid_axis="x")
    for row, variant in enumerate(KEY_VARIANTS.values()):
        seeds = 100 * runs_of(metrics, variant, "temp")["hit_rate"].to_numpy()
        color = ORANGE if row == 0 else BLUE
        ax.scatter(seeds, np.full(len(seeds), row + 0.2), s=10, color=color, alpha=0.4)
        ax.errorbar(
            seeds.mean(),
            row - 0.12,
            xerr=seeds.std(ddof=1),
            fmt="o",
            ms=6,
            color=color,
            elinewidth=1.8,
        )
    ax.axvline(linear_hits, color=GRAY, ls="--", lw=1.1)
    ax.annotate(
        "regresja liniowa",
        (linear_hits, 1),
        xycoords=("data", "axes fraction"),
        xytext=(0, 2),
        textcoords="offset points",
        ha="center",
        fontsize=7.5,
        color=DARK,
    )
    ax.set_yticks(range(len(KEY_VARIANTS)), KEY_VARIANTS)
    ax.set_ylim(len(KEY_VARIANTS) - 0.45, -0.55)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("trafienia [%]", fontsize=9)
    return fig


def plot_error_histograms(tables: dict[str, pd.DataFrame]) -> plt.Figure:
    """Draw the errors of several models, larger errors in the outermost bins."""
    fig, axes = plt.subplots(
        1,
        len(tables),
        figsize=(WIDTH, 2.1),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    bins = np.arange(-12, 12.5, 0.5)
    for ax, (name, table) in zip(axes.flat, tables.items(), strict=True):
        error = (table["prediction"] - table["target"]).to_numpy()
        hits = 100 * np.mean(np.abs(error) <= HIT_THRESHOLD_C)
        style_axes(ax)
        ax.axvspan(-HIT_THRESHOLD_C, HIT_THRESHOLD_C, color=GREEN, alpha=0.18, lw=0)
        ax.hist(
            np.clip(error, bins[0], bins[-1]),
            bins=bins,
            weights=np.full(len(error), 100 / len(error)),
            color=BLUE,
            rwidth=0.85,
        )
        ax.set_title(f"{name}, trafienia {hits:.1f}%", fontsize=9)
        ax.set_xlabel("błąd prognozy [\N{DEGREE SIGN}C]", fontsize=9)
    axes[0, 0].set_ylabel("okna [%]", fontsize=9)
    return fig


def plot_wind_weights(metrics: pd.DataFrame) -> plt.Figure:
    """Draw the results of the joint model for every weight of the wind loss."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), layout="constrained")
    for ax, column in zip(axes, ("hits", "auc"), strict=True):
        _, task, metric, factor, _ = METRIC_COLUMNS[column]
        style_axes(ax)
        separate = factor * runs_of(metrics, "separate", task)[metric]
        ax.axhspan(
            separate.mean() - separate.std(),
            separate.mean() + separate.std(),
            color=ORANGE,
            alpha=0.2,
            lw=0,
        )
        ax.axhline(separate.mean(), color=ORANGE, lw=1.6, label="osobne modele")
        values = [
            factor * runs_of(metrics, f"weight_{weight}", task)[metric]
            for weight in WIND_WEIGHTS
        ]
        ax.errorbar(
            WIND_WEIGHTS,
            [runs.mean() for runs in values],
            yerr=[runs.std() for runs in values],
            color=BLUE,
            marker="o",
            ms=6,
            lw=1.8,
            label="wspólny model",
        )
        ax.set_xscale("log")
        ax.set_xticks(WIND_WEIGHTS, [f"{weight:g}" for weight in WIND_WEIGHTS])
        ax.minorticks_off()
        ax.set_xlabel(r"waga kosztu wiatru $\lambda$", fontsize=9)
        ax.set_ylabel("trafienia [%]" if column == "hits" else "AUC", fontsize=9)
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")
    return fig


def plot_final(temperature: pd.DataFrame, wind: dict[str, pd.DataFrame]) -> plt.Figure:
    """Draw true and predicted temperatures (left) and ROC curves (right)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained")
    style_axes(left)
    pair = temperature[["target", "prediction"]]
    low, high = pair.min().min(), pair.max().max()
    left.hexbin(
        pair["target"],
        pair["prediction"],
        gridsize=40,
        extent=(low, high, low, high),
        bins="log",
        mincnt=1,
        cmap=DENSITY_COLORS,
        linewidths=0.1,
    )
    left.plot([low, high], [low, high], color=DARK, lw=1, ls="--")
    left.set_aspect("equal")
    left.set_xlabel("prawdziwa temperatura [\N{DEGREE SIGN}C]", fontsize=9)
    left.set_ylabel("przewidziana temperatura [\N{DEGREE SIGN}C]", fontsize=9)

    style_axes(right)
    right.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
    colors = (BLUE, ORANGE, GREEN, GRAY)
    for color, (name, table) in zip(colors, wind.items(), strict=True):
        labels, scores = (table[c].to_numpy() for c in ("target", "prediction"))
        false_positives, true_positives, _ = roc_curve(labels, scores)
        label = f"{name} ({roc_auc(labels, scores):.3f})"
        right.plot(false_positives, true_positives, color=color, lw=1.6, label=label)
    right.set_aspect("equal")
    right.set_xlabel("odsetek fałszywych alarmów", fontsize=9)
    right.set_ylabel("odsetek wykrytych dni", fontsize=9)
    right.legend(fontsize=7.5, frameon=False, loc="lower right")
    return fig


def plot_forecasts(predictions: pd.DataFrame) -> plt.Figure:
    """Draw the forecast of the final model for consecutive days of some cities."""
    known = predictions.index.get_level_values("city").unique()
    cities = [city for city in FORECAST_CITIES if city in known] or list(known[:1])
    start, end = (pd.Timestamp(day) for day in FORECAST_RANGE)
    fig, axes = plt.subplots(
        len(cities),
        1,
        figsize=(WIDTH, 1.1 * len(cities) + 0.3),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, city in zip(axes.flat, cities, strict=True):
        rows = predictions.xs(city, level="city").loc[start:end]
        rows = rows.reindex(pd.date_range(start, end))
        style_axes(ax)
        ax.fill_between(
            rows.index,
            rows["target"] - HIT_THRESHOLD_C,
            rows["target"] + HIT_THRESHOLD_C,
            color=GRAY,
            alpha=0.25,
            lw=0,
            label="przedział trafień",
        )
        ax.plot(rows.index, rows["target"], color=DARK, lw=1.3, label="prawda")
        ax.plot(rows.index, rows["prediction"], color=BLUE, lw=1.8, label="prognoza")
        ax.set_title(city, fontsize=9)
        ax.set_ylabel("[\N{DEGREE SIGN}C]", fontsize=9)
    ticks = pd.date_range(start, end, freq="14D")
    axes[-1, 0].set_xticks(ticks, [day.strftime("%d.%m") for day in ticks])
    axes[0, 0].legend(fontsize=8, frameon=False, ncols=3, loc="upper left")
    low, high = axes[0, 0].get_ylim()
    axes[0, 0].set_ylim(low, high + 0.3 * (high - low))
    return fig


# ---------------------------------------------------------------- main


def data_figures(data_dir: Path) -> dict[str, plt.Figure]:
    daily, _ = load_tables(data_dir, DEFAULT_MIN_HOURS)
    dates = pd.DatetimeIndex(daily.index.get_level_values("date"))
    daily = daily[split_labels(dates) != ""]
    correlations = autocorrelation(daily)
    print(f"\nAutocorrelation\n{correlations.round(3).to_string()}\n")
    return {
        "wind_in_time": plot_wind_in_time(daily),
        "autocorrelation": plot_autocorrelation(correlations),
    }


def experiment_outputs(results_dir: Path) -> tuple[dict[str, str], dict]:
    metrics = {
        name: load_metrics(results_dir, [series.experiment])
        for name, series in SERIES.items()
    }
    repeated = load_metrics(results_dir, ["e08_key_variants"])
    skipped_day = load_metrics(results_dir, ["e08_skipped_day"])
    tables = {name: series_table(SERIES[name], metrics[name]) for name in SERIES}
    tables["e00"] = baselines_table(results_dir)
    tables["e08_key_variants"] = differences_table(repeated, KEY_VARIANTS, ("hits",))
    tables["e08_skipped_day"] = differences_table(
        skipped_day, SKIPPED_DAY_VARIANTS, ("hits", "auc")
    )
    combinations = load_metrics(results_dir, ["e16_combinations"])
    tables["e16"] = combinations_table(combinations)
    hits = 100 * combinations["hit_rate"].droplevel("experiment")
    best = hits.groupby(level="variant").mean().idxmax()
    differences = paired_differences(hits, best).sort_values("difference")
    print(f"Hit rates compared with {best}\n{differences.round(2).to_string()}\n")

    linear = load_metrics(results_dir, ["e00_baselines"])
    linear_hits = linear.xs("temp_linear", level="variant")["hit_rate"].mean()
    figures = {
        "base_curves": plot_base_curves(results_dir),
        "target_curves": plot_target_curves(results_dir),
        "e07": plot_wind_weights(metrics["e07"]),
        "e08": plot_key_variants(repeated, 100 * linear_hits),
        "e06_errors": plot_error_histograms(
            {
                name: pd.concat(
                    predictions_of(
                        results_dir, "e06_skipped_day", f"temp_{variant}", "val", seed
                    )
                    for seed in range(len(runs_of(metrics["e06"], variant, "temp")))
                )
                for name, variant in (
                    ("bez dnia X", "direct"),
                    ("prawdziwy dzień X", "true_day"),
                )
            }
        ),
    }
    return tables, figures


def final_outputs(results_dir: Path) -> tuple[dict[str, str], dict]:
    test = {
        name: load_metrics(results_dir, [name], "test")
        for name in ("e00_baselines", "final")
    }
    tables = {
        "final": final_table(test),
        "final_steps": steps_table(load_metrics(results_dir, ["final"]), test["final"]),
        "final_intervals": intervals_table(results_dir),
    }
    temperature = predictions_of(results_dir, "final", "temp_final_refit_mean", "test")
    wind = {
        name: predictions_of(results_dir, *source, "test")
        for name, source in {
            "sieć końcowa": ("final", "wind_final_refit_mean"),
            "regresja logistyczna": ("e00_baselines", "wind_logistic"),
            "klimatologia": ("e00_baselines", "wind_climatology"),
            "persistence": ("e00_baselines", "wind_persistence"),
        }.items()
    }
    figures = {
        "final": plot_final(temperature, wind),
        "forecasts": plot_forecasts(temperature),
    }
    return tables, figures


def main() -> None:
    args = parse_args()
    figures = data_figures(args.data_dir)
    tables = {}
    for outputs in (experiment_outputs, final_outputs):
        new_tables, new_figures = outputs(args.results_dir)
        tables |= new_tables
        figures |= new_figures

    for name, text in tables.items():
        path = args.report_dir / "tables" / f"report_{name}.tex"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"Saved {path}")
    for name, fig in figures.items():
        save_figure(fig, args.report_dir / "figures" / f"report_{name}.pdf")


if __name__ == "__main__":
    main()
