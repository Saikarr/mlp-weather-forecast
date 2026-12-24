"""Analyze the errors of the final models on the test windows.

Uses the predictions stored by ``evaluate_final.py``, no network is trained.
Tables, saved as LaTeX with Polish headers and as CSV with more columns:

- ``cities`` and ``seasons``: metrics of both tasks in every city and season,
- ``largest_errors``: days with the largest temperature errors,
- ``changes`` (CSV only): results for similar changes of temperature.

Figures:

- ``cities``: hit rate of the model and of persistence in every city,
- ``difficulty``: temperature error and mean change of temperature in cities,
- ``changes``: hit rate and predicted change for similar true changes,
- ``calibration``: observed share of strong wind for similar probabilities,
- ``wind_share``: observed and predicted share of strong wind in every month.

Usage:
    uv run python scripts/analyze_errors.py [--experiment final]
        [--data-dir data] [--results-dir results]
        [--tables-dir docs/report/tables] [--figures-dir docs/report/figures]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from weather_mlp.daily import DEFAULT_MIN_HOURS
from weather_mlp.error_analysis import (
    largest_errors,
    temperature_by_change,
    temperature_by_group,
    temperature_errors,
    wind_by_group,
)
from weather_mlp.experiment import load_tables
from weather_mlp.metrics import SEASONS, calibration_table, season_of
from weather_mlp.reporting import (
    format_number,
    latex_table,
    save_figure,
    style_axes,
)
from weather_mlp.results import load_predictions, run_dir

# Averaged forecasts: learned from the training and validation windows, and,
# where the validation windows are evaluated, from the training windows only.
TEMPERATURE_MODEL = "temp_final_refit_mean"
WIND_MODEL = "wind_final_refit_mean"
WIND_MODEL_BEFORE_REFIT = "wind_final_train_mean"

N_LARGEST_ERRORS = 10
CHANGE_EDGES_C = (-10, -6, -4, -2, 2, 4, 6, 10)

MODEL_COLOR = "#257de0"
SECOND_COLOR = "#f47230"
THIRD_COLOR = "#00b894"
REFERENCE_COLOR = "#777777"

SEASON_NAMES = {
    "winter": "zima",
    "spring": "wiosna",
    "summer": "lato",
    "autumn": r"jesie\'n",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", default="final")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--tables-dir", type=Path, default=Path("docs/report/tables"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/report/figures"))
    return parser.parse_args()


def dates_of(table: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(table.index.get_level_values("date"))


# ---------------------------------------------------------------- tables


def group_table(temperature: pd.DataFrame, wind: pd.DataFrame, first: str) -> str:
    """Return a LaTeX table with the metrics of both tasks in every group."""
    header = [
        first,
        r"Trafienia [\%]",
        r"Persistence [\%]",
        r"MAE [$^{\circ}$C]",
        r"\'Sr. zmiana [$^{\circ}$C]",
        "AUC",
        r"Silny wiatr [\%]",
        r"Prognoza [\%]",
    ]
    rows = [
        [
            str(group),
            format_number(100 * values["hit_rate"], 1),
            format_number(100 * values["persistence_hit_rate"], 1),
            format_number(values["mae"], 2),
            format_number(values["mean_change"], 2),
            format_number(wind.at[group, "auc"], 3),
            format_number(100 * wind.at[group, "observed_share"], 1),
            format_number(100 * wind.at[group, "predicted_share"], 1),
        ]
        for group, values in temperature.iterrows()
    ]
    return latex_table(header, rows)


def largest_errors_table(errors: pd.DataFrame) -> str:
    header = [
        "Miasto",
        "Data",
        r"Ostatni dzie\'n [$^{\circ}$C]",
        r"Prawda [$^{\circ}$C]",
        r"Prognoza [$^{\circ}$C]",
        r"B{\l}\k{a}d [$^{\circ}$C]",
    ]
    rows = [
        [
            city,
            str(date.date()),
            *(
                format_number(values[column], 1)
                for column in ("last_input", "target", "prediction", "error")
            ),
        ]
        for (city, date), values in errors.iterrows()
    ]
    return latex_table(header, rows)


# ---------------------------------------------------------------- figures


def plot_cities(cities: pd.DataFrame) -> plt.Figure:
    """Draw the hit rate of the model and of persistence, the best city on top."""
    cities = cities.sort_values("hit_rate")
    rows = np.arange(len(cities))
    model, persistence = 100 * cities["hit_rate"], 100 * cities["persistence_hit_rate"]
    fig, ax = plt.subplots(
        figsize=(5.8, 0.19 * len(cities) + 1.2), layout="constrained"
    )
    style_axes(ax, grid_axis="x")
    ax.hlines(rows, persistence, model, color="#c9c9c9", lw=1.5)
    ax.scatter(persistence, rows, s=24, color=REFERENCE_COLOR, label="persistence")
    ax.scatter(model, rows, s=34, color=MODEL_COLOR, label="final model")
    ax.set_yticks(rows, cities.index)
    ax.set_ylim(-0.7, len(cities) - 0.3)
    ax.set_xlabel("hit rate [%]", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    return fig


def plot_difficulty(by_season: dict[str, pd.DataFrame]) -> plt.Figure:
    """Draw the MAE against the mean change of temperature, one dot per city."""
    limit = 1.05 * max(table["mean_change"].max() for table in by_season.values())
    fig, axes = plt.subplots(
        1,
        len(by_season),
        figsize=(max(2.2 * len(by_season), 4), 2.7),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, (season, table) in zip(axes.flat, by_season.items(), strict=True):
        style_axes(ax)
        ax.plot([0, limit], [0, limit], color=REFERENCE_COLOR, ls="--", lw=1)
        ax.scatter(table["mean_change"], table["mae"], s=16, color=MODEL_COLOR)
        ax.set_title(season, fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
    fig.supxlabel("mean change of temperature since the last input day [C]", fontsize=9)
    fig.supylabel("MAE [C]", fontsize=9)
    axes[0, 0].annotate(
        "persistence",
        (0.62 * limit, 0.62 * limit),
        xytext=(-3, 3),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color="#444444",
    )
    return fig


def interval_label(interval: pd.Interval) -> str:
    if np.isinf(interval.left):
        return f"< {interval.right:g}"
    if np.isinf(interval.right):
        return f"> {interval.left:g}"
    return f"{interval.left:g} to {interval.right:g}"


def plot_changes(changes: pd.DataFrame) -> plt.Figure:
    """Draw the hit rate (left) and the mean predicted change (right)."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.4, 3.3), width_ratios=[1.35, 1], layout="constrained"
    )
    style_axes(left, grid_axis="y")
    bars = left.bar(
        [interval_label(interval) for interval in changes.index],
        100 * changes["hit_rate"],
        color=MODEL_COLOR,
        width=0.75,
    )
    left.bar_label(bars, fmt="%.0f", fontsize=8, color="#444444", padding=1)
    left.tick_params(axis="x", rotation=45)
    left.set_xlabel("true change of temperature [C]", fontsize=9)
    left.set_ylabel("hit rate [%]", fontsize=9)

    style_axes(right)
    limit = 1.1 * changes["change"].abs().max()
    right.plot([-limit, limit], [-limit, limit], color=REFERENCE_COLOR, ls="--", lw=1)
    right.plot(
        changes["change"],
        changes["predicted_change"],
        color=MODEL_COLOR,
        marker="o",
        ms=5,
        lw=1.8,
    )
    right.set_aspect("equal")
    right.set_xlabel("mean true change [C]", fontsize=9)
    right.set_ylabel("mean predicted change [C]", fontsize=9)
    return fig


def plot_calibration(tables: dict[str, pd.DataFrame]) -> plt.Figure:
    """Draw one reliability curve per table."""
    fig, ax = plt.subplots(figsize=(4.6, 4.5), layout="constrained")
    style_axes(ax)
    ax.plot([0, 1], [0, 1], color=REFERENCE_COLOR, ls="--", lw=1)
    colors = (THIRD_COLOR, SECOND_COLOR, MODEL_COLOR)
    for color, (name, table) in zip(colors, tables.items(), strict=True):
        ax.plot(
            table["predicted"],
            table["observed"],
            color=color,
            marker="o",
            ms=5,
            lw=1.8,
            label=name,
        )
    ax.set_aspect("equal")
    ax.set_xlabel("predicted probability of strong wind", fontsize=9)
    ax.set_ylabel("observed share of strong wind", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    return fig


def plot_wind_share(
    before: pd.DataFrame, after: pd.DataFrame, test_start: pd.Period
) -> plt.Figure:
    """Draw the shares of all months predicted before and after the refit."""
    fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    style_axes(ax)
    curves = (
        (before["observed_share"], REFERENCE_COLOR, "observed"),
        (before["predicted_share"], SECOND_COLOR, "predicted, learned from train"),
        (after["predicted_share"], MODEL_COLOR, "predicted, learned from train + val"),
    )
    for share, color, label in curves:
        months = share.index.to_timestamp()
        ax.plot(months, 100 * share, color=color, marker="o", ms=4, lw=1.8, label=label)
    boundary = test_start.to_timestamp() - pd.Timedelta(days=15)
    ax.axvline(boundary, color=REFERENCE_COLOR, ls="--", lw=1)
    for text, side, shift in (("val", "right", -4), ("test", "left", 4)):
        ax.annotate(
            text,
            (boundary, 1),
            xycoords=("data", "axes fraction"),
            xytext=(shift, -10),
            textcoords="offset points",
            ha=side,
            fontsize=8,
            color="#444444",
        )
    ax.set_ylabel("days with strong wind [%]", fontsize=9)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    return fig


def main() -> None:
    args = parse_args()

    def predictions_of(variant: str) -> pd.DataFrame:
        return load_predictions(run_dir(args.results_dir, args.experiment, variant, 0))

    daily, _ = load_tables(args.data_dir, DEFAULT_MIN_HOURS)
    errors = temperature_errors(predictions_of(TEMPERATURE_MODEL), daily)
    wind = predictions_of(WIND_MODEL)
    wind_before = predictions_of(WIND_MODEL_BEFORE_REFIT)

    groups = {
        "cities": lambda table: table.index.get_level_values("city").to_numpy(),
        "seasons": lambda table: season_of(dates_of(table)),
    }
    temperature_tables, wind_tables = {}, {}
    for name, group in groups.items():
        temperature_tables[name] = temperature_by_group(errors, group(errors))
        wind_tables[name] = wind_by_group(wind, group(wind))
    seasons = [s for s in SEASONS if s in temperature_tables["seasons"].index]
    season = season_of(dates_of(errors))
    by_season = {
        name: temperature_by_group(
            errors[season == name], groups["cities"](errors[season == name])
        )
        for name in seasons
    }
    changes = temperature_by_change(errors, CHANGE_EDGES_C)
    largest = largest_errors(errors, N_LARGEST_ERRORS)

    polish = {"index": SEASON_NAMES}
    latex = {
        "cities": group_table(
            temperature_tables["cities"].sort_values("hit_rate", ascending=False),
            wind_tables["cities"],
            "Miasto",
        ),
        "seasons": group_table(
            temperature_tables["seasons"].loc[seasons].rename(**polish),
            wind_tables["seasons"].rename(**polish),
            "Pora roku",
        ),
        "largest_errors": largest_errors_table(largest),
    }
    for name, text in latex.items():
        path = args.tables_dir / f"{args.experiment}_{name}_test.tex"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"Saved {path}")
    tables = {
        name: temperature_tables[name].join(wind_tables[name].drop(columns="n"))
        for name in groups
    }
    tables |= {"changes": changes, "largest_errors": largest}
    for name, table in tables.items():
        path = args.results_dir / args.experiment / f"errors_{name}_test.csv"
        table.to_csv(path)
        print(f"Saved {path}")

    calibration = {
        "val, learned from train": wind_before[wind_before["split"] == "val"],
        "test, learned from train": wind_before[wind_before["split"] == "test"],
        "test, learned from train + val": wind,
    }
    months = {
        name: wind_by_group(table, dates_of(table).to_period("M"))
        for name, table in (("before", wind_before), ("after", wind))
    }
    figures = {
        "cities": plot_cities(temperature_tables["cities"]),
        "difficulty": plot_difficulty(by_season),
        "changes": plot_changes(changes),
        "calibration": plot_calibration(
            {
                name: calibration_table(table["target"], table["prediction"])
                for name, table in calibration.items()
            }
        ),
        "wind_share": plot_wind_share(
            months["before"], months["after"], months["after"].index.min()
        ),
    }
    for name, fig in figures.items():
        save_figure(fig, args.figures_dir / f"{args.experiment}_{name}_test.pdf")

    columns = ["n", "hit_rate", "mae", "mean_change", "auc", "observed_share"]
    print(f"\n{tables['seasons'].loc[seasons, columns].round(3).to_string()}")
    print(f"\n{changes.round(3).to_string()}")
    print(f"\n{largest.round(1).to_string()}")


if __name__ == "__main__":
    main()
