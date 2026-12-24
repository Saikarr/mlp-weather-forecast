"""Draw figures with the results of an experiment.

For every task evaluated in the experiment:

- ``curves``: loss and main metric in consecutive epochs, mean and standard
  deviation over seeds, up to the last epoch reached by all seeds,
- ``comparison``: main metric of every variant and seed.

For the temperature also ``errors`` (histograms of prediction errors) and
``scatter`` (predicted and true temperatures), for strong wind ``roc``. These
figures join the predictions of all seeds.

``--reference`` adds the best variant of another experiment to ``comparison``
and ``roc``. ``--variants`` limits the figures to the given variants.

Usage:
    uv run python scripts/make_plots.py e01_losses [--reference e00_baselines]
        [--variants temp_mse ...] [--split val] [--results-dir results]
        [--figures-dir docs/report/figures]
"""

import argparse
from collections.abc import Iterator
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from weather_mlp.metrics import HIT_THRESHOLD_C, roc_auc, roc_curve
from weather_mlp.results import (
    HISTORY_FILE,
    find_runs,
    load_history,
    load_metrics,
    load_predictions,
)

# Output of a model -> (main metric, its label, multiplier, task in file names).
OUTPUTS = {
    "temperature": ("hit_rate", "hit rate [%]", 100, "temp"),
    "wind": ("auc", "AUC", 1, "wind"),
}
SPLIT_COLORS = {"train": "#2a6fdb", "val": "#e08a1e"}
LINE_COLORS = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
MARK_COLOR = "#2a6fdb"
REFERENCE_COLOR = "#777777"
DENSITY_COLORS = LinearSegmentedColormap.from_list("density", ["#dbe8fb", "#0f3f8c"])

MAX_COLUMNS = 4
ERROR_RANGE_C = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment")
    parser.add_argument(
        "--reference", help="experiment whose best variant is shown for comparison"
    )
    parser.add_argument("--variants", nargs="+", help="variants to show (default: all)")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/report/figures"))
    return parser.parse_args()


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # No creation date, so that rerunning the script gives identical PDF files.
    metadata = {"CreationDate": None} if path.suffix == ".pdf" else None
    fig.savefig(path, metadata=metadata)
    plt.close(fig)
    print(f"Saved {path}")


def style(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.grid(axis=grid_axis, color="#e4e4e4", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def panels(names: list[str], size: float) -> tuple[plt.Figure, Iterator]:
    """Create one square panel per name, return the figure and (name, axes)."""
    n_columns = min(len(names), MAX_COLUMNS)
    n_rows = -(-len(names) // n_columns)
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(max(size * n_columns, 4), size * n_rows + 0.4),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.flat[len(names) :]:
        ax.set_visible(False)
    for ax, name in zip(axes.flat, names, strict=False):
        ax.set_title(name, fontsize=9)
        style(ax)
    return fig, zip(names, axes.flat, strict=False)


def plot_curves(histories: dict[str, list], output: str) -> plt.Figure:
    """Draw the loss (top) and the main metric (bottom), one column per variant.

    Every loss has its own axis, because variants may use losses in different units.
    Networks trained without validation windows have only the training curves.
    """
    metric, label, factor, _ = OUTPUTS[output]
    fig, axes = plt.subplots(
        2,
        len(histories),
        figsize=(max(2.3 * len(histories), 4), 4.6),
        sharex="col",
        squeeze=False,
        layout="constrained",
    )
    for ax in axes[1, 1:]:
        ax.sharey(axes[1, 0])
        ax.tick_params(labelleft=False)
    for column, (variant, runs) in zip(axes.T, histories.items(), strict=True):
        n_epochs = min(len(run) for run in runs)
        for ax, name, scale in zip(column, ("loss", metric), (1, factor), strict=True):
            style(ax)
            for split, color in SPLIT_COLORS.items():
                if f"{split}_{name}" not in runs[0]:
                    continue
                values = scale * np.stack(
                    [run[f"{split}_{name}"].to_numpy()[:n_epochs] for run in runs]
                )
                epochs = np.arange(1, n_epochs + 1)
                mean, std = values.mean(axis=0), values.std(axis=0)
                ax.plot(epochs, mean, color=color, lw=1.8, label=split)
                ax.fill_between(
                    epochs, mean - std, mean + std, color=color, alpha=0.2, lw=0
                )
        column[0].set_title(variant, fontsize=9)
        column[1].set_xlabel("epoch", fontsize=9)
        column[1].xaxis.set_major_locator(MaxNLocator(5, integer=True))
    axes[0, 0].set_ylabel("loss", fontsize=9)
    axes[1, 0].set_ylabel(label, fontsize=9)
    axes[0, 0].legend(fontsize=8, frameon=False)
    return fig


def plot_comparison(
    values: pd.Series, output: str, reference: tuple[str, float] | None
) -> plt.Figure:
    """Draw every seed as a dot, with the mean and standard deviation above them."""
    _, label, factor, _ = OUTPUTS[output]
    values = factor * values
    variants = list(dict.fromkeys(values.index.get_level_values("variant")))
    fig, ax = plt.subplots(
        figsize=(6.5, 0.45 * len(variants) + 1.3), layout="constrained"
    )
    style(ax, grid_axis="x")
    for row, variant in enumerate(variants):
        seeds = values.xs(variant, level="variant").to_numpy()
        ax.scatter(
            seeds, np.full(len(seeds), row + 0.17), s=16, color=MARK_COLOR, alpha=0.45
        )
        spread = seeds.std(ddof=1) if len(seeds) > 1 else None
        ax.errorbar(
            seeds.mean(),
            row - 0.12,
            xerr=spread,
            fmt="o",
            ms=7,
            color=MARK_COLOR,
            elinewidth=1.8,
        )
    if reference is not None:
        name, value = reference
        ax.axvline(factor * value, color=REFERENCE_COLOR, ls="--", lw=1.2)
        ax.annotate(
            name,
            (factor * value, 1),
            xycoords=("data", "axes fraction"),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#444444",
        )
    ax.set_yticks(range(len(variants)), variants)
    ax.set_ylim(len(variants) - 0.5, -0.5)
    ax.set_xlabel(f"{label} (dots: seeds, bar: mean and deviation)", fontsize=9)
    return fig


def plot_errors(predictions: dict[str, pd.DataFrame]) -> plt.Figure:
    """Draw the distribution of prediction errors and the interval of hits."""
    fig, axes = panels(list(predictions), size=2.6)
    bins = np.arange(-ERROR_RANGE_C, ERROR_RANGE_C + 0.5, 0.5)
    for name, ax in axes:
        rows = predictions[name]
        error = (rows["prediction"] - rows["target"]).to_numpy()
        hits = np.mean(np.abs(error) <= HIT_THRESHOLD_C)
        ax.axvspan(-HIT_THRESHOLD_C, HIT_THRESHOLD_C, color="#2c9c5a", alpha=0.15, lw=0)
        # Larger errors are counted in the outermost bins.
        clipped = np.clip(error, bins[0], bins[-1])
        weights = np.full(len(error), 100 / len(error))
        ax.hist(clipped, bins=bins, weights=weights, color=MARK_COLOR, rwidth=0.85)
        ax.set_title(f"{name}\nhits {100 * hits:.1f}%", fontsize=9)
    fig.supxlabel("prediction error [C], shaded: hits", fontsize=9)
    fig.supylabel("windows [%]", fontsize=9)
    return fig


def plot_scatter(predictions: dict[str, pd.DataFrame]) -> plt.Figure:
    """Draw the density of (true, predicted) temperatures."""
    fig, axes = panels(list(predictions), size=2.8)
    everything = pd.concat(predictions.values())[["target", "prediction"]]
    low, high = everything.min().min(), everything.max().max()
    for name, ax in axes:
        rows = predictions[name]
        ax.hexbin(
            rows["target"],
            rows["prediction"],
            gridsize=40,
            extent=(low, high, low, high),
            bins="log",
            mincnt=1,
            cmap=DENSITY_COLORS,
            linewidths=0.1,
        )
        ax.plot([low, high], [low, high], color="#444444", lw=1, ls="--")
        ax.set_aspect("equal")
    fig.supxlabel("true temperature [C]", fontsize=9)
    fig.supylabel("predicted temperature [C]", fontsize=9)
    return fig


def plot_roc(
    runs: dict[str, list[pd.DataFrame]],
    reference: tuple[str, list[pd.DataFrame]] | None = None,
) -> plt.Figure:
    """Draw ROC curves averaged over seeds at equal false positive rates.

    ``runs`` and ``reference`` hold the predictions of every seed. The curve of
    the reference is gray.
    """
    if len(runs) > len(LINE_COLORS):
        print(f"The ROC figure shows only the first {len(LINE_COLORS)} variants")
    curves_to_draw = [
        (color, *run) for color, run in zip(LINE_COLORS, runs.items(), strict=False)
    ]
    if reference is not None:
        curves_to_draw.append((REFERENCE_COLOR, *reference))
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(4.8, 4.6), layout="constrained")
    style(ax)
    ax.plot([0, 1], [0, 1], color=REFERENCE_COLOR, ls="--", lw=1)
    for color, variant, tables in curves_to_draw:
        curves, areas = [], []
        for table in tables:
            pair = table["target"].to_numpy(), table["prediction"].to_numpy()
            false_positives, true_positives, _ = roc_curve(*pair)
            curves.append(np.interp(grid, false_positives, true_positives))
            areas.append(roc_auc(*pair))
        label = f"{variant}, AUC {np.mean(areas):.3f}"
        ax.plot(grid, np.mean(curves, axis=0), color=color, lw=1.8, label=label)
    ax.set_aspect("equal")
    ax.set_xlabel("false positive rate", fontsize=9)
    ax.set_ylabel("true positive rate", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    return fig


def best_reference(
    results_dir: Path, experiment: str, split: str, metric: str
) -> tuple[str, float] | None:
    """Return the variant with the highest mean of a metric and this mean."""
    runs = load_metrics(results_dir, [experiment], split)
    if metric not in runs:
        return None
    means = runs[metric].dropna().groupby(level="variant").mean()
    return means.idxmax(), means.max()


def run_directories(results_dir: Path, experiment: str) -> dict[str, list[Path]]:
    """Return the directories of all seeds of every variant."""
    directories: dict[str, list[Path]] = {}
    for (variant, _), path in find_runs(results_dir, experiment).items():
        directories.setdefault(variant, []).append(path)
    return directories


def select_rows(table: pd.DataFrame, output: str, split: str) -> pd.DataFrame:
    return table[(table["output"] == output) & (table["split"] == split)]


def main() -> None:
    args = parse_args()
    metrics = load_metrics(args.results_dir, [args.experiment], args.split)
    directories = run_directories(args.results_dir, args.experiment)
    if args.variants is not None:
        unknown = sorted(set(args.variants) - set(directories))
        if unknown:
            raise SystemExit(f"Unknown variants: {', '.join(unknown)}")
        # Rows of the metrics and figures follow the order of the option.
        directories = {name: directories[name] for name in args.variants}
        metrics = pd.concat(
            metrics[metrics.index.get_level_values("variant") == name]
            for name in args.variants
        )
    predictions = {
        variant: [load_predictions(path) for path in paths]
        for variant, paths in directories.items()
    }

    for output, (metric, _, _, task) in OUTPUTS.items():
        # The shown variants may all belong to the other task.
        values = metrics[metric].dropna() if metric in metrics else ()
        if len(values) == 0:
            continue
        variants = list(dict.fromkeys(values.index.get_level_values("variant")))
        tables = {
            variant: [
                select_rows(table, output, args.split) for table in predictions[variant]
            ]
            for variant in variants
        }
        histories = {
            variant: [load_history(path) for path in directories[variant]]
            for variant in variants
            if all((path / HISTORY_FILE).exists() for path in directories[variant])
        }
        reference = None
        if args.reference is not None:
            reference = best_reference(
                args.results_dir, args.reference, args.split, metric
            )

        figures = {f"comparison_{task}": plot_comparison(values, output, reference)}
        if histories:
            figures[f"curves_{task}"] = plot_curves(histories, output)
        if output == "temperature":
            joined = {variant: pd.concat(parts) for variant, parts in tables.items()}
            figures["errors"] = plot_errors(joined)
            figures["scatter"] = plot_scatter(joined)
        else:
            curve = None
            if reference is not None:
                name = reference[0]
                paths = run_directories(args.results_dir, args.reference)[name]
                loaded = [load_predictions(path) for path in paths]
                curve = name, [select_rows(t, output, args.split) for t in loaded]
            figures["roc"] = plot_roc(tables, curve)

        suffix = "" if args.split == "val" else f"_{args.split}"
        for name, fig in figures.items():
            path = args.figures_dir / f"{args.experiment}_{name}{suffix}.pdf"
            save(fig, path)


if __name__ == "__main__":
    main()
