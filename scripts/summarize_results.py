"""Summarize the results of experiments in tables.

For every variant the tables hold the mean and standard deviation over seeds.
All metrics are saved as CSV in the directory of the first experiment, and the
metrics of each task as LaTeX tables named after it. The column headers of the
LaTeX tables are in Polish.

Usage:
    uv run python scripts/summarize_results.py e01_losses [e00_baselines ...]
        [--split val] [--results-dir results] [--tables-dir docs/report/tables]
"""

import argparse
from pathlib import Path

import pandas as pd

from weather_mlp.results import INFO_COLUMNS, load_metrics, summarize_metrics

# Task -> metric -> (column header, multiplier, decimal places).
TABLE_COLUMNS = {
    "temp": {
        "hit_rate": (r"Trafienia [\%]", 100, 1),
        "mae": (r"MAE [$^{\circ}$C]", 1, 2),
        "rmse": (r"RMSE [$^{\circ}$C]", 1, 2),
        "bias": (r"Bias [$^{\circ}$C]", 1, 2),
    },
    "wind": {
        "auc": ("AUC", 1, 3),
        "accuracy": (r"Dok{\l}adno\'s\'c [\%]", 100, 1),
        "f1": ("F1", 1, 3),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiments", nargs="+")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--tables-dir", type=Path, default=Path("docs/report/tables"))
    return parser.parse_args()


def format_number(value: float, places: int) -> str:
    # Adding zero turns a negative zero into a positive one.
    return f"{round(value, places) + 0.0:.{places}f}"


def format_value(mean: float, std: float, factor: float, places: int) -> str:
    """Return ``mean`` or, for several seeds, ``mean +- std`` in LaTeX."""
    if pd.isna(mean):
        return "-"
    text = format_number(factor * mean, places)
    if not pd.isna(std):
        text += rf" \pm {format_number(factor * std, places)}"
    return f"${text}$"


def latex_table(summary: pd.DataFrame, task: str) -> str:
    """Return a booktabs table with one row per variant evaluated on the task."""
    columns = TABLE_COLUMNS[task]
    main_metric = next(iter(columns))
    summary = summary[summary[f"{main_metric}_mean"].notna()]

    header = ["Wariant", "Parametry", *(name for name, _, _ in columns.values())]
    rows = []
    for (_, variant), values in summary.iterrows():
        parameters = values["n_parameters"]
        cells = [
            rf"\texttt{{{variant.replace('_', r'\_')}}}",
            "-" if pd.isna(parameters) else f"{parameters:.0f}",
        ]
        for metric, (_, factor, places) in columns.items():
            mean, std = values[f"{metric}_mean"], values[f"{metric}_std"]
            cells.append(format_value(mean, std, factor, places))
        rows.append(cells)

    lines = [
        rf"\begin{{tabular}}{{l{'r' * (len(header) - 1)}}}",
        r"  \toprule",
        f"  {' & '.join(header)} \\\\",
        r"  \midrule",
        *(f"  {' & '.join(cells)} \\\\" for cells in rows),
        r"  \bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def check_versions(runs: pd.DataFrame) -> None:
    """Warn when the runs cannot be reproduced from a single commit."""
    commits = runs["git_commit"].dropna().unique()
    if len(commits) > 1:
        print(f"Warning: the runs come from {len(commits)} different commits")
    dirty = int(runs["git_dirty"].fillna(False).astype(bool).sum())
    if dirty:
        print(f"Warning: {dirty} of {len(runs)} runs used uncommitted changes")


def main() -> None:
    args = parse_args()
    runs = load_metrics(args.results_dir, args.experiments, args.split)
    check_versions(runs)
    summary = summarize_metrics(runs)
    name = args.experiments[0] + ("" if args.split == "val" else f"_{args.split}")

    csv_path = args.results_dir / args.experiments[0] / f"summary_{args.split}.csv"
    summary.to_csv(csv_path)
    print(f"Saved {csv_path}")
    for task, columns in TABLE_COLUMNS.items():
        metrics = [m for m in columns if m in runs and m not in INFO_COLUMNS]
        if not metrics:
            continue
        shown = [f"{m}_{part}" for m in metrics for part in ("mean", "std")]
        rows = summary[["runs", "n_parameters", *shown]].dropna(subset=shown[:1])
        print(f"\n{task}, {args.split}\n{rows.round(4).to_string()}")

        path = args.tables_dir / f"{name}_{task}.tex"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(latex_table(summary, task), encoding="utf-8")
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
