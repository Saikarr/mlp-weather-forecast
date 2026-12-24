"""Train the final models and evaluate them on the validation and test windows.

This is the only script that shows networks with hidden layers the test windows.
Every variant is trained on the training split and again on the training and
validation splits together, once for every seed. The predictions of all seeds
are averaged. Separate linear regressions of all cities are added as a
reference for the temperature.

Usage:
    uv run python scripts/evaluate_final.py --config configs/final.toml
        [--workers 1] [--data-dir data] [--results-dir results]
"""

import argparse
from pathlib import Path

from weather_mlp.config import load_experiment
from weather_mlp.daily import DEFAULT_MIN_HOURS
from weather_mlp.final import EVALUATED_SPLITS, run_city_regression, run_final
from weather_mlp.results import load_metrics, summarize_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/final.toml"))
    parser.add_argument(
        "--workers", type=int, default=1, help="number of runs executed in parallel"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


def main() -> None:
    args = parse_args()
    experiment = load_experiment(args.config)
    if any(config.task != "wind" for config in experiment.variants.values()):
        run_city_regression(
            experiment.name, args.data_dir, args.results_dir, DEFAULT_MIN_HOURS
        )
    run_final(experiment, args.data_dir, args.results_dir, args.workers)

    for split in EVALUATED_SPLITS:
        runs = load_metrics(args.results_dir, [experiment.name], split)
        summary = summarize_metrics(runs)
        for metric in ("hit_rate", "auc"):
            if metric in runs:
                columns = ["runs", f"{metric}_mean", f"{metric}_std"]
                shown = summary[columns].dropna(subset=columns[1:2]).round(4)
                print(f"\n{split}\n{shown.to_string()}")
    print(f"\nResults saved in {args.results_dir / experiment.name}")


if __name__ == "__main__":
    main()
