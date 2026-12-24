"""Train all variants of an experiment and store the results.

Every variant is trained once for every seed. The metrics are computed on the
training and validation windows, the test windows are not used.

Usage:
    uv run python scripts/run_experiment.py --config configs/base_temp.toml
        [--workers 1] [--data-dir data] [--results-dir results]
"""

import argparse
from pathlib import Path

from weather_mlp.config import load_experiment
from weather_mlp.experiment import RunResult, run_experiment

MAIN_METRICS = ("hit_rate", "auc")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--workers", type=int, default=1, help="number of runs executed in parallel"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    return args


def describe(result: RunResult) -> str:
    """Return the main validation metrics and the course of training of one run."""
    metrics = result.metrics["val"]
    values = [f"{name} {metrics[name]:.3f}" for name in MAIN_METRICS if name in metrics]
    info = result.info
    values += [f"best epoch {info['best_epoch']}", f"{info['training_seconds']:.1f} s"]
    return ", ".join(values)


def main() -> None:
    args = parse_args()
    # All files are read first, so that a mistake is found before any training.
    experiments = [load_experiment(path) for path in args.config]
    for experiment in experiments:
        total = len(experiment.variants) * len(experiment.seeds)
        print(f"{experiment.name}: {total} runs")
        runs = run_experiment(
            experiment, args.data_dir, args.results_dir, workers=args.workers
        )
        for number, (variant, seed, result) in enumerate(runs, start=1):
            print(
                f"  [{number}/{total}] {variant}, seed {seed}: {describe(result)}",
                flush=True,
            )
        print(f"Results saved in {args.results_dir / experiment.name}")


if __name__ == "__main__":
    main()
