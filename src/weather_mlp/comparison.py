"""Uncertainty of differences between variants and between models."""

from collections.abc import Callable

import numpy as np
import pandas as pd


def paired_differences(values: pd.Series, baseline: str) -> pd.DataFrame:
    """Compare every variant with the baseline, seed by seed.

    ``values`` holds one metric indexed by (variant, seed). The result has one
    row per variant other than the baseline: the mean difference, its standard
    error, the number of seeds with a higher value than the baseline (``wins``)
    and the number of compared seeds.
    """
    table = values.unstack("seed")
    if baseline not in table.index:
        raise ValueError(f"Unknown baseline: {baseline!r}")
    differences = (table - table.loc[baseline]).drop(index=baseline)
    if differences.isna().any(axis=None):
        raise ValueError("All variants need the same seeds")
    n_seeds = differences.shape[1]
    return pd.DataFrame(
        {
            "difference": differences.mean(axis=1),
            "standard_error": differences.std(axis=1) / np.sqrt(n_seeds),
            "wins": (differences > 0).sum(axis=1),
            "seeds": n_seeds,
        }
    )


def block_bootstrap(
    score: Callable[[np.ndarray], float],
    blocks: np.ndarray,
    n_samples: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Return the scores of samples drawn from whole blocks with replacement.

    ``blocks`` holds the block of every row and ``score`` takes row numbers.
    Rows of one block, for example windows of the same week, stay together, so
    the spread of the scores accounts for the dependence between them.
    """
    rows = [np.flatnonzero(blocks == block) for block in np.unique(blocks)]
    generator = np.random.default_rng(seed)
    scores = []
    for _ in range(n_samples):
        drawn = generator.integers(len(rows), size=len(rows))
        scores.append(score(np.concatenate([rows[number] for number in drawn])))
    return np.array(scores)
