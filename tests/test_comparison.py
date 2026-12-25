import numpy as np
import pandas as pd
import pytest

from weather_mlp.comparison import block_bootstrap, paired_differences


@pytest.fixture
def values() -> pd.Series:
    index = pd.MultiIndex.from_product(
        [["base", "better"], [0, 1, 2]], names=["variant", "seed"]
    )
    return pd.Series([1.0, 2.0, 3.0, 2.0, 4.0, 3.0], index=index)


def test_differences_are_paired_by_seed(values) -> None:
    table = paired_differences(values, "base")

    assert list(table.index) == ["better"]
    row = table.loc["better"]
    # The differences of the three seeds are 1, 2 and 0.
    assert row["difference"] == pytest.approx(1.0)
    assert row["standard_error"] == pytest.approx(1 / np.sqrt(3))
    assert row["wins"] == 2
    assert row["seeds"] == 3


def test_missing_seeds_and_baseline_are_reported(values) -> None:
    with pytest.raises(ValueError, match="same seeds"):
        paired_differences(values.iloc[:-1], "base")
    with pytest.raises(ValueError, match="Unknown baseline"):
        paired_differences(values, "other")


def test_bootstrap_keeps_blocks_together() -> None:
    blocks = np.repeat([0, 1, 2, 3], 5)
    seen = []

    def score(rows: np.ndarray) -> float:
        seen.append(np.bincount(rows, minlength=20).reshape(4, 5))
        return float(rows.mean())

    scores = block_bootstrap(score, blocks, n_samples=50)

    assert scores.shape == (50,)
    for counts in seen:
        assert counts.sum() == 20
        # Every row of a block is drawn the same number of times.
        assert (counts == counts[:, :1]).all()


def test_bootstrap_spread_reflects_the_blocks() -> None:
    # Rows of a block are identical, so there are only 50 independent values.
    values = np.repeat(np.random.default_rng(1).normal(size=50), 20)
    blocks = np.repeat(np.arange(50), 20)

    def mean(rows: np.ndarray) -> float:
        return values[rows].mean()

    by_block = block_bootstrap(mean, blocks).std()
    by_row = block_bootstrap(mean, np.arange(1000)).std()

    assert by_block == pytest.approx(values[::20].std() / np.sqrt(50), rel=0.1)
    assert by_row < by_block / 3


def test_bootstrap_is_repeatable() -> None:
    blocks = np.arange(10)

    first = block_bootstrap(np.mean, blocks, n_samples=20, seed=3)
    second = block_bootstrap(np.mean, blocks, n_samples=20, seed=3)

    np.testing.assert_array_equal(first, second)
