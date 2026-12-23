"""Chronological data split and ``I I I X O`` windows.

A window covers five consecutive days of one city: three input days ``I``, one
skipped day ``X`` and the target day ``O``. Windows are not stored as arrays of
values but as (city, date of day ``O``) pairs, so that different feature
encodings can be computed for exactly the same set of windows.

Days of a window are addressed by their lag, the number of days before ``O``.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from weather_mlp.daily import FEATURE_COLUMNS, TEMPERATURE_TARGET, WIND_TARGET

INPUT_LAGS = (4, 3, 2)
SKIPPED_LAG = 1
TARGET_LAG = 0

# First and last day of every split, both inclusive. The validation split is
# cut out of the source train files, the test split equals the source test files.
SPLIT_RANGES = {
    "train": (pd.Timestamp("2012-10-01"), pd.Timestamp("2015-11-30")),
    "val": (pd.Timestamp("2015-12-01"), pd.Timestamp("2016-11-30")),
    "test": (pd.Timestamp("2016-12-01"), pd.Timestamp("2017-11-30")),
}


def split_labels(dates: pd.DatetimeIndex) -> np.ndarray:
    """Return the split name of every date, an empty string outside all splits."""
    labels = np.full(len(dates), "", dtype=object)
    for name, (start, end) in SPLIT_RANGES.items():
        labels[(dates >= start) & (dates <= end)] = name
    return labels


def day_values(
    daily: pd.DataFrame,
    windows: pd.MultiIndex,
    lag: int,
    columns: Sequence[str],
) -> np.ndarray:
    """Return daily values from the day ``lag`` days before ``O`` of every window.

    The result has one row per window and one column per name in ``columns``.
    Days that do not exist in ``daily`` give NaN.
    """
    days = pd.MultiIndex.from_arrays(
        [
            windows.get_level_values("city"),
            windows.get_level_values("date") - pd.Timedelta(days=lag),
        ],
        names=["city", "date"],
    )
    return daily[list(columns)].reindex(days).to_numpy(dtype=float)


def build_windows(
    daily: pd.DataFrame,
    input_columns: Sequence[str] = FEATURE_COLUMNS,
    target_columns: Sequence[str] = (TEMPERATURE_TARGET, WIND_TARGET),
    skipped_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Find all valid windows in a daily table indexed by (city, date).

    A window is valid when all five days lie in the same split, all
    ``input_columns`` are present on the three input days and all
    ``target_columns`` are present on day ``O``. Day ``X`` may be incomplete or
    missing, except for the values listed in ``skipped_columns``.

    The result is indexed by (city, date of day ``O``) and has one column,
    ``split``.
    """
    candidates = daily.index
    dates = candidates.get_level_values("date")

    split = split_labels(dates)
    first_day_split = split_labels(dates - pd.Timedelta(days=max(INPUT_LAGS)))
    valid = (split != "") & (split == first_day_split)

    required = [(lag, input_columns) for lag in INPUT_LAGS]
    required += [(SKIPPED_LAG, skipped_columns), (TARGET_LAG, target_columns)]
    for lag, columns in required:
        valid &= ~np.isnan(day_values(daily, candidates, lag, columns)).any(axis=1)

    windows = pd.DataFrame({"split": split[valid]}, index=candidates[valid])
    return windows.sort_index()


def split_windows(windows: pd.DataFrame, split: str) -> pd.MultiIndex:
    """Return the (city, date) pairs of the windows that belong to one split."""
    if split not in SPLIT_RANGES:
        raise ValueError(f"Unknown split: {split!r}")
    return windows.index[(windows["split"] == split).to_numpy()]
