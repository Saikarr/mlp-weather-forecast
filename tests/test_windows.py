from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from weather_mlp.daily import (
    FEATURE_COLUMNS,
    TEMPERATURE_TARGET,
    WIND_TARGET,
    build_all_daily,
)
from weather_mlp.windows import (
    INPUT_LAGS,
    SKIPPED_LAG,
    SPLIT_RANGES,
    build_windows,
    day_values,
    split_labels,
    split_windows,
)

DATA_DIR = Path(__file__).parents[1] / "data"


def daily_table(
    start: str, end: str, cities: tuple[str, ...] = ("Alpha",)
) -> pd.DataFrame:
    """Complete daily table whose values encode the day number."""
    dates = pd.date_range(start, end)
    index = pd.MultiIndex.from_product([cities, dates], names=["city", "date"])
    day_number = np.tile(np.arange(len(dates), dtype=float), len(cities))
    daily = pd.DataFrame({c: day_number for c in FEATURE_COLUMNS}, index=index)
    daily[WIND_TARGET] = day_number % 2
    return daily


def day(date: str, city: str = "Alpha") -> tuple[str, pd.Timestamp]:
    return city, pd.Timestamp(date)


def test_first_window_needs_four_preceding_days() -> None:
    windows = build_windows(daily_table("2014-01-01", "2014-01-10"))

    dates = windows.index.get_level_values("date")
    assert list(dates) == list(pd.date_range("2014-01-05", "2014-01-10"))
    assert set(windows["split"]) == {"train"}


def test_day_values_uses_lag_relative_to_target_day() -> None:
    daily = daily_table("2014-01-01", "2014-01-10")
    windows = pd.MultiIndex.from_tuples([day("2014-01-05")], names=["city", "date"])

    inputs = [
        day_values(daily, windows, lag, ["temp_mean"]).item() for lag in INPUT_LAGS
    ]

    # Day numbers: 0, 1, 2 are inputs, 3 is skipped, 4 is the target.
    assert inputs == [0.0, 1.0, 2.0]
    assert day_values(daily, windows, SKIPPED_LAG, ["temp_mean"]).item() == 3.0
    assert day_values(daily, windows, 0, ["temp_mean"]).item() == 4.0


def test_day_values_does_not_mix_cities() -> None:
    daily = daily_table("2014-01-01", "2014-01-10", ("Alpha", "Beta"))
    daily.loc["Beta", "temp_mean"] = 100.0
    windows = pd.MultiIndex.from_tuples(
        [day("2014-01-01", "Beta"), day("2014-01-06", "Beta")], names=["city", "date"]
    )

    values = day_values(daily, windows, 4, ["temp_mean"])[:, 0]

    assert np.isnan(values[0])
    assert values[1] == 100.0


@pytest.mark.parametrize("lag", INPUT_LAGS)
def test_window_with_missing_input_value_is_rejected(lag: int) -> None:
    daily = daily_table("2014-01-01", "2014-01-20")
    target = pd.Timestamp("2014-01-10")
    daily.loc[("Alpha", target - pd.Timedelta(days=lag)), "humidity_mean"] = np.nan

    assert ("Alpha", target) not in build_windows(daily).index


@pytest.mark.parametrize("column", [TEMPERATURE_TARGET, WIND_TARGET])
def test_window_with_missing_target_is_rejected(column: str) -> None:
    daily = daily_table("2014-01-01", "2014-01-20")
    daily.loc[day("2014-01-10"), column] = np.nan

    assert day("2014-01-10") not in build_windows(daily).index


def test_missing_non_target_feature_on_target_day_is_allowed() -> None:
    daily = daily_table("2014-01-01", "2014-01-20")
    daily.loc[day("2014-01-10"), "pressure_mean"] = np.nan

    assert day("2014-01-10") in build_windows(daily).index


def test_skipped_day_is_required_only_on_request() -> None:
    daily = daily_table("2014-01-01", "2014-01-20")
    daily.loc[day("2014-01-09"), TEMPERATURE_TARGET] = np.nan

    assert day("2014-01-10") in build_windows(daily).index
    strict = build_windows(daily, skipped_columns=[TEMPERATURE_TARGET])
    assert day("2014-01-10") not in strict.index
    assert day("2014-01-09") not in strict.index
    assert day("2014-01-08") in strict.index


def test_missing_calendar_day_is_treated_as_missing_data() -> None:
    daily = daily_table("2014-01-01", "2014-01-20").drop(index=day("2014-01-10"))

    dates = build_windows(daily).index.get_level_values("date")

    # Day 10 cannot be a target or an input, but it can be the skipped day.
    missing = {pd.Timestamp(f"2014-01-{d}") for d in (10, 12, 13, 14)}
    assert set(pd.date_range("2014-01-05", "2014-01-20")) - set(dates) == missing


def test_windows_do_not_cross_split_boundaries() -> None:
    windows = build_windows(daily_table("2015-11-01", "2016-12-31"))

    days_before = pd.Timedelta(days=max(INPUT_LAGS))
    for name in SPLIT_RANGES:
        start, end = SPLIT_RANGES[name]
        dates = split_windows(windows, name).get_level_values("date")
        assert (dates - days_before >= start).all()
        assert (dates <= end).all()
    assert day("2015-12-04") not in windows.index
    assert windows.loc[day("2015-12-05"), "split"] == "val"
    assert windows.loc[day("2015-11-30"), "split"] == "train"


def test_no_day_is_shared_between_splits() -> None:
    windows = build_windows(daily_table("2015-10-01", "2017-01-31"))

    used = {
        name: {
            date - pd.Timedelta(days=lag)
            for date in split_windows(windows, name).get_level_values("date")
            for lag in range(max(INPUT_LAGS) + 1)
        }
        for name in SPLIT_RANGES
    }

    assert all(used.values())
    assert not used["train"] & used["val"]
    assert not used["val"] & used["test"]
    assert not used["train"] & used["test"]


def test_split_labels_at_boundaries() -> None:
    dates = pd.DatetimeIndex(
        ["2012-09-30", "2012-10-01", "2015-11-30", "2015-12-01", "2017-12-01"]
    )

    assert list(split_labels(dates)) == ["", "train", "train", "val", ""]


def test_split_windows_rejects_unknown_split() -> None:
    windows = build_windows(daily_table("2014-01-01", "2014-01-10"))

    with pytest.raises(ValueError, match="Unknown split"):
        split_windows(windows, "validation")


@pytest.mark.skipif(not DATA_DIR.exists(), reason="dataset not available")
def test_window_counts_on_real_dataset() -> None:
    windows = build_windows(build_all_daily(DATA_DIR))

    counts = windows["split"].value_counts().to_dict()
    assert counts == {"train": 37237, "val": 12498, "test": 12479}
