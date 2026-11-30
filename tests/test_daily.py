import numpy as np
import pandas as pd
import pytest

from weather_mlp.daily import (
    FEATURE_COLUMNS,
    WIND_TARGET,
    daily_features,
    mask_invalid,
)
from weather_mlp.io import NUMERIC_VARIABLES


def hourly_frame(values: dict[str, list[float]], start: str) -> pd.DataFrame:
    length = len(next(iter(values.values())))
    index = pd.date_range(start, periods=length, freq="h", name="datetime")
    frame = pd.DataFrame(values, index=index)
    frame.columns.name = "city"
    return frame


def constant_hourly(value: float, hours: int = 48) -> pd.DataFrame:
    return hourly_frame({"Alpha": [value] * hours}, "2015-01-01 00:00")


def base_hourly(hours: int = 48) -> dict[str, pd.DataFrame]:
    return {
        "temperature": constant_hourly(10.0, hours),
        "humidity": constant_hourly(50.0, hours),
        "pressure": constant_hourly(1010.0, hours),
        "wind_speed": constant_hourly(2.0, hours),
        "wind_direction": constant_hourly(90.0, hours),
    }


def test_daily_features_columns_and_index() -> None:
    daily = daily_features(base_hourly())

    assert list(daily.columns) == [*FEATURE_COLUMNS, WIND_TARGET]
    assert daily.index.names == ["city", "date"]
    assert list(daily.index) == [
        ("Alpha", pd.Timestamp("2015-01-01")),
        ("Alpha", pd.Timestamp("2015-01-02")),
    ]


def test_temperature_statistics_per_day() -> None:
    hourly = base_hourly()
    day_one = list(np.arange(24, dtype=float))
    day_two = [-5.0] * 24
    hourly["temperature"] = hourly_frame({"Alpha": day_one + day_two}, "2015-01-01")

    daily = daily_features(hourly)

    first = daily.loc[("Alpha", pd.Timestamp("2015-01-01"))]
    second = daily.loc[("Alpha", pd.Timestamp("2015-01-02"))]
    assert first["temp_mean"] == pytest.approx(11.5)
    assert first["temp_min"] == pytest.approx(0.0)
    assert first["temp_max"] == pytest.approx(23.0)
    assert second["temp_mean"] == pytest.approx(-5.0)


def test_strong_wind_threshold_is_inclusive() -> None:
    hourly = base_hourly()
    day_one = [2.0] * 23 + [6.0]
    day_two = [5.0] * 24
    hourly["wind_speed"] = hourly_frame({"Alpha": day_one + day_two}, "2015-01-01")

    daily = daily_features(hourly)

    assert daily[WIND_TARGET].tolist() == [1.0, 0.0]
    assert daily["wind_speed_max"].tolist() == [6.0, 5.0]


def test_days_with_too_few_hours_are_missing() -> None:
    hourly = base_hourly()
    values = [10.0] * 48
    for hour in range(24, 24 + 7):
        values[hour] = np.nan
    hourly["temperature"] = hourly_frame({"Alpha": values}, "2015-01-01")

    daily = daily_features(hourly, min_hours=18)

    assert daily["temp_mean"].notna().tolist() == [True, False]
    assert daily["temp_min"].notna().tolist() == [True, False]
    assert daily["humidity_mean"].notna().all()


def test_min_hours_boundary_is_inclusive() -> None:
    hourly = base_hourly(hours=24)
    values = [10.0] * 18 + [np.nan] * 6
    hourly["temperature"] = hourly_frame({"Alpha": values}, "2015-01-01")

    assert daily_features(hourly, min_hours=18)["temp_mean"].notna().all()
    assert daily_features(hourly, min_hours=19)["temp_mean"].isna().all()


def test_missing_wind_speed_gives_missing_target() -> None:
    hourly = base_hourly(hours=24)
    hourly["wind_speed"] = constant_hourly(np.nan, hours=24)

    daily = daily_features(hourly)

    assert daily[WIND_TARGET].isna().all()


def test_partial_first_day_is_missing() -> None:
    hourly = {
        variable: hourly_frame({"Alpha": [1.0] * 36}, "2015-01-01 12:00")
        for variable in NUMERIC_VARIABLES
    }

    daily = daily_features(hourly)

    assert daily["temp_mean"].notna().tolist() == [False, True]


def test_wind_direction_is_encoded_cyclically() -> None:
    hourly = base_hourly(hours=24)
    hourly["wind_direction"] = hourly_frame(
        {"Alpha": [350.0] * 12 + [10.0] * 12}, "2015-01-01"
    )

    daily = daily_features(hourly)

    assert daily["wind_dir_sin"].iloc[0] == pytest.approx(0.0, abs=1e-12)
    assert daily["wind_dir_cos"].iloc[0] == pytest.approx(np.cos(np.deg2rad(10.0)))


def test_daily_features_requires_all_numeric_variables() -> None:
    hourly = base_hourly()
    del hourly["pressure"]

    with pytest.raises(ValueError):
        daily_features(hourly)


def test_mask_invalid_replaces_values_outside_ranges() -> None:
    hourly = {
        "pressure": hourly_frame({"Alpha": [800.0, 1013.0, 1100.0]}, "2015-01-01"),
        "weather_description": hourly_frame({"Alpha": ["a", "b", "c"]}, "2015-01-01"),
    }

    masked = mask_invalid(hourly, {"pressure": (870.0, 1085.0)})

    assert masked["pressure"]["Alpha"].isna().tolist() == [True, False, True]
    assert masked["weather_description"].equals(hourly["weather_description"])
