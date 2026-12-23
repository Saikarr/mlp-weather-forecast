"""Aggregation of hourly observations into daily features and targets.

A day is the calendar date of the timestamps in the source files, which are
in UTC, so all cities share the same day boundaries. For every (city, day)
pair a value derived from a variable is kept only when that variable has at
least ``min_hours`` valid hourly observations on that day, otherwise it is set
to NaN.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from weather_mlp.cleaning import clean_hourly
from weather_mlp.io import NUMERIC_VARIABLES, Split, load_split

DEFAULT_MIN_HOURS = 18
STRONG_WIND_THRESHOLD = 6.0

TEMPERATURE_TARGET = "temp_mean"
WIND_TARGET = "strong_wind"

FEATURE_COLUMNS = (
    "temp_mean",
    "temp_min",
    "temp_max",
    "humidity_mean",
    "pressure_mean",
    "wind_speed_mean",
    "wind_speed_max",
    "wind_dir_sin",
    "wind_dir_cos",
)


def _group_by_day(frame: pd.DataFrame) -> pd.core.groupby.DataFrameGroupBy:
    return frame.groupby(frame.index.normalize().rename("date"))


def _to_long(frame: pd.DataFrame) -> pd.Series:
    """Turn a (date x city) table into a series indexed by (city, date)."""
    return frame.unstack()


def _daily_stats(
    frame: pd.DataFrame, stats: tuple[str, ...], min_hours: int
) -> dict[str, pd.Series]:
    grouped = _group_by_day(frame)
    valid = grouped.count() >= min_hours
    return {stat: _to_long(grouped.agg(stat).where(valid)) for stat in stats}


def daily_features(
    hourly: dict[str, pd.DataFrame], min_hours: int = DEFAULT_MIN_HOURS
) -> pd.DataFrame:
    """Aggregate hourly tables into daily features and targets.

    ``hourly`` maps every numeric variable to a (timestamp x city) table, with
    temperature in degrees Celsius. The result is indexed by (city, date) and
    contains the columns from ``FEATURE_COLUMNS`` and ``WIND_TARGET``.

    Wind direction is encoded cyclically as the daily means of the sine and
    cosine of the angle, with calm hours (wind speed 0) contributing zeros.
    ``strong_wind`` is 1.0 when the maximum hourly wind speed of the day is at
    least ``STRONG_WIND_THRESHOLD`` m/s, 0.0 otherwise, and NaN when the wind
    speed of the day is not valid. The temperature target is the ``temp_mean``
    column itself.
    """
    missing = [v for v in NUMERIC_VARIABLES if v not in hourly]
    if missing:
        raise ValueError(f"Missing hourly variables: {missing}")

    temperature = _daily_stats(hourly["temperature"], ("mean", "min", "max"), min_hours)
    humidity = _daily_stats(hourly["humidity"], ("mean",), min_hours)
    pressure = _daily_stats(hourly["pressure"], ("mean",), min_hours)
    wind_speed = _daily_stats(hourly["wind_speed"], ("mean", "max"), min_hours)

    # Direction is undefined in calm hours, which contribute a zero vector.
    angle = np.deg2rad(hourly["wind_direction"])
    calm = hourly["wind_speed"].eq(0)
    wind_dir_sin = _daily_stats(np.sin(angle).mask(calm, 0.0), ("mean",), min_hours)
    wind_dir_cos = _daily_stats(np.cos(angle).mask(calm, 0.0), ("mean",), min_hours)

    daily = pd.DataFrame(
        {
            "temp_mean": temperature["mean"],
            "temp_min": temperature["min"],
            "temp_max": temperature["max"],
            "humidity_mean": humidity["mean"],
            "pressure_mean": pressure["mean"],
            "wind_speed_mean": wind_speed["mean"],
            "wind_speed_max": wind_speed["max"],
            "wind_dir_sin": wind_dir_sin["mean"],
            "wind_dir_cos": wind_dir_cos["mean"],
        }
    )

    wind_max = daily["wind_speed_max"]
    daily[WIND_TARGET] = (
        (wind_max >= STRONG_WIND_THRESHOLD).astype(float).where(wind_max.notna())
    )
    return daily.sort_index()


def build_daily(
    data_dir: Path, split: Split, min_hours: int = DEFAULT_MIN_HOURS
) -> pd.DataFrame:
    """Load one split, apply the cleaning rules and aggregate it into days."""
    hourly = load_split(data_dir, split, NUMERIC_VARIABLES)
    return daily_features(clean_hourly(hourly), min_hours=min_hours)


def build_all_daily(data_dir: Path, min_hours: int = DEFAULT_MIN_HOURS) -> pd.DataFrame:
    """Build one daily table covering the source train and test files."""
    parts = [build_daily(data_dir, split, min_hours) for split in ("train", "test")]
    return pd.concat(parts).sort_index()
