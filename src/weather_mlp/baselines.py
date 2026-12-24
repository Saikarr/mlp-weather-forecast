"""Reference predictors that do not use a neural network.

Persistence assumes that the weather stays as it was on the input days.
Climatology predicts what is typical for a city and a time of the year, based
on the training split only. The city regression is a separate linear regression
for every city.
"""

import numpy as np
import pandas as pd

from weather_mlp.daily import FEATURE_COLUMNS, TEMPERATURE_TARGET, WIND_TARGET
from weather_mlp.features import encode_day_of_year
from weather_mlp.windows import INPUT_LAGS, TARGET_LAG, day_values, split_labels

DAYS_IN_CLIMATOLOGY = 365
SMOOTHING_DAYS = 31


def _train_days(daily: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return one column of the training days as a (date x city) table."""
    dates = daily.index.get_level_values("date")
    return daily.loc[split_labels(dates) == "train", column].unstack("city")


def _look_up(table: pd.DataFrame, rows: np.ndarray, cities: pd.Index) -> np.ndarray:
    """Return ``table`` values at the given (row label, city) pairs."""
    row_index = table.index.get_indexer(rows)
    column_index = table.columns.get_indexer(cities)
    if (column_index < 0).any():
        unknown = sorted(set(cities[column_index < 0]))
        raise ValueError(f"Cities without training data: {unknown}")
    if (row_index < 0).any():
        unknown = sorted(set(rows[row_index < 0].tolist()))
        raise ValueError(f"No training data for {table.index.name}: {unknown}")
    return table.to_numpy()[row_index, column_index]


def _day_of_year(dates: pd.DatetimeIndex) -> np.ndarray:
    """Return the day of year with the last day of leap years merged into 365."""
    return np.minimum(dates.day_of_year.to_numpy(), DAYS_IN_CLIMATOLOGY)


def temperature_climatology(
    daily: pd.DataFrame, smoothing_days: int = SMOOTHING_DAYS
) -> pd.DataFrame:
    """Return the typical temperature per day of year (rows) and city (columns).

    Training temperatures are averaged for every day of year and smoothed with
    a centered moving average of ``smoothing_days`` days (an odd number) that
    wraps around the end of the year.
    """
    if smoothing_days < 1 or smoothing_days % 2 == 0:
        raise ValueError(
            f"smoothing_days must be odd and positive, got {smoothing_days}"
        )
    train = _train_days(daily, TEMPERATURE_TARGET)
    table = train.groupby(_day_of_year(train.index)).mean()
    table = table.reindex(range(1, DAYS_IN_CLIMATOLOGY + 1)).rename_axis("day_of_year")
    if smoothing_days == 1:
        return table

    half = smoothing_days // 2
    padded = pd.concat([table.iloc[-half:], table, table.iloc[:half]])
    smooth = padded.rolling(smoothing_days, center=True, min_periods=1).mean()
    return smooth.iloc[half:-half]


def wind_climatology(daily: pd.DataFrame) -> pd.DataFrame:
    """Return the share of strong wind days per month (rows) and city (columns)."""
    train = _train_days(daily, WIND_TARGET)
    return train.groupby(train.index.month).mean().rename_axis("month")


def predict_temperature_persistence(
    daily: pd.DataFrame, windows: pd.MultiIndex
) -> np.ndarray:
    """Predict the mean temperature of the last input day."""
    return day_values(daily, windows, min(INPUT_LAGS), [TEMPERATURE_TARGET])[:, 0]


def predict_temperature_climatology(
    daily: pd.DataFrame, windows: pd.MultiIndex, smoothing_days: int = SMOOTHING_DAYS
) -> np.ndarray:
    """Predict the typical temperature of the city on the day of year of ``O``."""
    return _look_up(
        temperature_climatology(daily, smoothing_days),
        _day_of_year(windows.get_level_values("date")),
        windows.get_level_values("city"),
    )


def predict_wind_persistence(daily: pd.DataFrame, windows: pd.MultiIndex) -> np.ndarray:
    """Score windows with the maximum wind speed of the three input days."""
    speeds = [day_values(daily, windows, k, ["wind_speed_max"]) for k in INPUT_LAGS]
    return np.max(np.concatenate(speeds, axis=1), axis=1)


def predict_wind_climatology(daily: pd.DataFrame, windows: pd.MultiIndex) -> np.ndarray:
    """Score windows with the strong wind share of the city in the month of ``O``."""
    return _look_up(
        wind_climatology(daily),
        windows.get_level_values("date").month.to_numpy(),
        windows.get_level_values("city"),
    )


def predict_temperature_city_regression(
    daily: pd.DataFrame, windows: pd.MultiIndex, fit_windows: pd.MultiIndex
) -> np.ndarray:
    """Predict the temperature with a linear regression fitted for every city.

    The inputs are all features of the three input days and the day of year. The
    coefficients are found by least squares on ``fit_windows``.
    """

    def inputs(rows: pd.MultiIndex) -> np.ndarray:
        days = [day_values(daily, rows, lag, FEATURE_COLUMNS) for lag in INPUT_LAGS]
        return np.concatenate([*days, encode_day_of_year(rows)], axis=1)

    predictions = np.empty(len(windows))
    cities = windows.get_level_values("city")
    for city in cities.unique():
        fit_rows = fit_windows[fit_windows.get_level_values("city") == city]
        if len(fit_rows) == 0:
            raise ValueError(f"Cities without training data: {[city]}")
        fit_inputs = inputs(fit_rows)
        target = day_values(daily, fit_rows, TARGET_LAG, [TEMPERATURE_TARGET])[:, 0]
        # Centering replaces the constant term and keeps the problem well scaled.
        center = fit_inputs.mean(axis=0)
        coefficients = np.linalg.lstsq(
            fit_inputs - center, target - target.mean(), rcond=None
        )[0]
        selected = (cities == city).nonzero()[0]
        shifted = inputs(windows[selected]) - center
        predictions[selected] = target.mean() + shifted @ coefficients
    return predictions
