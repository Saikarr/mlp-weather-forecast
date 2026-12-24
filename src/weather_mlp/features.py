"""Encoding of windows into network inputs and targets.

All statistics (means, deviations, ranges) are fitted on the training windows
only and then applied unchanged to the validation and test windows.
"""

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import pandas as pd

from weather_mlp.daily import FEATURE_COLUMNS, TEMPERATURE_TARGET, WIND_TARGET
from weather_mlp.windows import (
    INPUT_LAGS,
    SKIPPED_LAG,
    SPLIT_RANGES,
    TARGET_LAG,
    day_values,
    split_windows,
)

Aggregation = Literal["flatten", "mean_trend", "mean", "blocks"]
Normalization = Literal["none", "minmax", "standard", "standard_per_city"]
CityEncoding = Literal["none", "one_hot", "coordinates"]
TemperatureEncoding = Literal["standard", "delta", "standard_per_city"]

DAYS_PER_YEAR = 365.25
MIN_SCALE = 1e-9


@dataclass(frozen=True)
class FeatureConfig:
    """Choice of input variables and encodings.

    ``variables`` are the daily features taken from every input day.

    ``aggregation`` turns the three input days into weather inputs:

    - ``flatten``: values of all days joined into one vector, oldest day first,
    - ``mean_trend``: mean over the days and the last day minus the first day,
    - ``mean``: mean over the days only,
    - ``blocks``: separate vector for every day, for models with shared weights.

    ``normalization`` applies to the weather inputs: ``none``, ``minmax``
    (range 0 - 1), ``standard`` (zero mean, unit variance) or
    ``standard_per_city`` (the same, separately for every city).

    ``city_encoding`` is ``none``, ``one_hot`` or ``coordinates`` (standardized
    latitude and longitude).

    ``temperature_target`` is the standardized temperature of day ``O``
    (``standard``), its standardized difference from the last input day
    (``delta``) or the temperature standardized separately for every city
    (``standard_per_city``).

    ``skipped_day`` lists daily features of day ``X`` that are standardized and
    returned as additional targets. They are never a part of the inputs.
    """

    variables: tuple[str, ...] = FEATURE_COLUMNS
    aggregation: Aggregation = "flatten"
    normalization: Normalization = "standard"
    city_encoding: CityEncoding = "one_hot"
    temperature_target: TemperatureEncoding = "standard"
    skipped_day: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        choices = {
            "aggregation": Aggregation,
            "normalization": Normalization,
            "city_encoding": CityEncoding,
            "temperature_target": TemperatureEncoding,
        }
        for field, allowed in choices.items():
            value = getattr(self, field)
            if value not in get_args(allowed):
                raise ValueError(
                    f"Unknown {field}: {value!r}, expected one of {get_args(allowed)}"
                )
        unknown = [v for v in self.variables if v not in FEATURE_COLUMNS]
        if unknown or not self.variables:
            raise ValueError(f"Invalid input variables: {self.variables}")
        if any(v not in FEATURE_COLUMNS for v in self.skipped_day):
            raise ValueError(f"Invalid variables of day X: {self.skipped_day}")


@dataclass(frozen=True)
class Scaler:
    """Affine scaling ``(value - offset) / scale``.

    ``offset`` and ``scale`` have one row per group (one city, or a single
    group for global statistics) and one column per scaled quantity.
    """

    offset: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(
        cls,
        values: np.ndarray,
        groups: np.ndarray,
        n_groups: int,
        method: Literal["none", "minmax", "standard"],
    ) -> "Scaler":
        """Fit the scaling of every column of ``values`` within every group.

        Quantities that are constant within a group are only shifted. Groups
        without any row get NaN statistics.
        """
        if method == "none":
            shape = (n_groups, values.shape[1])
            return cls(np.zeros(shape), np.ones(shape))

        grouped = pd.DataFrame(values).groupby(groups)
        if method == "minmax":
            offset = grouped.min()
            scale = grouped.max() - offset
        else:
            offset = grouped.mean()
            scale = grouped.std(ddof=0)
        scale = scale.mask(scale < MIN_SCALE, 1.0)
        index = range(n_groups)
        return cls(offset.reindex(index).to_numpy(), scale.reindex(index).to_numpy())

    def transform(self, values: np.ndarray, groups: np.ndarray) -> np.ndarray:
        return (values - self.offset[groups]) / self.scale[groups]


@dataclass(frozen=True)
class Dataset:
    """Encoded inputs and targets of a set of windows, one row per window."""

    windows: pd.MultiIndex
    """(city, date of day ``O``) of every row."""
    weather: np.ndarray
    """Weather inputs: (n, inputs), or (n, 3 days, variables) for ``blocks``."""
    static: np.ndarray
    """Inputs that do not depend on the input days: city and day of year."""
    temperature: np.ndarray
    """Encoded temperature target."""
    temperature_offset: np.ndarray
    temperature_scale: np.ndarray
    """The encoded temperature is ``(celsius - offset) / scale`` of the row."""
    temperature_celsius: np.ndarray
    """Mean temperature of day ``O`` in degrees Celsius."""
    wind: np.ndarray
    """Strong wind on day ``O``: 1 or 0."""
    skipped_day: np.ndarray
    """Standardized values of day ``X``: (n, variables), possibly 0 variables."""

    def __len__(self) -> int:
        return len(self.windows)

    def input_matrix(self) -> np.ndarray:
        """Return all inputs joined into one (n, inputs) matrix."""
        weather = self.weather.reshape(len(self), -1)
        return np.concatenate([weather, self.static], axis=1)

    def decode_temperature(self, encoded: np.ndarray) -> np.ndarray:
        """Convert encoded temperatures of all rows to degrees Celsius."""
        if np.shape(encoded) != self.temperature_offset.shape:
            raise ValueError(
                f"Expected shape {self.temperature_offset.shape}, "
                f"got {np.shape(encoded)}"
            )
        return encoded * self.temperature_scale + self.temperature_offset


class FeatureEncoder:
    """Encodes windows according to a :class:`FeatureConfig`.

    ``cities`` is indexed by city name and holds ``latitude`` and
    ``longitude``. The order of its rows defines the one-hot positions.
    """

    def __init__(self, cities: pd.DataFrame, config: FeatureConfig) -> None:
        self.cities = cities
        self.config = config
        self._weather_scaler: Scaler | None = None
        self._coordinate_scaler: Scaler | None = None
        self._temperature_scaler: Scaler | None = None
        self._skipped_day_scaler: Scaler | None = None

    def fit(self, daily: pd.DataFrame, windows: pd.MultiIndex) -> "FeatureEncoder":
        """Fit all statistics on the given (training) windows."""
        if len(windows) == 0:
            raise ValueError("Cannot fit the encoder on an empty set of windows")
        city_ids = self._city_ids(windows)

        rows, row_cities = self._weather_rows(daily, windows, city_ids)
        per_city = self.config.normalization == "standard_per_city"
        self._weather_scaler = Scaler.fit(
            rows,
            self._groups(row_cities, per_city),
            self._n_groups(per_city),
            "standard" if per_city else self.config.normalization,
        )

        self._coordinate_scaler = Scaler.fit(
            self._coordinates(city_ids), np.zeros_like(city_ids), 1, "standard"
        )

        per_city = self.config.temperature_target == "standard_per_city"
        celsius, reference = self._temperature(daily, windows)
        self._temperature_scaler = Scaler.fit(
            (celsius - reference)[:, None],
            self._groups(city_ids, per_city),
            self._n_groups(per_city),
            "standard",
        )

        self._skipped_day_scaler = Scaler.fit(
            self._skipped_day(daily, windows), np.zeros_like(city_ids), 1, "standard"
        )
        return self

    def transform(self, daily: pd.DataFrame, windows: pd.MultiIndex) -> Dataset:
        """Encode windows with the fitted statistics."""
        if self._weather_scaler is None:
            raise RuntimeError("The encoder has to be fitted first")
        city_ids = self._city_ids(windows)

        rows, row_cities = self._weather_rows(daily, windows, city_ids)
        per_city = self.config.normalization == "standard_per_city"
        rows = self._weather_scaler.transform(rows, self._groups(row_cities, per_city))
        if self.config.aggregation == "blocks":
            weather = rows.reshape(len(windows), len(INPUT_LAGS), -1)
        else:
            weather = rows.reshape(len(windows), -1)

        static = np.concatenate(
            [self._encode_city(city_ids), encode_day_of_year(windows)], axis=1
        )

        per_city = self.config.temperature_target == "standard_per_city"
        groups = self._groups(city_ids, per_city)
        celsius, reference = self._temperature(daily, windows)
        offset = reference + self._temperature_scaler.offset[groups, 0]
        scale = self._temperature_scaler.scale[groups, 0]
        wind = day_values(daily, windows, TARGET_LAG, [WIND_TARGET])[:, 0]
        skipped_day = self._skipped_day_scaler.transform(
            self._skipped_day(daily, windows), np.zeros_like(city_ids)
        )

        dataset = Dataset(
            windows=windows,
            weather=weather.astype(np.float32),
            static=static.astype(np.float32),
            temperature=((celsius - offset) / scale).astype(np.float32),
            temperature_offset=offset,
            temperature_scale=scale,
            temperature_celsius=celsius,
            wind=wind.astype(np.float32),
            skipped_day=skipped_day.astype(np.float32),
        )
        for name in ("weather", "static", "temperature", "wind", "skipped_day"):
            if not np.isfinite(getattr(dataset, name)).all():
                raise ValueError(
                    f"Encoded {name} contains missing values: some windows are "
                    "incomplete or their city has no training windows"
                )
        return dataset

    def statistics(self) -> dict:
        """Return the fitted statistics as a JSON-serializable dictionary."""
        if self._weather_scaler is None:
            raise RuntimeError("The encoder has to be fitted first")

        def describe(scaler: Scaler, columns: list[str]) -> dict:
            groups = ["all"] if len(scaler.offset) == 1 else list(self.cities.index)
            return {
                "columns": columns,
                "offset": dict(zip(groups, scaler.offset.tolist(), strict=True)),
                "scale": dict(zip(groups, scaler.scale.tolist(), strict=True)),
            }

        variables = list(self.config.variables)
        if self.config.aggregation == "mean":
            variables = [f"{v}:mean" for v in variables]
        elif self.config.aggregation == "mean_trend":
            variables = [f"{v}:{part}" for part in ("mean", "trend") for v in variables]
        result = {
            "weather": describe(self._weather_scaler, variables),
            "temperature_target": describe(
                self._temperature_scaler, [TEMPERATURE_TARGET]
            ),
        }
        if self.config.city_encoding == "coordinates":
            result["coordinates"] = describe(
                self._coordinate_scaler, ["latitude", "longitude"]
            )
        if self.config.skipped_day:
            result["skipped_day"] = describe(
                self._skipped_day_scaler, list(self.config.skipped_day)
            )
        return result

    def _city_ids(self, windows: pd.MultiIndex) -> np.ndarray:
        names = windows.get_level_values("city")
        ids = self.cities.index.get_indexer(names)
        if (ids < 0).any():
            raise ValueError(f"Unknown cities: {sorted(set(names[ids < 0]))}")
        return ids

    def _groups(self, city_ids: np.ndarray, per_city: bool) -> np.ndarray:
        return city_ids if per_city else np.zeros_like(city_ids)

    def _n_groups(self, per_city: bool) -> int:
        return len(self.cities) if per_city else 1

    def _weather_rows(
        self, daily: pd.DataFrame, windows: pd.MultiIndex, city_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return unscaled weather values and the city of every returned row.

        Without aggregation there is one row per input day, so that all days
        share the statistics of a variable. With aggregation there is one row
        per window, and every mean and trend has its own statistics.
        """
        days = np.stack(
            [day_values(daily, windows, k, self.config.variables) for k in INPUT_LAGS],
            axis=1,
        )
        if self.config.aggregation in ("flatten", "blocks"):
            rows = days.reshape(-1, days.shape[2])
            return rows, np.repeat(city_ids, len(INPUT_LAGS))

        mean = days.mean(axis=1)
        if self.config.aggregation == "mean":
            return mean, city_ids
        trend = days[:, -1] - days[:, 0]
        return np.concatenate([mean, trend], axis=1), city_ids

    def _temperature(
        self, daily: pd.DataFrame, windows: pd.MultiIndex
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the target in degrees Celsius and its reference value."""
        column = [TEMPERATURE_TARGET]
        celsius = day_values(daily, windows, TARGET_LAG, column)[:, 0]
        if self.config.temperature_target == "delta":
            return celsius, day_values(daily, windows, min(INPUT_LAGS), column)[:, 0]
        return celsius, np.zeros_like(celsius)

    def _skipped_day(self, daily: pd.DataFrame, windows: pd.MultiIndex) -> np.ndarray:
        return day_values(daily, windows, SKIPPED_LAG, self.config.skipped_day)

    def _coordinates(self, city_ids: np.ndarray) -> np.ndarray:
        return self.cities[["latitude", "longitude"]].to_numpy(dtype=float)[city_ids]

    def _encode_city(self, city_ids: np.ndarray) -> np.ndarray:
        if self.config.city_encoding == "one_hot":
            return np.eye(len(self.cities))[city_ids]
        if self.config.city_encoding == "coordinates":
            return self._coordinate_scaler.transform(
                self._coordinates(city_ids), np.zeros_like(city_ids)
            )
        return np.empty((len(city_ids), 0))


def encode_day_of_year(windows: pd.MultiIndex) -> np.ndarray:
    """Encode the day of year of day ``O`` as sine and cosine."""
    day = windows.get_level_values("date").day_of_year.to_numpy()
    angle = 2 * np.pi * day / DAYS_PER_YEAR
    return np.stack([np.sin(angle), np.cos(angle)], axis=1)


def build_datasets(
    daily: pd.DataFrame,
    windows: pd.DataFrame,
    cities: pd.DataFrame,
    config: FeatureConfig,
) -> tuple[FeatureEncoder, dict[str, Dataset]]:
    """Fit an encoder on the training windows and encode every split."""
    encoder = FeatureEncoder(cities, config).fit(daily, split_windows(windows, "train"))
    datasets = {
        split: encoder.transform(daily, split_windows(windows, split))
        for split in SPLIT_RANGES
    }
    return encoder, datasets
