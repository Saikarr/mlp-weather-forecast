"""Loading of the raw hourly weather dataset."""

from pathlib import Path
from typing import Literal

import pandas as pd

Split = Literal["train", "test"]

NUMERIC_VARIABLES = (
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "wind_direction",
)
CATEGORICAL_VARIABLES = ("weather_description",)
VARIABLES = NUMERIC_VARIABLES + CATEGORICAL_VARIABLES

DATETIME_FORMAT = "%d.%m.%Y %H:%M"
KELVIN_OFFSET = 273.15


def variable_path(data_dir: Path, split: Split, variable: str) -> Path:
    """Return the path of the CSV file holding one variable of one split."""
    return Path(data_dir) / split / f"{variable}_{split}.csv"


def load_variable(data_dir: Path, split: Split, variable: str) -> pd.DataFrame:
    """Load one variable as a table indexed by timestamp with one column per city.

    Values are returned in the units of the source file. Numeric variables are
    returned as floats, ``weather_description`` as strings with missing values
    kept as NaN.
    """
    if variable not in VARIABLES:
        raise ValueError(f"Unknown variable: {variable!r}")

    frame = pd.read_csv(variable_path(data_dir, split, variable), sep=";")
    frame["datetime"] = pd.to_datetime(frame["datetime"], format=DATETIME_FORMAT)
    frame = frame.set_index("datetime").sort_index()
    frame.columns.name = "city"

    if variable in NUMERIC_VARIABLES:
        frame = frame.astype(float)
    return frame


def kelvin_to_celsius(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert temperatures from kelvins to degrees Celsius."""
    return frame - KELVIN_OFFSET


def load_split(
    data_dir: Path,
    split: Split,
    variables: tuple[str, ...] = VARIABLES,
) -> dict[str, pd.DataFrame]:
    """Load the selected variables of one split.

    Temperature is converted to degrees Celsius, all other variables keep the
    units of the source files. All returned tables share the same timestamps
    and city columns.
    """
    tables = {}
    for variable in variables:
        frame = load_variable(data_dir, split, variable)
        if variable == "temperature":
            frame = kelvin_to_celsius(frame)
        tables[variable] = frame
    return tables


def load_cities(data_dir: Path) -> pd.DataFrame:
    """Load city attributes with a stable integer ``city_id``.

    The ids follow the order of cities in ``city_attributes.csv``. The returned
    table is indexed by city name and has the columns ``city_id``, ``country``,
    ``latitude`` and ``longitude``.
    """
    frame = pd.read_csv(Path(data_dir) / "city_attributes.csv", sep=";")
    frame = frame.rename(columns=str.lower).set_index("city")
    frame.insert(0, "city_id", range(len(frame)))
    return frame
