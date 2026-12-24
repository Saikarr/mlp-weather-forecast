from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

from weather_mlp.io import DATETIME_FORMAT, KELVIN_OFFSET

# Figures are only saved, so no window system is needed.
matplotlib.use("Agg")

CITIES = {"Alpha": (50.0, -100.0), "Beta": (30.0, 20.0), "Gamma": (10.0, 100.0)}
PERIODS = {"train": ("2014-11-15", "2016-02-10"), "test": ("2016-12-01", "2017-01-20")}


@pytest.fixture(scope="session")
def small_data_dir(tmp_path_factory) -> Path:
    """Source files with random hourly weather of three cities.

    The periods cover parts of the training, validation and test split.
    """
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    for split, (start, end) in PERIODS.items():
        hours = pd.date_range(start, end, freq="h")
        # Weather of a day is similar to the weather of the previous days.
        days = np.arange(len(hours)) // 24
        noise = rng.normal(size=(days.max() + 4, len(CITIES), 5))
        level = (noise[3:] + noise[2:-1] + noise[1:-2] + noise[:-3])[days] / 2
        hourly = level + 0.2 * rng.normal(size=level.shape)
        season = np.cos(2 * np.pi * hours.day_of_year.to_numpy() / 365.25)[:, None]
        latitude = np.array([position[0] for position in CITIES.values()])
        tables = {
            "temperature": KELVIN_OFFSET
            + 25
            - 0.4 * latitude * (1 + 0.4 * season)
            + 4 * hourly[..., 0],
            "humidity": np.clip(60 + 10 * hourly[..., 1], 5, 100).round(),
            "pressure": (1015 + 5 * hourly[..., 2]).round(),
            "wind_speed": np.clip(4 + 1.5 * hourly[..., 3], 0, None).round(),
            "wind_direction": (180 + 60 * hourly[..., 4]).round() % 360,
        }
        (root / split).mkdir()
        for variable, values in tables.items():
            frame = pd.DataFrame(
                values, columns=list(CITIES), index=hours.strftime(DATETIME_FORMAT)
            )
            path = root / split / f"{variable}_{split}.csv"
            frame.to_csv(path, sep=";", index_label="datetime")
    cities = pd.DataFrame(
        [(name, "Nowhere", *position) for name, position in CITIES.items()],
        columns=["City", "Country", "Latitude", "Longitude"],
    )
    cities.to_csv(root / "city_attributes.csv", sep=";", index=False)
    return root
