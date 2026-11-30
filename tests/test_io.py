from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from weather_mlp.io import (
    VARIABLES,
    kelvin_to_celsius,
    load_cities,
    load_split,
    load_variable,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def write_variable(data_dir: Path, split: str, variable: str, text: str) -> None:
    path = data_dir / split / f"{variable}_{split}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def tiny_data_dir(tmp_path: Path) -> Path:
    write_variable(
        tmp_path,
        "train",
        "temperature",
        "datetime;Alpha;Beta\n"
        "02.01.2015 01:00;274.15;\n"
        "01.01.2015 23:00;273.15;283.15\n",
    )
    write_variable(
        tmp_path,
        "train",
        "weather_description",
        "datetime;Alpha;Beta\n01.01.2015 23:00;mist;\n",
    )
    (tmp_path / "city_attributes.csv").write_text(
        "City;Country;Latitude;Longitude\nAlpha;X;1.5;2.5\nBeta;Y;-3.0;4.0\n",
        encoding="utf-8",
    )
    return tmp_path


def test_load_variable_parses_timestamps_and_sorts(tiny_data_dir: Path) -> None:
    frame = load_variable(tiny_data_dir, "train", "temperature")

    assert list(frame.columns) == ["Alpha", "Beta"]
    assert frame.columns.name == "city"
    assert list(frame.index) == [
        pd.Timestamp("2015-01-01 23:00"),
        pd.Timestamp("2015-01-02 01:00"),
    ]
    assert frame.dtypes.eq(float).all()
    assert np.isnan(frame.loc["2015-01-02 01:00", "Beta"])


def test_load_variable_keeps_descriptions_as_text(tiny_data_dir: Path) -> None:
    frame = load_variable(tiny_data_dir, "train", "weather_description")

    assert frame.loc["2015-01-01 23:00", "Alpha"] == "mist"
    assert pd.isna(frame.loc["2015-01-01 23:00", "Beta"])


def test_load_variable_rejects_unknown_variable(tiny_data_dir: Path) -> None:
    with pytest.raises(ValueError):
        load_variable(tiny_data_dir, "train", "rainfall")


def test_kelvin_to_celsius() -> None:
    frame = pd.DataFrame({"Alpha": [273.15, 300.0]})

    result = kelvin_to_celsius(frame)

    assert result["Alpha"].tolist() == pytest.approx([0.0, 26.85])


def test_load_split_converts_temperature(tiny_data_dir: Path) -> None:
    tables = load_split(tiny_data_dir, "train", ("temperature",))

    assert tables["temperature"].loc["2015-01-01 23:00", "Alpha"] == pytest.approx(0)
    assert tables["temperature"].loc["2015-01-01 23:00", "Beta"] == pytest.approx(10)


def test_load_cities_assigns_ids_in_file_order(tiny_data_dir: Path) -> None:
    cities = load_cities(tiny_data_dir)

    assert list(cities.index) == ["Alpha", "Beta"]
    assert cities["city_id"].tolist() == [0, 1]
    assert list(cities.columns) == ["city_id", "country", "latitude", "longitude"]
    assert cities.loc["Beta", "latitude"] == pytest.approx(-3.0)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="dataset not available")
def test_real_dataset_tables_share_timestamps_and_cities() -> None:
    cities = load_cities(DATA_DIR)
    for split in ("train", "test"):
        tables = load_split(DATA_DIR, split, VARIABLES)
        reference = tables["temperature"]
        assert list(reference.columns) == list(cities.index)
        for frame in tables.values():
            assert frame.index.equals(reference.index)
            assert list(frame.columns) == list(reference.columns)
