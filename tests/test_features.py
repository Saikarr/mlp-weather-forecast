import json

import numpy as np
import pandas as pd
import pytest

from weather_mlp.daily import FEATURE_COLUMNS, TEMPERATURE_TARGET, WIND_TARGET
from weather_mlp.features import (
    Dataset,
    FeatureConfig,
    FeatureEncoder,
    Scaler,
    build_datasets,
    encode_day_of_year,
)
from weather_mlp.windows import build_windows, split_windows

N_VARIABLES = len(FEATURE_COLUMNS)
CITIES = pd.DataFrame(
    {
        "latitude": [10.0, 20.0, 60.0],
        "longitude": [-100.0, 0.0, 40.0],
    },
    index=pd.Index(["Gamma", "Alpha", "Beta"], name="city"),
)


@pytest.fixture
def daily() -> pd.DataFrame:
    """Random complete daily table; every city has its own temperature level."""
    dates = pd.date_range("2015-10-01", "2017-01-31")
    index = pd.MultiIndex.from_product([sorted(CITIES.index), dates])
    index = index.set_names(["city", "date"])
    rng = np.random.default_rng(0)
    values = rng.normal(size=(len(index), N_VARIABLES))
    frame = pd.DataFrame(values, index=index, columns=list(FEATURE_COLUMNS))
    level = {"Alpha": 5.0, "Beta": 25.0, "Gamma": -10.0}
    spread = {"Alpha": 1.0, "Beta": 3.0, "Gamma": 6.0}
    city = index.get_level_values("city")
    frame["temp_mean"] = frame["temp_mean"] * city.map(spread) + city.map(level)
    frame["pressure_mean"] = 1010 + 8 * frame["pressure_mean"]
    frame[WIND_TARGET] = (frame["wind_speed_max"] > 0).astype(float)
    return frame


@pytest.fixture
def windows(daily: pd.DataFrame) -> pd.DataFrame:
    return build_windows(daily)


def encode(
    daily: pd.DataFrame, windows: pd.DataFrame, **options
) -> tuple[FeatureEncoder, dict[str, Dataset]]:
    return build_datasets(daily, windows, CITIES, FeatureConfig(**options))


def value(daily: pd.DataFrame, window: tuple, lag: int, column: str) -> float:
    city, date = window
    return daily.loc[(city, date - pd.Timedelta(days=lag)), column]


@pytest.mark.parametrize(
    ("aggregation", "shape"),
    [
        ("flatten", (3 * N_VARIABLES,)),
        ("mean_trend", (2 * N_VARIABLES,)),
        ("mean", (N_VARIABLES,)),
        ("blocks", (3, N_VARIABLES)),
    ],
)
@pytest.mark.parametrize(
    ("city_encoding", "city_size"),
    [("none", 0), ("one_hot", len(CITIES)), ("coordinates", 2)],
)
def test_input_sizes(
    daily, windows, aggregation, shape, city_encoding, city_size
) -> None:
    _, datasets = encode(
        daily, windows, aggregation=aggregation, city_encoding=city_encoding
    )

    for split, dataset in datasets.items():
        n = len(split_windows(windows, split))
        assert len(dataset) == n > 0
        assert dataset.weather.shape == (n, *shape)
        assert dataset.static.shape == (n, city_size + 2)
        assert dataset.input_matrix().shape == (n, np.prod(shape) + city_size + 2)
        assert dataset.temperature.shape == dataset.wind.shape == (n,)
        assert dataset.weather.dtype == dataset.temperature.dtype == np.float32


def test_flatten_orders_days_from_oldest_and_leaves_out_skipped_day(
    daily, windows
) -> None:
    _, datasets = encode(daily, windows, normalization="none")
    dataset = datasets["val"]
    window = dataset.windows[7]

    expected = [value(daily, window, k, c) for k in (4, 3, 2) for c in FEATURE_COLUMNS]
    np.testing.assert_allclose(dataset.weather[7], expected, rtol=1e-6)


def test_inputs_do_not_depend_on_skipped_and_target_day(daily, windows) -> None:
    dates = daily.index.get_level_values("date")
    window = ("Alpha", pd.Timestamp("2016-03-10"))
    changed = daily.copy()
    changed.loc[(dates == "2016-03-09") | (dates == "2016-03-10")] += 50.0
    index = pd.MultiIndex.from_tuples([window], names=["city", "date"])

    encoder, _ = encode(daily, windows)

    before = encoder.transform(daily, index)
    after = encoder.transform(changed, index)
    np.testing.assert_array_equal(before.input_matrix(), after.input_matrix())
    assert before.temperature_celsius[0] != after.temperature_celsius[0]


def test_blocks_hold_the_same_values_as_flatten(daily, windows) -> None:
    _, flat = encode(daily, windows, aggregation="flatten")
    _, blocks = encode(daily, windows, aggregation="blocks")

    np.testing.assert_array_equal(
        flat["train"].input_matrix(), blocks["train"].input_matrix()
    )


def test_mean_and_trend_values(daily, windows) -> None:
    _, datasets = encode(daily, windows, aggregation="mean_trend", normalization="none")
    dataset = datasets["train"]
    window = dataset.windows[3]

    days = [value(daily, window, lag, "temp_mean") for lag in (4, 3, 2)]
    column = FEATURE_COLUMNS.index("temp_mean")
    assert dataset.weather[3, column] == pytest.approx(np.mean(days), rel=1e-5)
    trend = dataset.weather[3, N_VARIABLES + column]
    assert trend == pytest.approx(days[2] - days[0], rel=1e-5)


@pytest.mark.parametrize("aggregation", ["flatten", "mean_trend", "mean", "blocks"])
def test_standardized_train_inputs_have_zero_mean_and_unit_variance(
    daily, windows, aggregation
) -> None:
    _, datasets = encode(daily, windows, aggregation=aggregation)

    weather = datasets["train"].weather
    if aggregation in ("flatten", "blocks"):
        weather = weather.reshape(-1, N_VARIABLES)
    np.testing.assert_allclose(weather.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(weather.std(axis=0), 1.0, atol=1e-5)


def test_minmax_train_inputs_fill_unit_range(daily, windows) -> None:
    _, datasets = encode(daily, windows, normalization="minmax")

    weather = datasets["train"].weather.reshape(-1, N_VARIABLES)
    np.testing.assert_allclose(weather.min(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(weather.max(axis=0), 1.0, atol=1e-6)


def test_per_city_standardization_removes_city_level(daily, windows) -> None:
    _, datasets = encode(daily, windows, normalization="standard_per_city")

    dataset = datasets["train"]
    days = dataset.weather.reshape(len(dataset), 3, N_VARIABLES)
    for city in CITIES.index:
        rows = days[dataset.windows.get_level_values("city") == city]
        np.testing.assert_allclose(rows.mean(axis=(0, 1)), 0.0, atol=1e-5)
        np.testing.assert_allclose(rows.std(axis=(0, 1)), 1.0, atol=1e-5)


@pytest.mark.parametrize("normalization", ["minmax", "standard", "standard_per_city"])
@pytest.mark.parametrize("target", ["standard", "delta", "standard_per_city"])
def test_statistics_come_from_train_only(daily, windows, normalization, target) -> None:
    options = {
        "normalization": normalization,
        "temperature_target": target,
        "city_encoding": "coordinates",
    }
    changed = daily.copy()
    changed.loc[changed.index.get_level_values("date") > "2015-11-30"] *= 10

    encoder, datasets = encode(daily, windows, **options)
    encoder_changed, datasets_changed = encode(changed, windows, **options)

    assert encoder.statistics() == encoder_changed.statistics()
    np.testing.assert_array_equal(
        datasets["train"].input_matrix(), datasets_changed["train"].input_matrix()
    )


@pytest.mark.parametrize("target", ["standard", "delta", "standard_per_city"])
def test_temperature_encoding_is_invertible(daily, windows, target) -> None:
    _, datasets = encode(daily, windows, temperature_target=target)

    for dataset in datasets.values():
        expected = daily.loc[dataset.windows, TEMPERATURE_TARGET].to_numpy()
        np.testing.assert_array_equal(dataset.temperature_celsius, expected)
        decoded = dataset.decode_temperature(dataset.temperature)
        np.testing.assert_allclose(decoded, expected, atol=1e-4)
    train = datasets["train"].temperature
    assert train.mean() == pytest.approx(0.0, abs=1e-5)
    assert train.std() == pytest.approx(1.0, abs=1e-5)


def test_delta_target_is_relative_to_last_input_day(daily, windows) -> None:
    encoder, datasets = encode(daily, windows, temperature_target="delta")
    dataset = datasets["val"]
    statistics = encoder.statistics()["temperature_target"]

    window = dataset.windows[5]
    delta = value(daily, window, 0, "temp_mean") - value(daily, window, 2, "temp_mean")
    expected = (delta - statistics["offset"]["all"][0]) / statistics["scale"]["all"][0]
    assert dataset.temperature[5] == pytest.approx(expected, rel=1e-4)


def test_decode_temperature_rejects_wrong_shape(daily, windows) -> None:
    _, datasets = encode(daily, windows)
    dataset = datasets["val"]

    with pytest.raises(ValueError, match="Expected shape"):
        dataset.decode_temperature(dataset.temperature[:, None])


def test_wind_target_is_binary_value_of_target_day(daily, windows) -> None:
    _, datasets = encode(daily, windows)
    dataset = datasets["test"]

    np.testing.assert_array_equal(
        dataset.wind, daily.loc[dataset.windows, WIND_TARGET].to_numpy()
    )
    assert set(np.unique(dataset.wind)) == {0.0, 1.0}


def test_one_hot_follows_order_of_cities_table(daily, windows) -> None:
    _, datasets = encode(daily, windows)
    dataset = datasets["train"]

    one_hot = dataset.static[:, : len(CITIES)]
    np.testing.assert_array_equal(one_hot.sum(axis=1), 1.0)
    names = CITIES.index[one_hot.argmax(axis=1)]
    assert list(names) == list(dataset.windows.get_level_values("city"))


def test_day_of_year_encoding_is_cyclic() -> None:
    dates = ["2015-12-31", "2016-01-01", "2016-07-01"]
    index = pd.MultiIndex.from_product(
        [["Alpha"], pd.DatetimeIndex(dates)], names=["city", "date"]
    )

    encoded = encode_day_of_year(index)

    np.testing.assert_allclose(np.hypot(*encoded.T), 1.0)
    assert np.linalg.norm(encoded[0] - encoded[1]) < 0.05
    assert np.linalg.norm(encoded[1] - encoded[2]) > 1.9


def test_selected_variables_only(daily, windows) -> None:
    _, datasets = encode(
        daily, windows, variables=("temp_mean", "wind_speed_max"), normalization="none"
    )
    dataset = datasets["val"]

    assert dataset.weather.shape[1] == 6
    window = dataset.windows[0]
    assert dataset.weather[0, 1] == pytest.approx(
        value(daily, window, 4, "wind_speed_max"), rel=1e-5
    )


def test_statistics_are_json_serializable(daily, windows) -> None:
    encoder, _ = encode(
        daily,
        windows,
        aggregation="mean_trend",
        normalization="standard_per_city",
        city_encoding="coordinates",
    )

    statistics = json.loads(json.dumps(encoder.statistics()))

    weather = statistics["weather"]
    assert weather["columns"][0] == "temp_mean:mean"
    assert weather["columns"][N_VARIABLES] == "temp_mean:trend"
    assert set(weather["offset"]) == set(CITIES.index)
    assert len(weather["scale"]["Alpha"]) == 2 * N_VARIABLES
    assert statistics["coordinates"]["columns"] == ["latitude", "longitude"]


def test_scaler_only_shifts_constant_columns() -> None:
    values = np.array([[0.1, 1.0], [0.1, 3.0], [0.1, 5.0]])

    for method in ("minmax", "standard"):
        groups = np.zeros(3, dtype=int)
        scaler = Scaler.fit(values, groups, 1, method)
        scaled = scaler.transform(values, groups)
        np.testing.assert_allclose(scaled[:, 0], 0.0, atol=1e-12)
        assert np.isfinite(scaled).all()


def test_incomplete_window_is_rejected(daily, windows) -> None:
    encoder, _ = encode(daily, windows)
    outside = pd.MultiIndex.from_tuples(
        [("Alpha", pd.Timestamp("2015-10-02"))], names=["city", "date"]
    )

    with pytest.raises(ValueError, match="missing values"):
        encoder.transform(daily, outside)


def test_city_without_training_windows_is_rejected(daily, windows) -> None:
    encoder = FeatureEncoder(CITIES, FeatureConfig(normalization="standard_per_city"))
    train = split_windows(windows, "train")
    encoder.fit(daily, train[train.get_level_values("city") != "Beta"])

    with pytest.raises(ValueError, match="no training windows"):
        encoder.transform(daily, train)


def test_unknown_city_is_rejected(daily, windows) -> None:
    encoder = FeatureEncoder(CITIES.drop(index="Beta"), FeatureConfig())

    with pytest.raises(ValueError, match="Unknown cities: .*Beta"):
        encoder.fit(daily, split_windows(windows, "train"))


def test_transform_requires_fit(daily, windows) -> None:
    encoder = FeatureEncoder(CITIES, FeatureConfig())

    with pytest.raises(RuntimeError, match="fitted"):
        encoder.transform(daily, split_windows(windows, "train"))


@pytest.mark.parametrize(
    "options",
    [
        {"aggregation": "median"},
        {"normalization": "l2"},
        {"city_encoding": "embedding"},
        {"temperature_target": "raw"},
        {"variables": ("temperature",)},
        {"variables": ()},
    ],
)
def test_invalid_config_is_rejected(options) -> None:
    with pytest.raises(ValueError):
        FeatureConfig(**options)


def test_skipped_day_targets_are_standardized_values_of_day_x(daily, windows) -> None:
    names = ("temp_mean", "wind_speed_max")
    encoder, datasets = encode(daily, windows, skipped_day=names)
    statistics = encoder.statistics()["skipped_day"]

    train = datasets["train"].skipped_day
    np.testing.assert_allclose(train.mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(train.std(axis=0), 1, atol=1e-5)
    val = datasets["val"]
    decoded = val.skipped_day * statistics["scale"]["all"] + statistics["offset"]["all"]
    for row in (0, len(val) - 1):
        expected = [value(daily, val.windows[row], 1, name) for name in names]
        np.testing.assert_allclose(decoded[row], expected, rtol=1e-4, atol=1e-4)


def test_skipped_day_targets_do_not_change_inputs(daily, windows) -> None:
    _, without = encode(daily, windows)
    _, with_targets = encode(daily, windows, skipped_day=("temp_mean",))

    assert without["val"].skipped_day.shape == (len(without["val"]), 0)
    np.testing.assert_array_equal(
        without["val"].input_matrix(), with_targets["val"].input_matrix()
    )


def test_skipped_day_targets_require_complete_day_x(daily, windows) -> None:
    daily = daily.copy()
    city, date = split_windows(windows, "val")[3]
    daily.loc[(city, date - pd.Timedelta(days=1)), "temp_mean"] = np.nan
    # This day is an input of other windows, so only this window is encoded.
    selected = windows.loc[[(city, date)]]
    selected = pd.concat([windows[windows["split"] != "val"], selected])

    encode(daily, selected)
    with pytest.raises(ValueError, match="skipped_day contains missing values"):
        encode(daily, selected, skipped_day=("temp_mean",))


def test_unknown_skipped_day_variable_is_rejected() -> None:
    with pytest.raises(ValueError, match="day X"):
        FeatureConfig(skipped_day=("temperature_tomorrow",))
