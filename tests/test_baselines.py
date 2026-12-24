import numpy as np
import pandas as pd
import pytest

from weather_mlp.baselines import (
    predict_temperature_city_regression,
    predict_temperature_climatology,
    predict_temperature_persistence,
    predict_wind_climatology,
    predict_wind_persistence,
    temperature_climatology,
    wind_climatology,
)
from weather_mlp.daily import FEATURE_COLUMNS, TEMPERATURE_TARGET, WIND_TARGET


def daily_table(
    start: str = "2012-10-01",
    end: str = "2016-12-31",
    cities: tuple[str, ...] = ("Alpha", "Beta"),
) -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [cities, pd.date_range(start, end)], names=["city", "date"]
    )
    daily = pd.DataFrame(0.0, index=index, columns=[*FEATURE_COLUMNS, WIND_TARGET])
    daily[WIND_TARGET] = 0.0
    return daily


def windows_of(*pairs: tuple[str, str]) -> pd.MultiIndex:
    return pd.MultiIndex.from_tuples(
        [(city, pd.Timestamp(date)) for city, date in pairs], names=["city", "date"]
    )


def test_temperature_persistence_uses_last_input_day() -> None:
    daily = daily_table()
    daily.loc[("Alpha", "2016-03-08"), TEMPERATURE_TARGET] = 7.0
    daily.loc[("Alpha", "2016-03-09"), TEMPERATURE_TARGET] = 100.0
    daily.loc[("Alpha", "2016-03-10"), TEMPERATURE_TARGET] = 200.0

    prediction = predict_temperature_persistence(
        daily, windows_of(("Alpha", "2016-03-10"))
    )

    assert list(prediction) == [7.0]


def test_wind_persistence_uses_maximum_of_input_days_only() -> None:
    daily = daily_table()
    for day, speed in {6: 3.0, 7: 8.0, 8: 5.0, 9: 20.0, 10: 30.0, 5: 40.0}.items():
        daily.loc[("Beta", f"2016-03-{day:02d}"), "wind_speed_max"] = speed

    prediction = predict_wind_persistence(daily, windows_of(("Beta", "2016-03-10")))

    assert list(prediction) == [8.0]


def test_temperature_climatology_averages_years_of_the_same_city() -> None:
    daily = daily_table()
    for year, value in ((2013, 10.0), (2014, 20.0), (2015, 30.0)):
        daily.loc[("Alpha", f"{year}-05-01"), TEMPERATURE_TARGET] = value
    windows = windows_of(("Alpha", "2017-05-01"), ("Beta", "2017-05-01"))

    exact = predict_temperature_climatology(daily, windows, smoothing_days=1)
    smooth = predict_temperature_climatology(daily, windows, smoothing_days=5)

    np.testing.assert_allclose(exact, [20.0, 0.0])
    np.testing.assert_allclose(smooth, [20.0 / 5, 0.0])


def test_temperature_climatology_wraps_around_new_year() -> None:
    daily = daily_table(start="2013-01-01")
    dates = daily.index.get_level_values("date")
    daily.loc[(dates.month == 12) & (dates.day == 31), TEMPERATURE_TARGET] = 9.0

    table = temperature_climatology(daily, smoothing_days=3)

    assert list(table.index) == list(range(1, 366))
    assert table.at[1, "Alpha"] == pytest.approx(3.0)
    assert table.at[2, "Alpha"] == pytest.approx(0.0)
    assert table.at[364, "Alpha"] == pytest.approx(3.0)


def test_day_366_is_merged_with_day_365() -> None:
    daily = daily_table(end="2012-12-31")
    daily.loc[("Alpha", "2012-12-30"), TEMPERATURE_TARGET] = 2.0
    daily.loc[("Alpha", "2012-12-31"), TEMPERATURE_TARGET] = 4.0

    prediction = predict_temperature_climatology(
        daily,
        windows_of(("Alpha", "2015-12-31"), ("Alpha", "2016-12-31")),
        smoothing_days=1,
    )

    np.testing.assert_allclose(prediction, [3.0, 3.0])


def test_wind_climatology_is_monthly_share_of_strong_wind() -> None:
    daily = daily_table()
    daily.loc[("Alpha", slice("2014-06-01", "2014-06-15")), WIND_TARGET] = 1.0

    table = wind_climatology(daily)
    prediction = predict_wind_climatology(
        daily, windows_of(("Alpha", "2016-06-10"), ("Beta", "2016-06-10"))
    )

    # June occurs in 2013, 2014 and 2015 of the training split: 90 days.
    assert table.at[6, "Alpha"] == pytest.approx(15 / 90)
    np.testing.assert_allclose(prediction, [15 / 90, 0.0])


def test_climatology_uses_training_days_only() -> None:
    daily = daily_table()
    changed = daily.copy()
    dates = changed.index.get_level_values("date")
    changed.loc[dates > "2015-11-30", [TEMPERATURE_TARGET, WIND_TARGET]] = 1.0

    pd.testing.assert_frame_equal(
        temperature_climatology(daily), temperature_climatology(changed)
    )
    pd.testing.assert_frame_equal(wind_climatology(daily), wind_climatology(changed))


def test_climatology_ignores_missing_days() -> None:
    daily = daily_table()
    daily[TEMPERATURE_TARGET] = 4.0
    daily.loc[("Alpha", "2014-02-10"), TEMPERATURE_TARGET] = np.nan

    assert (temperature_climatology(daily) == 4.0).all(axis=None)


def test_city_or_month_without_training_data_is_rejected() -> None:
    daily = daily_table(start="2015-09-01")

    with pytest.raises(ValueError, match="Cities without training data"):
        predict_wind_climatology(daily, windows_of(("Gamma", "2016-10-10")))
    with pytest.raises(ValueError, match="No training data for month"):
        predict_wind_climatology(daily, windows_of(("Alpha", "2016-03-10")))


def test_city_regression_finds_separate_coefficients_of_cities() -> None:
    daily = daily_table(start="2013-01-01", end="2013-12-31")
    rng = np.random.default_rng(0)
    daily[list(FEATURE_COLUMNS)] = rng.normal(size=(len(daily), len(FEATURE_COLUMNS)))
    # Temperature follows the pressure from two days before, in opposite ways.
    pressure = daily["pressure_mean"].unstack("city").shift(2)
    expected = pd.DataFrame(
        {"Alpha": 10 + 3 * pressure["Alpha"], "Beta": 5 - 2 * pressure["Beta"]}
    )
    daily[TEMPERATURE_TARGET] = expected.rename_axis(columns="city").unstack()
    dates = pd.date_range("2013-01-10", "2013-12-31")
    windows = pd.MultiIndex.from_product(
        [["Alpha", "Beta"], dates], names=["city", "date"]
    )
    is_fit = windows.get_level_values("date") < pd.Timestamp("2013-11-01")
    fit, new = windows[is_fit], windows[~is_fit]

    predictions = predict_temperature_city_regression(daily, new, fit)

    np.testing.assert_allclose(predictions, expected.unstack().loc[new], atol=1e-6)
    # Only the fitting windows are used to find the coefficients.
    changed = daily.copy()
    changed.loc[("Alpha", pd.Timestamp("2013-12-31")), TEMPERATURE_TARGET] = 99.0
    same = predict_temperature_city_regression(changed, new, fit)
    np.testing.assert_array_equal(predictions, same)
    with pytest.raises(ValueError, match="Cities without training data"):
        predict_temperature_city_regression(daily, new, fit[fit.isin(["Alpha"], 0)])


@pytest.mark.parametrize("smoothing_days", [0, 4, -1])
def test_smoothing_window_must_be_odd_and_positive(smoothing_days: int) -> None:
    with pytest.raises(ValueError, match="smoothing_days"):
        temperature_climatology(daily_table(), smoothing_days)
