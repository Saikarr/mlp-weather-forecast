import numpy as np
import pandas as pd
import pytest

from weather_mlp.daily import TEMPERATURE_TARGET
from weather_mlp.error_analysis import (
    largest_errors,
    temperature_by_change,
    temperature_by_group,
    temperature_errors,
    wind_by_group,
)

CITIES = ("Alpha", "Beta")


def index_of(start: str, days: int) -> pd.MultiIndex:
    dates = pd.date_range(start, periods=days)
    return pd.MultiIndex.from_product([CITIES, dates], names=["city", "date"])


def table(target: list[float], prediction: list[float]) -> pd.DataFrame:
    """Predictions for three days of two cities."""
    return pd.DataFrame(
        {"target": target, "prediction": prediction}, index=index_of("2017-01-10", 3)
    )


def city_of(frame: pd.DataFrame) -> np.ndarray:
    return frame.index.get_level_values("city").to_numpy()


@pytest.fixture
def errors() -> pd.DataFrame:
    # The last input days are 8, 9 and 10 January.
    daily = pd.DataFrame({TEMPERATURE_TARGET: 0.0}, index=index_of("2017-01-07", 6))
    daily.loc[("Alpha", pd.Timestamp("2017-01-08")), TEMPERATURE_TARGET] = 1.0
    daily.loc[("Beta", pd.Timestamp("2017-01-10")), TEMPERATURE_TARGET] = -4.0
    predictions = table(
        target=[2.0, 5.0, -3.0, 0.0, 1.0, 8.0],
        prediction=[2.5, 2.0, -1.0, 0.0, 2.0, -4.0],
    )
    return temperature_errors(predictions, daily)


def test_changes_are_counted_from_last_input_day(errors) -> None:
    assert errors["last_input"].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, -4.0]
    assert errors["change"].tolist() == [1.0, 5.0, -3.0, 0.0, 1.0, 12.0]
    assert errors["predicted_change"].tolist() == [1.5, 2.0, -1.0, 0.0, 2.0, 0.0]
    assert errors["error"].tolist() == [0.5, -3.0, 2.0, 0.0, 1.0, -12.0]


def test_metrics_of_groups_are_compared_with_persistence(errors) -> None:
    result = temperature_by_group(errors, city_of(errors))

    assert result["n"].tolist() == [3, 3]
    assert result["hit_rate"].tolist() == pytest.approx([2 / 3, 2 / 3])
    assert result["persistence_hit_rate"].tolist() == pytest.approx([1 / 3, 2 / 3])
    assert result["mean_change"].tolist() == pytest.approx([9 / 3, 13 / 3])


def test_similar_changes_are_grouped(errors) -> None:
    result = temperature_by_change(errors, edges=(-2, 2, 6))

    assert result["n"].tolist() == [1, 3, 1, 1]
    assert result["change"].tolist() == pytest.approx([-3.0, 2 / 3, 5.0, 12.0])
    assert result["predicted_change"].tolist() == pytest.approx([-1, 3.5 / 3, 2, 0])
    assert result["hit_rate"].tolist() == [1.0, 1.0, 0.0, 0.0]
    # Groups without any window are left out.
    assert len(temperature_by_change(errors, edges=(-2, 2, 6, 20))) == 4


def test_largest_errors_are_sorted_by_absolute_value(errors) -> None:
    result = largest_errors(errors, 2)

    assert result["error"].tolist() == [-12.0, -3.0]
    assert result.index[0] == ("Beta", pd.Timestamp("2017-01-12"))


def test_wind_shares_of_groups() -> None:
    predictions = table(
        target=[1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        prediction=[0.9, 0.3, 0.6, 0.1, 0.2, 0.3],
    )

    result = wind_by_group(predictions, city_of(predictions))

    assert result["observed_share"].tolist() == pytest.approx([2 / 3, 0.0])
    assert result["predicted_share"].tolist() == pytest.approx([0.6, 0.2])
    assert result.at["Alpha", "auc"] == 1.0
    # There is no strong wind in the second city, so its AUC is undefined.
    assert np.isnan(result.at["Beta", "auc"])
