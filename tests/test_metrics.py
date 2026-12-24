import numpy as np
import pandas as pd
import pytest

from weather_mlp.metrics import (
    calibration_table,
    metrics_by_group,
    roc_auc,
    roc_curve,
    season_of,
    temperature_metrics,
    wind_metrics,
    youden_threshold,
)


def test_temperature_metrics_on_hand_computed_example() -> None:
    target = np.array([10.0, 10.0, 10.0, 10.0])
    prediction = np.array([11.0, 8.0, 13.0, 6.0])

    metrics = temperature_metrics(target, prediction)

    # Errors: 1, -2, 3, -4.
    assert metrics["hit_rate"] == 0.5
    assert metrics["mae"] == 2.5
    assert metrics["rmse"] == pytest.approx(np.sqrt(30 / 4))
    assert metrics["bias"] == -0.5


def test_hit_includes_error_equal_to_threshold() -> None:
    target = np.zeros(4)
    prediction = np.array([2.0, -2.0, 2.01, -2.01])

    assert temperature_metrics(target, prediction)["hit_rate"] == 0.5


def test_auc_on_hand_computed_example() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8])

    # Three of the four (positive, negative) pairs are ordered correctly.
    assert roc_auc(labels, scores) == 0.75


def test_auc_of_perfect_reversed_and_constant_scores() -> None:
    labels = np.array([0, 0, 1, 1, 1])

    assert roc_auc(labels, np.array([1, 2, 3, 4, 5])) == 1.0
    assert roc_auc(labels, np.array([5, 4, 3, 2, 1])) == 0.0
    assert roc_auc(labels, np.ones(5)) == 0.5


def test_auc_counts_ties_as_half() -> None:
    labels = np.array([1, 0, 1, 0])
    scores = np.array([2.0, 2.0, 3.0, 1.0])

    # Pairs: 2 vs 2 (tie), 2 vs 1, 3 vs 2 and 3 vs 1 (correct) = 3.5 of 4.
    assert roc_auc(labels, scores) == 0.875


def test_auc_equals_pairwise_definition_and_curve_area() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=300)
    scores = np.round(rng.normal(size=300) + labels, 1)

    difference = scores[labels == 1][:, None] - scores[labels == 0][None, :]
    pairwise = np.mean((difference > 0) + 0.5 * (difference == 0))
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)

    assert roc_auc(labels, scores) == pytest.approx(pairwise)
    area = np.trapezoid(true_positive_rate, false_positive_rate)
    assert area == pytest.approx(pairwise)


def test_auc_does_not_depend_on_monotonic_transformation() -> None:
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, size=200)
    logits = rng.normal(size=200) + labels

    probabilities = 1 / (1 + np.exp(-logits))
    assert roc_auc(labels, logits) == roc_auc(labels, probabilities)


def test_auc_is_undefined_for_single_class() -> None:
    assert np.isnan(roc_auc(np.ones(3), np.arange(3)))


def test_roc_curve_on_hand_computed_example() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8])

    false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, scores)

    assert list(false_positive_rate) == [0.0, 0.0, 0.5, 0.5, 1.0]
    assert list(true_positive_rate) == [0.0, 0.5, 0.5, 1.0, 1.0]
    assert list(thresholds) == [np.inf, 0.8, 0.4, 0.35, 0.1]


def test_roc_curve_has_one_point_per_distinct_score() -> None:
    labels = np.array([1, 0, 1, 0])

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, np.ones(4))

    assert list(false_positive_rate) == [0.0, 1.0]
    assert list(true_positive_rate) == [0.0, 1.0]


def test_youden_threshold_separates_classes() -> None:
    labels = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.9])

    assert youden_threshold(labels, scores) == 0.7


def test_wind_metrics_at_threshold() -> None:
    labels = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.6, 0.2, 0.8, 0.1, 0.0])

    metrics = wind_metrics(labels, scores, threshold=0.6)

    # TP = 2, FN = 1, FP = 1, TN = 2.
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert metrics["f1"] == pytest.approx(4 / 6)
    assert metrics["threshold"] == 0.6
    assert set(wind_metrics(labels, scores)) == {"auc"}


def test_f1_without_positive_examples_is_zero() -> None:
    metrics = wind_metrics(np.zeros(3), np.zeros(3), threshold=0.5)

    assert metrics["f1"] == 0.0
    assert metrics["accuracy"] == 1.0


def test_calibration_compares_probabilities_with_shares() -> None:
    probabilities = np.array([0.0, 0.1, 0.62, 0.7, 0.74, 1.0])
    labels = np.array([0, 1, 1, 0, 1, 1])

    table = calibration_table(labels, probabilities, n_bins=4)

    # No example has a probability between 0.25 and 0.5.
    assert table.index.tolist() == [0, 2, 3]
    assert table["n"].tolist() == [2, 3, 1]
    assert table["predicted"].tolist() == pytest.approx([0.05, 2.06 / 3, 1.0])
    assert table["observed"].tolist() == pytest.approx([0.5, 2 / 3, 1.0])
    with pytest.raises(ValueError, match="between 0 and 1"):
        calibration_table(labels, 2 * probabilities)


def test_season_of_dates() -> None:
    dates = pd.DatetimeIndex(["2015-12-01", "2016-02-29", "2016-03-01", "2016-06-30"])

    assert list(season_of(dates)) == ["winter", "winter", "spring", "summer"]
    assert season_of(pd.DatetimeIndex(["2016-11-30"])).item() == "autumn"


def test_metrics_by_group() -> None:
    groups = np.array(["b", "a", "b", "a"])
    target = np.zeros(4)
    prediction = np.array([1.0, 5.0, 3.0, 5.0])

    table = metrics_by_group(temperature_metrics, groups, target, prediction)

    assert list(table.index) == ["a", "b"]
    assert list(table["n"]) == [2, 2]
    assert list(table["hit_rate"]) == [0.0, 0.5]
    assert list(table["mae"]) == [5.0, 2.0]


@pytest.mark.parametrize(
    ("target", "prediction", "message"),
    [
        (np.zeros(3), np.zeros((3, 1)), "equal length"),
        (np.zeros(3), np.zeros(4), "equal length"),
        (np.zeros(0), np.zeros(0), "empty"),
        (np.zeros(2), np.array([0.0, np.nan]), "missing values"),
    ],
)
def test_invalid_input_is_rejected(target, prediction, message) -> None:
    with pytest.raises(ValueError, match=message):
        temperature_metrics(target, prediction)
    with pytest.raises(ValueError, match=message):
        roc_auc(target, prediction)


def test_labels_other_than_zero_and_one_are_rejected() -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        roc_auc(np.array([0, 2]), np.array([0.1, 0.2]))
