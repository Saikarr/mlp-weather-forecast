"""Quality metrics for the temperature and strong wind predictions.

Temperatures are always given in degrees Celsius. Wind predictions are scores:
any numbers that grow with the predicted chance of strong wind.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

HIT_THRESHOLD_C = 2.0

SEASONS = ("winter", "spring", "summer", "autumn")


def _check_pair(target: np.ndarray, prediction: np.ndarray) -> tuple:
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if target.shape != prediction.shape or target.ndim != 1:
        raise ValueError(
            "Expected two vectors of equal length, "
            f"got shapes {target.shape} and {prediction.shape}"
        )
    if len(target) == 0:
        raise ValueError("Cannot compute metrics of an empty set")
    if not (np.isfinite(target).all() and np.isfinite(prediction).all()):
        raise ValueError("Targets and predictions must not contain missing values")
    return target, prediction


def _check_labels(labels: np.ndarray, scores: np.ndarray) -> tuple:
    labels, scores = _check_pair(labels, scores)
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("Labels must be 0 or 1")
    return labels == 1, scores


# ---------------------------------------------------------------- temperature


def temperature_metrics(target: np.ndarray, prediction: np.ndarray) -> dict:
    """Return the hit rate, MAE, RMSE and bias of temperature predictions.

    ``hit_rate`` is the share (0 - 1) of predictions with an absolute error of
    at most ``HIT_THRESHOLD_C``. ``bias`` is the mean of prediction minus target,
    so it is positive when the predictions are too warm.
    """
    target, prediction = _check_pair(target, prediction)
    error = prediction - target
    return {
        "hit_rate": float(np.mean(np.abs(error) <= HIT_THRESHOLD_C)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),
    }


# ---------------------------------------------------------------- strong wind


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Return the area under the ROC curve computed from ranks.

    This is the Mann-Whitney U statistic divided by the number of (positive,
    negative) pairs: the probability that a random positive example has a
    higher score than a random negative one, with ties counted as one half.
    The result is NaN when one of the classes is missing.
    """
    positive, scores = _check_labels(labels, scores)
    n_positive = int(positive.sum())
    n_negative = len(positive) - n_positive
    if n_positive == 0 or n_negative == 0:
        return float("nan")

    # Tied scores share the average of the ranks they occupy.
    _, group, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[group]
    u = ranks[positive].sum() - n_positive * (n_positive + 1) / 2
    return float(u / (n_positive * n_negative))


def roc_curve(
    labels: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return false positive rates, true positive rates and thresholds.

    Point ``i`` describes the classifier that predicts strong wind when the
    score is at least ``thresholds[i]``. The curve starts at (0, 0) with an
    infinite threshold and has one point per distinct score.
    """
    positive, scores = _check_labels(labels, scores)
    n_positive = positive.sum()
    n_negative = len(positive) - n_positive
    if n_positive == 0 or n_negative == 0:
        raise ValueError("The ROC curve needs examples of both classes")

    order = np.argsort(-scores, kind="stable")
    scores, positive = scores[order], positive[order]
    last_of_score = np.append(np.diff(scores) != 0, True)
    true_positives = np.cumsum(positive)[last_of_score]
    false_positives = np.cumsum(~positive)[last_of_score]
    return (
        np.concatenate([[0.0], false_positives / n_negative]),
        np.concatenate([[0.0], true_positives / n_positive]),
        np.concatenate([[np.inf], scores[last_of_score]]),
    )


def youden_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Return the threshold with the largest TPR - FPR difference."""
    false_positive_rate, true_positive_rate, thresholds = roc_curve(labels, scores)
    # The first point predicts no strong wind at all and is not a useful choice.
    best = np.argmax((true_positive_rate - false_positive_rate)[1:]) + 1
    return float(thresholds[best])


def wind_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float | None = None
) -> dict:
    """Return the AUC and, for a given threshold, the accuracy and F1 score.

    Strong wind is predicted when the score is at least ``threshold``. F1 is
    0 when there are no true positives.
    """
    metrics = {"auc": roc_auc(labels, scores)}
    if threshold is None:
        return metrics

    positive, scores = _check_labels(labels, scores)
    predicted = scores >= threshold
    true_positives = np.sum(predicted & positive)
    # 2 TP / (2 TP + FP + FN), the denominator counts both predicted and actual.
    denominator = predicted.sum() + positive.sum()
    metrics["accuracy"] = float(np.mean(predicted == positive))
    metrics["f1"] = float(2 * true_positives / denominator) if denominator else 0.0
    metrics["threshold"] = float(threshold)
    return metrics


def calibration_table(
    labels: np.ndarray, probabilities: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    """Compare predicted probabilities with observed shares of positive examples.

    The examples are divided into ``n_bins`` equal intervals of the probability.
    Every non-empty one gives a row with the number of examples ``n``, their mean
    ``predicted`` probability and ``observed`` share. They are equal for a
    perfectly calibrated model.
    """
    positive, probabilities = _check_labels(labels, probabilities)
    if probabilities.min() < 0 or probabilities.max() > 1:
        raise ValueError("Probabilities must be between 0 and 1")
    intervals = np.minimum((probabilities * n_bins).astype(int), n_bins - 1)
    examples = pd.DataFrame({"predicted": probabilities, "observed": positive})
    groups = examples.groupby(intervals)
    table = groups.mean()
    table.insert(0, "n", groups.size())
    return table.rename_axis("bin")


# ---------------------------------------------------------------- groups


def season_of(dates: pd.DatetimeIndex) -> np.ndarray:
    """Return the meteorological season (northern hemisphere) of every date."""
    return np.array(SEASONS)[dates.month.to_numpy() % 12 // 3]


def metrics_by_group(
    metric: Callable[[np.ndarray, np.ndarray], dict],
    groups: np.ndarray | pd.Index,
    target: np.ndarray,
    prediction: np.ndarray,
) -> pd.DataFrame:
    """Compute metrics separately for every group of examples.

    ``metric`` is a function such as :func:`temperature_metrics`. The result has
    one row per group, with the number of examples in the column ``n``.
    """
    target, prediction = _check_pair(target, prediction)
    rows = {}
    for name, rows_of_group in pd.Series(range(len(target))).groupby(np.array(groups)):
        index = rows_of_group.to_numpy()
        rows[name] = {"n": len(index), **metric(target[index], prediction[index])}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("group")
