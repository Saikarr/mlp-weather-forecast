"""Where and why the predictions of a model are wrong.

The functions take the stored predictions of one output and return tables. The
difficulty of the temperature task is measured with the change of temperature
between the last input day and day ``O``. Its mean absolute value is also the
MAE of persistence, the forecast without any change.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from weather_mlp.baselines import predict_temperature_persistence
from weather_mlp.metrics import (
    HIT_THRESHOLD_C,
    metrics_by_group,
    temperature_metrics,
    wind_metrics,
)


def temperature_errors(predictions: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Describe the error and the change of temperature of every window.

    ``error`` is prediction minus target. ``change`` and ``predicted_change``
    are counted from ``last_input``, the temperature of the last input day.
    """
    last_input = predict_temperature_persistence(daily, predictions.index)
    return pd.DataFrame(
        {
            "last_input": last_input,
            "target": predictions["target"],
            "prediction": predictions["prediction"],
            "error": predictions["prediction"] - predictions["target"],
            "change": predictions["target"] - last_input,
            "predicted_change": predictions["prediction"] - last_input,
        },
        index=predictions.index,
    )


def temperature_by_group(errors: pd.DataFrame, groups: np.ndarray) -> pd.DataFrame:
    """Return the temperature metrics and the difficulty of every group.

    ``mean_change`` is the mean absolute change of temperature and
    ``persistence_hit_rate`` the share of days with a change that is small
    enough for persistence to be a hit.
    """
    table = metrics_by_group(
        temperature_metrics, groups, errors["target"], errors["prediction"]
    )
    persistence = metrics_by_group(
        temperature_metrics, groups, errors["target"], errors["last_input"]
    )
    table["mean_change"] = persistence["mae"]
    table["persistence_hit_rate"] = persistence["hit_rate"]
    return table


def wind_by_group(predictions: pd.DataFrame, groups: np.ndarray) -> pd.DataFrame:
    """Return the AUC, the strong wind share and the mean predicted probability."""
    target, prediction = predictions["target"], predictions["prediction"]
    table = metrics_by_group(wind_metrics, groups, target, prediction)
    means = predictions[["target", "prediction"]].groupby(np.asarray(groups)).mean()
    table["observed_share"] = means["target"]
    table["predicted_share"] = means["prediction"]
    return table


def temperature_by_change(errors: pd.DataFrame, edges: Sequence[float]) -> pd.DataFrame:
    """Describe the predictions for days with a similar change of temperature.

    ``edges`` separate the groups. Smaller and larger changes form two more.
    """
    bins = pd.cut(errors["change"], [-np.inf, *edges, np.inf])
    hit = (errors["error"].abs() <= HIT_THRESHOLD_C).rename("hit_rate")
    columns = ["change", "predicted_change"]
    groups = pd.concat([errors[columns], hit], axis=1).groupby(bins, observed=True)
    table = groups.mean()
    table.insert(0, "n", groups.size())
    return table.rename_axis("group")


def largest_errors(errors: pd.DataFrame, n: int) -> pd.DataFrame:
    """Return ``n`` windows with the largest absolute errors, the worst first."""
    order = errors["error"].abs().sort_values(ascending=False, kind="stable")
    return errors.loc[order.index[:n]]
