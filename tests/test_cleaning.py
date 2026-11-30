import numpy as np
import pandas as pd

from weather_mlp.cleaning import (
    clean_hourly,
    frozen_mask,
    mask_frozen_records,
    mask_out_of_range,
    mask_temperature_spikes,
    mask_wind_spikes,
)


def hourly_frame(values: dict[str, list], start: str = "2015-01-01") -> pd.DataFrame:
    length = len(next(iter(values.values())))
    index = pd.date_range(start, periods=length, freq="h", name="datetime")
    frame = pd.DataFrame(values, index=index)
    frame.columns.name = "city"
    return frame


def test_mask_out_of_range_replaces_values_outside_ranges() -> None:
    hourly = {
        "pressure": hourly_frame({"Alpha": [800.0, 1013.0, 1100.0]}),
        "weather_description": hourly_frame({"Alpha": ["a", "b", "c"]}),
    }

    masked = mask_out_of_range(hourly, {"pressure": (950.0, 1060.0)})

    assert masked["pressure"]["Alpha"].isna().tolist() == [True, False, True]
    assert masked["weather_description"].equals(hourly["weather_description"])


def test_mask_out_of_range_bounds_are_inclusive() -> None:
    hourly = {"pressure": hourly_frame({"Alpha": [950.0, 1060.0]})}

    masked = mask_out_of_range(hourly, {"pressure": (950.0, 1060.0)})

    assert masked["pressure"]["Alpha"].notna().all()


def test_frozen_mask_marks_only_long_runs_per_city() -> None:
    frame = hourly_frame(
        {
            "Alpha": [1.0, 2.0, 2.0, 2.0, 3.0, 4.0],
            "Beta": [5.0, 5.0, 5.0, 5.0, 6.0, 7.0],
        }
    )

    mask = frozen_mask(frame, min_hours=4)

    assert mask["Alpha"].tolist() == [False] * 6
    assert mask["Beta"].tolist() == [True, True, True, True, False, False]


def test_frozen_mask_ignores_missing_runs() -> None:
    frame = hourly_frame({"Alpha": [np.nan] * 6 + [1.0]})

    assert not frozen_mask(frame, min_hours=3).any().any()


def test_mask_frozen_records_masks_all_variables_of_the_city() -> None:
    hourly = {
        "temperature": hourly_frame(
            {"Alpha": [1.0, 1.0, 1.0, 2.0], "Beta": [1.0, 2.0, 3.0, 4.0]}
        ),
        "humidity": hourly_frame(
            {"Alpha": [50.0, 50.0, 50.0, 60.0], "Beta": [50.0, 50.0, 50.0, 60.0]}
        ),
    }

    masked = mask_frozen_records(hourly, min_hours=3)

    assert masked["temperature"]["Alpha"].isna().tolist() == [True, True, True, False]
    assert masked["humidity"]["Alpha"].isna().tolist() == [True, True, True, False]
    assert masked["humidity"]["Beta"].notna().all()


def test_mask_wind_spikes_removes_isolated_peaks_only() -> None:
    wind = hourly_frame({"Alpha": [2.0, 41.0, 1.0, 15.0, 20.0, 18.0, 30.0]})

    masked = mask_wind_spikes(wind, threshold=10.0)

    assert masked["Alpha"].isna().tolist() == [
        False,
        True,
        False,
        False,
        False,
        False,
        False,
    ]


def test_mask_wind_spikes_keeps_hours_with_missing_neighbour() -> None:
    wind = hourly_frame({"Alpha": [np.nan, 30.0, 1.0]})

    assert mask_wind_spikes(wind)["Alpha"].notna().sum() == 2


def test_mask_temperature_spikes_requires_agreeing_neighbours() -> None:
    temperature = hourly_frame(
        {"Alpha": [10.0, 25.0, 11.0, 0.0, 25.0, 40.0]},
    )

    masked = mask_temperature_spikes(temperature, threshold=10.0, tolerance=5.0)

    assert masked["Alpha"].isna().tolist() == [False, True, False, False, False, False]


def test_clean_hourly_applies_all_rules() -> None:
    hourly = {
        "temperature": hourly_frame(
            {"Alpha": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 7.0, 8.0]}
        ),
        "pressure": hourly_frame({"Alpha": [1010.0] * 6 + [800.0, 1010.0]}),
        "wind_speed": hourly_frame({"Alpha": [1.0] * 6 + [2.0, 3.0]}),
    }

    cleaned = clean_hourly(hourly)

    assert cleaned["temperature"]["Alpha"].isna().tolist() == [True] * 6 + [False] * 2
    assert cleaned["pressure"]["Alpha"].isna().tolist() == [True] * 7 + [False]
    assert cleaned["wind_speed"]["Alpha"].isna().tolist() == [True] * 6 + [False] * 2
