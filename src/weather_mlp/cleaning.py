"""Cleaning rules for the raw hourly observations.

All rules replace suspicious values with NaN and never fill gaps. They operate
on the hourly tables returned by ``weather_mlp.io.load_split`` (temperature in
degrees Celsius) and are applied per city, along the time axis.
"""

import pandas as pd

# Inclusive plausible ranges. Temperature is in degrees Celsius. The pressure
# range removes station-level readings at high-altitude cities and stuck
# values around 1090 - 1100 hPa, while keeping deep lows of coastal storms.
VALID_RANGES = {
    "temperature": (-90.0, 60.0),
    "humidity": (0.0, 100.0),
    "pressure": (950.0, 1060.0),
    "wind_speed": (0.0, 60.0),
    "wind_direction": (0.0, 360.0),
}

# A temperature repeated exactly for this many consecutive hours marks a gap
# that was filled by copying the last record.
FROZEN_MIN_HOURS = 6

# A wind speed exceeding both neighbouring hours by at least this many m/s.
WIND_SPIKE_MS = 10.0

# A temperature differing from both neighbours by more than this many degrees,
# while the neighbours agree with each other within the tolerance below.
TEMPERATURE_SPIKE_C = 10.0
TEMPERATURE_SPIKE_NEIGHBOUR_TOLERANCE_C = 5.0


def mask_out_of_range(
    hourly: dict[str, pd.DataFrame],
    ranges: dict[str, tuple[float, float]] = VALID_RANGES,
) -> dict[str, pd.DataFrame]:
    """Replace values outside the inclusive ``ranges`` with NaN.

    Variables without a range are returned unchanged.
    """
    masked = {}
    for variable, frame in hourly.items():
        if variable in ranges:
            low, high = ranges[variable]
            frame = frame.where((frame >= low) & (frame <= high))
        masked[variable] = frame
    return masked


def frozen_mask(frame: pd.DataFrame, min_hours: int = FROZEN_MIN_HOURS) -> pd.DataFrame:
    """Mark hours belonging to runs of at least ``min_hours`` identical values."""
    run_id = frame.ne(frame.shift()).cumsum()
    mask = pd.DataFrame(False, index=frame.index, columns=frame.columns)
    for city in frame.columns:
        run_length = frame[city].groupby(run_id[city]).transform("size")
        mask[city] = (run_length >= min_hours) & frame[city].notna()
    return mask


def mask_frozen_records(
    hourly: dict[str, pd.DataFrame], min_hours: int = FROZEN_MIN_HOURS
) -> dict[str, pd.DataFrame]:
    """Set all variables to NaN in hours where the temperature is frozen.

    Temperature is reported with sub-degree precision, so an identical value
    over ``min_hours`` consecutive hours indicates a copied record. In such
    hours the other variables of the same city are copied as well, so they are
    masked together with the temperature.
    """
    mask = frozen_mask(hourly["temperature"], min_hours)
    return {variable: frame.mask(mask) for variable, frame in hourly.items()}


def _neighbours(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return frame.shift(1), frame.shift(-1)


def mask_wind_spikes(
    wind_speed: pd.DataFrame, threshold: float = WIND_SPIKE_MS
) -> pd.DataFrame:
    """Set isolated one-hour wind speed spikes to NaN.

    An hour is a spike when it exceeds both the previous and the next hour by
    at least ``threshold``. Hours with a missing neighbour are kept.
    """
    previous, following = _neighbours(wind_speed)
    spike = (wind_speed - previous >= threshold) & (wind_speed - following >= threshold)
    return wind_speed.mask(spike)


def mask_temperature_spikes(
    temperature: pd.DataFrame,
    threshold: float = TEMPERATURE_SPIKE_C,
    tolerance: float = TEMPERATURE_SPIKE_NEIGHBOUR_TOLERANCE_C,
) -> pd.DataFrame:
    """Set isolated one-hour temperature spikes to NaN.

    An hour is a spike when it differs from both neighbours by more than
    ``threshold`` while the neighbours differ from each other by less than
    ``tolerance``. Hours with a missing neighbour are kept.
    """
    previous, following = _neighbours(temperature)
    spike = (
        ((temperature - previous).abs() > threshold)
        & ((temperature - following).abs() > threshold)
        & ((previous - following).abs() < tolerance)
    )
    return temperature.mask(spike)


def clean_hourly(hourly: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Apply all cleaning rules.

    Order: frozen records, out-of-range values, wind speed spikes and
    temperature spikes. ``hourly`` must contain ``temperature``; spike rules
    are applied only to the variables that are present.
    """
    cleaned = mask_frozen_records(hourly)
    cleaned = mask_out_of_range(cleaned)
    if "wind_speed" in cleaned:
        cleaned["wind_speed"] = mask_wind_spikes(cleaned["wind_speed"])
    cleaned["temperature"] = mask_temperature_spikes(cleaned["temperature"])
    return cleaned
