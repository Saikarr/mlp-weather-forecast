"""Exploratory data analysis of the weather dataset.

Produces figures and CSV tables describing data quality, the effect of the
cleaning rules, target distributions, the number of available ``I I I X O``
windows and the quality of simple reference predictors.

Usage:
    uv run python scripts/eda.py [--data-dir data] [--out-dir docs/outline]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from weather_mlp.cleaning import (  # noqa: E402
    frozen_mask,
    mask_frozen_records,
    mask_out_of_range,
    mask_temperature_spikes,
    mask_wind_spikes,
)
from weather_mlp.daily import (  # noqa: E402
    DEFAULT_MIN_HOURS,
    TEMPERATURE_TARGET,
    WIND_TARGET,
    daily_features,
)
from weather_mlp.io import NUMERIC_VARIABLES, load_split  # noqa: E402

SPLITS = {
    "train": ("2012-10-01", "2015-11-30"),
    "val": ("2015-12-01", "2016-11-30"),
    "test": ("2016-12-01", "2017-11-30"),
}
SPLIT_COLORS = {"train": "#2a6fdb", "val": "#e08a1e", "test": "#2c9c5a"}
HIT_THRESHOLD_C = 2.0
INPUT_OFFSETS = (4, 3, 2)  # days before O used as inputs; O - 1 is the X day
CLIMATOLOGY_SMOOTHING_DAYS = 31


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/outline"))
    parser.add_argument("--format", default="pdf", choices=["pdf", "png"])
    return parser.parse_args()


# ---------------------------------------------------------------- loading


def load_hourly(data_dir: Path) -> dict[str, dict[str, pd.DataFrame]]:
    """Load raw hourly tables; train and test files are concatenated in time."""
    parts = [load_split(data_dir, s, NUMERIC_VARIABLES) for s in ("train", "test")]
    return {v: pd.concat([p[v] for p in parts]).sort_index() for v in NUMERIC_VARIABLES}


def cleaning_steps(raw: dict[str, pd.DataFrame]) -> list[tuple[str, dict]]:
    """Apply the cleaning rules one by one and keep every intermediate state."""
    steps = [("raw", raw)]
    current = mask_frozen_records(raw)
    steps.append(("frozen records", current))
    current = mask_out_of_range(current)
    steps.append(("out of range", current))
    current = dict(current)
    current["wind_speed"] = mask_wind_spikes(current["wind_speed"])
    steps.append(("wind spikes", current))
    current = dict(current)
    current["temperature"] = mask_temperature_spikes(current["temperature"])
    steps.append(("temperature spikes", current))
    return steps


def split_of(dates: pd.Index) -> pd.Series:
    """Split name of every date, an empty string outside all splits."""
    labels = pd.Series("", index=dates, dtype="object")
    for name, (start, end) in SPLITS.items():
        labels[(dates >= start) & (dates <= end)] = name
    return labels


def in_split(index: pd.Index, name: str) -> np.ndarray:
    start, end = SPLITS[name]
    return (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))


# ---------------------------------------------------------------- tables


def cleaning_summary(steps: list[tuple[str, dict]]) -> pd.DataFrame:
    """Number of hourly values removed by every rule, per variable and split."""
    rows = []
    for (_, before), (rule, after) in zip(steps[:-1], steps[1:], strict=True):
        for variable in NUMERIC_VARIABLES:
            removed = after[variable].isna() & before[variable].notna()
            for split in SPLITS:
                mask = in_split(removed.index, split)
                rows.append(
                    {
                        "rule": rule,
                        "variable": variable,
                        "split": split,
                        "removed_hours": int(removed[mask].sum().sum()),
                        "share_pct": 100 * removed[mask].to_numpy().mean(),
                    }
                )
    return pd.DataFrame(rows)


def window_table(daily: pd.DataFrame) -> pd.DataFrame:
    """Valid ``I I I X O`` windows indexed by (city, O date).

    A window is valid when all features of the three input days and both
    targets of day O are present, and all five days lie in the same split.
    """
    valid_inputs = daily.notna().all(axis=1).unstack("city")
    valid_targets = daily[[TEMPERATURE_TARGET, WIND_TARGET]].notna().all(axis=1)
    valid_targets = valid_targets.unstack("city")
    days = pd.date_range(valid_inputs.index.min(), valid_inputs.index.max())
    valid_inputs = valid_inputs.reindex(days, fill_value=False)
    valid_targets = valid_targets.reindex(days, fill_value=False)

    ok = valid_targets.copy()
    for offset in INPUT_OFFSETS:
        ok &= valid_inputs.shift(offset, fill_value=False)

    first_day = pd.Series(days - pd.Timedelta(days=max(INPUT_OFFSETS)), index=days)
    same_split = split_of(days).to_numpy() == split_of(pd.Index(first_day)).to_numpy()
    ok &= pd.DataFrame(
        np.repeat(same_split[:, None], ok.shape[1], axis=1),
        index=days,
        columns=ok.columns,
    )
    windows = ok.stack()
    windows = windows[windows].index.set_names(["date", "city"])
    windows = windows.swaplevel().sort_values()
    result = pd.DataFrame(index=windows)
    result["split"] = split_of(windows.get_level_values("date")).to_numpy()
    return result


def lagged(daily: pd.DataFrame, column: str, windows: pd.DataFrame, lag: int):
    series = daily[column]
    keys = pd.MultiIndex.from_arrays(
        [
            windows.index.get_level_values("city"),
            windows.index.get_level_values("date") - pd.Timedelta(days=lag),
        ]
    )
    return series.reindex(keys).to_numpy()


def climatology_temperature(daily: pd.DataFrame) -> pd.DataFrame:
    """Smoothed mean temperature per (city, day of year) on the train split."""
    train = daily[in_split(daily.index.get_level_values("date"), "train")]
    frame = train[TEMPERATURE_TARGET].reset_index()
    frame["doy"] = frame["date"].dt.day_of_year.clip(upper=365)
    table = frame.pivot_table(index="doy", columns="city", values=TEMPERATURE_TARGET)
    table = table.reindex(range(1, 366))
    half = CLIMATOLOGY_SMOOTHING_DAYS // 2
    padded = pd.concat([table.iloc[-half:], table, table.iloc[:half]])
    smooth = padded.rolling(CLIMATOLOGY_SMOOTHING_DAYS, center=True, min_periods=1)
    return smooth.mean().iloc[half:-half]


def climatology_wind(daily: pd.DataFrame) -> pd.DataFrame:
    """Frequency of strong wind per (city, month) on the train split."""
    train = daily[in_split(daily.index.get_level_values("date"), "train")]
    frame = train[WIND_TARGET].reset_index()
    frame["month"] = frame["date"].dt.month
    return frame.pivot_table(index="month", columns="city", values=WIND_TARGET)


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC as the normalised Mann-Whitney U statistic (ties averaged)."""
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    positive = labels == 1
    n_pos, n_neg = positive.sum(), (~positive).sum()
    return (ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def reference_predictors(daily: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Quality of persistence and climatology predictors on val and test."""
    temp_clim = climatology_temperature(daily)
    wind_clim = climatology_wind(daily)
    cities = windows.index.get_level_values("city")
    dates = windows.index.get_level_values("date")

    y_temp = lagged(daily, TEMPERATURE_TARGET, windows, 0)
    y_wind = lagged(daily, WIND_TARGET, windows, 0)
    predictions = {
        "temp persistence (last I day)": lagged(
            daily, TEMPERATURE_TARGET, windows, min(INPUT_OFFSETS)
        ),
        "temp climatology": np.array(
            [
                temp_clim.at[min(d.day_of_year, 365), c]
                for c, d in zip(cities, dates, strict=True)
            ]
        ),
        "wind persistence (max speed in I days)": np.nanmax(
            np.stack(
                [lagged(daily, "wind_speed_max", windows, k) for k in INPUT_OFFSETS]
            ),
            axis=0,
        ),
        "wind climatology": np.array(
            [wind_clim.at[d.month, c] for c, d in zip(cities, dates, strict=True)]
        ),
    }

    rows = []
    for split in ("val", "test"):
        mask = (windows["split"] == split).to_numpy()
        for name, prediction in predictions.items():
            row = {"split": split, "predictor": name, "n": int(mask.sum())}
            if name.startswith("temp"):
                error = np.abs(prediction[mask] - y_temp[mask])
                row["hit_rate_pct"] = 100 * np.mean(error <= HIT_THRESHOLD_C)
                row["mae"] = error.mean()
            else:
                row["auc"] = roc_auc(y_wind[mask], prediction[mask])
            rows.append(row)
    return pd.DataFrame(rows)


def autocorrelation(daily: pd.DataFrame, max_lag: int = 7) -> pd.DataFrame:
    """Mean over cities of the autocorrelation of daily series (train split)."""
    train = daily[in_split(daily.index.get_level_values("date"), "train")]
    temp = train[TEMPERATURE_TARGET].unstack("city")
    temp = temp.reindex(pd.date_range(temp.index.min(), temp.index.max()))
    clim = climatology_temperature(daily)
    doy = np.minimum(temp.index.day_of_year, 365)
    anomaly = temp - clim.loc[doy].set_axis(temp.index)
    wind = train[WIND_TARGET].unstack("city").reindex(temp.index)

    def mean_autocorr(frame: pd.DataFrame, lag: int) -> float:
        return float(np.mean([frame[city].autocorr(lag) for city in frame.columns]))

    rows = []
    for lag in range(1, max_lag + 1):
        rows.append(
            {
                "lag_days": lag,
                "temperature": mean_autocorr(temp, lag),
                "temperature_anomaly": mean_autocorr(anomaly, lag),
                "strong_wind": mean_autocorr(wind, lag),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    # No creation date, so that rerunning the script gives identical PDF files.
    metadata = {"CreationDate": None} if path.suffix == ".pdf" else None
    fig.savefig(path, metadata=metadata)
    plt.close(fig)


def plot_pressure(raw: pd.DataFrame, path: Path) -> None:
    cities = ["Denver", "Albuquerque", "Vancouver"]
    fig, axes = plt.subplots(len(cities), 1, figsize=(9, 6), sharex=True)
    for ax, city in zip(axes, cities, strict=True):
        ax.plot(raw.index, raw[city], lw=0.4, color="#444444")
        ax.axhspan(950, 1060, color="#2c9c5a", alpha=0.12, label="valid range")
        ax.set_ylabel("hPa")
        ax.set_title(city, fontsize=10)
    axes[0].legend(loc="lower left", fontsize=8)
    save(fig, path)


def plot_frozen_example(raw: pd.DataFrame, path: Path) -> None:
    city, start, end = "Portland", "2012-11-15", "2012-11-18 23:00"
    series = raw.loc[start:end, city]
    frozen = frozen_mask(raw[[city]]).loc[start:end, city]
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(series.index, series, marker=".", lw=1, color="#444444")
    ax.scatter(
        series.index[frozen],
        series[frozen],
        color="#d1453b",
        zorder=3,
        s=14,
        label="frozen record",
    )
    ax.set_ylabel("temperature [C]")
    ax.set_title(f"{city}, hourly temperature", fontsize=10)
    ax.legend(fontsize=8)
    save(fig, path)


def plot_invalid_days_over_time(daily: pd.DataFrame, path: Path) -> None:
    invalid = daily[TEMPERATURE_TARGET].isna().unstack("city")
    monthly = 100 * invalid.groupby(invalid.index.to_period("M")).mean().mean(axis=1)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.bar(monthly.index.to_timestamp(), monthly.to_numpy(), width=25, color="#444")
    for name, (start, _) in SPLITS.items():
        ax.axvline(pd.Timestamp(start), color=SPLIT_COLORS[name], ls="--", lw=1)
        ax.text(pd.Timestamp(start), ax.get_ylim()[1] * 0.9, f" {name}", fontsize=8)
    ax.set_ylabel("invalid days [%]")
    ax.set_title("Share of days without a valid mean temperature", fontsize=10)
    save(fig, path)


def plot_invalid_days_by_city(daily: pd.DataFrame, path: Path) -> None:
    invalid = daily[TEMPERATURE_TARGET].isna()
    split = split_of(invalid.index.get_level_values("date")).to_numpy()
    cities = invalid.index.get_level_values("city")
    table = 100 * invalid.groupby([cities, split]).mean()
    table = table.unstack()[list(SPLITS)]
    fig, ax = plt.subplots(figsize=(10, 4))
    table.plot.bar(ax=ax, color=[SPLIT_COLORS[s] for s in SPLITS], width=0.8)
    ax.set_ylabel("invalid days [%]")
    ax.set_xlabel("")
    save(fig, path)


def plot_temperature(daily: pd.DataFrame, path: Path) -> None:
    temp = daily[TEMPERATURE_TARGET]
    dates = temp.index.get_level_values("date")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.5))
    for name in SPLITS:
        values = temp[in_split(dates, name)].dropna()
        left.hist(
            values,
            bins=60,
            density=True,
            histtype="step",
            lw=1.2,
            color=SPLIT_COLORS[name],
            label=name,
        )
    left.set_xlabel("daily mean temperature [C]")
    left.set_ylabel("density")
    left.legend(fontsize=8)

    monthly = temp.groupby([temp.index.get_level_values("city"), dates.month]).mean()
    for _, series in monthly.groupby(level=0):
        right.plot(range(1, 13), series.to_numpy(), lw=0.8, color="#777777", alpha=0.7)
    right.set_xticks(range(1, 13))
    right.set_xlabel("month")
    right.set_ylabel("mean temperature [C]")
    right.set_title("Seasonal cycle per city", fontsize=10)
    save(fig, path)


def plot_strong_wind(daily: pd.DataFrame, path: Path) -> None:
    wind = daily[WIND_TARGET]
    dates = wind.index.get_level_values("date")
    split = split_of(dates).to_numpy()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.5))

    by_city = 100 * wind.groupby([wind.index.get_level_values("city"), split]).mean()
    by_city = by_city.unstack()[list(SPLITS)]
    by_city.plot.bar(ax=top, color=[SPLIT_COLORS[s] for s in SPLITS], width=0.8)
    top.set_ylabel("strong wind days [%]")
    top.set_xlabel("")

    by_month = 100 * wind.groupby([split, dates.month]).mean()
    for name in SPLITS:
        bottom.plot(
            by_month[name].index,
            by_month[name].to_numpy(),
            marker="o",
            color=SPLIT_COLORS[name],
            label=name,
        )
    bottom.set_xticks(range(1, 13))
    bottom.set_xlabel("month")
    bottom.set_ylabel("strong wind days [%]")
    bottom.legend(fontsize=8)
    save(fig, path)


def plot_autocorrelation(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for column in ("temperature", "temperature_anomaly", "strong_wind"):
        ax.plot(table["lag_days"], table[column], marker="o", label=column)
    ax.axvline(min(INPUT_OFFSETS), color="#999999", ls=":", lw=1)
    ax.set_xlabel("lag [days]")
    ax.set_ylabel("autocorrelation")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    save(fig, path)


# ---------------------------------------------------------------- main


def main() -> None:
    args = parse_args()
    figures = args.out_dir / "figures"
    tables = args.out_dir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    ext = args.format

    raw = load_hourly(args.data_dir)
    steps = cleaning_steps(raw)
    cleaned = steps[-1][1]
    daily = daily_features(cleaned, min_hours=DEFAULT_MIN_HOURS)
    daily = daily[split_of(daily.index.get_level_values("date")).ne("").to_numpy()]

    summary = cleaning_summary(steps)
    summary.to_csv(tables / "cleaning_summary.csv", index=False)

    hours = cleaned["temperature"].groupby(cleaned["temperature"].index.normalize())
    hours = hours.count().stack().value_counts().sort_index()
    hours.rename_axis("valid_hours").rename("days").to_csv(tables / "hours_per_day.csv")

    windows = window_table(daily)
    counts = windows["split"].value_counts().reindex(list(SPLITS))
    counts.rename_axis("split").rename("windows").to_csv(tables / "windows.csv")

    targets = (
        windows.assign(
            strong_wind=lagged(daily, WIND_TARGET, windows, 0),
        )
        .groupby("split")["strong_wind"]
        .mean()
    )
    targets.rename("strong_wind_share").to_csv(tables / "target_balance.csv")

    reference = reference_predictors(daily, windows)
    reference.to_csv(tables / "reference_predictors.csv", index=False)

    acf = autocorrelation(daily)
    acf.to_csv(tables / "autocorrelation.csv", index=False)

    plot_pressure(raw["pressure"], figures / f"pressure_raw.{ext}")
    plot_frozen_example(raw["temperature"], figures / f"frozen_record_example.{ext}")
    plot_invalid_days_over_time(daily, figures / f"invalid_days_over_time.{ext}")
    plot_invalid_days_by_city(daily, figures / f"invalid_days_by_city.{ext}")
    plot_temperature(daily, figures / f"temperature.{ext}")
    plot_strong_wind(daily, figures / f"strong_wind.{ext}")
    plot_autocorrelation(acf, figures / f"autocorrelation.{ext}")

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        removed = summary.pivot_table(
            index=["rule", "variable"], columns="split", values="removed_hours"
        )
        print("Removed hourly values per rule:\n", removed[list(SPLITS)], "\n")
        print("Valid temperature hours per day:\n", hours.to_dict(), "\n")
        print("Windows per split:\n", counts.to_dict(), "\n")
        print("Strong wind share in windows:\n", targets.round(3).to_dict(), "\n")
        print("Reference predictors:\n", reference.round(3), "\n")
        print("Autocorrelation:\n", acf.round(3))


if __name__ == "__main__":
    main()
