# MLP Weather Forecast

Forecasting daily weather for 36 cities with a classic multilayer perceptron (MLP) trained with backpropagation.

Given hourly observations from three consecutive days, the model predicts the weather for the day after the next one. With five-day sliding windows `I I I X O`, the inputs come from the three `I` days, the `X` day is skipped and the prediction is made for the `O` day. Two targets are predicted:

- **Mean daily temperature** (regression). A prediction counts as a hit when the absolute error is at most 2 degrees C.
- **Strong wind** (binary classification). A day is positive when at least one hourly wind speed measurement is at least 6 m/s. Evaluated with ROC AUC.

The network is assembled from elementary `torch.nn.Linear` layers with a hand-written forward pass, without ready-made architectures, dropout or batch normalization.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.12 (installed automatically by uv if missing)

## Setup

```
uv sync
```

## Data

The dataset is not stored in the repository. Place it in the `data/` folder with the following layout:

```
data/
  city_attributes.csv
  train/
    humidity_train.csv
    pressure_train.csv
    temperature_train.csv
    weather_description_train.csv
    wind_direction_train.csv
    wind_speed_train.csv
  test/
    humidity_test.csv
    pressure_test.csv
    temperature_test.csv
    weather_description_test.csv
    wind_direction_test.csv
    wind_speed_test.csv
```

Each measurement file is semicolon-separated, with a `datetime` column (`dd.mm.yyyy HH:MM`) followed by one column per city.

## Development

Run before every push:

```
uv sync
uv run ruff check .
uv run ruff format .
uv run pytest
```

## Project structure

```
src/weather_mlp/   Python package
tests/             pytest test suite
notes/             project notes and plans
data/              dataset (not tracked)
```
