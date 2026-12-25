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

## Data preparation

Timestamps in the dataset are in UTC and a day is the UTC calendar date. Before daily aggregation the hourly data is cleaned (`weather_mlp.cleaning`); suspicious values are only marked as missing, never filled:

- frozen records: all variables of a city are dropped in hours where the temperature stays exactly the same for at least 6 consecutive hours,
- pressure outside 950 - 1060 hPa,
- isolated one-hour wind speed spikes (at least 10 m/s above both neighbouring hours),
- isolated one-hour temperature spikes (more than 10 degrees C from both neighbours that agree with each other).

A daily value is computed only when the variable has at least 18 valid hourly observations on that day.

## Windows and features

The data is split by date, and a window belongs to a split only when all of its five days do, so the splits share no days:

| Split | First day | Last day | Windows |
| --- | --- | --- | --- |
| train | 2012-10-01 | 2015-11-30 | 37,237 |
| validation | 2015-12-01 | 2016-11-30 | 12,498 |
| test | 2016-12-01 | 2017-11-30 | 12,479 |

`weather_mlp.windows` finds the valid windows and `weather_mlp.features` encodes them. The encoding is selected with `FeatureConfig`:

| Option | Values |
| --- | --- |
| `variables` | any subset of the 9 daily features |
| `aggregation` | `flatten`, `mean_trend`, `mean`, `blocks` |
| `normalization` | `none`, `minmax`, `standard`, `standard_per_city` |
| `city_encoding` | `none`, `one_hot`, `coordinates` |
| `temperature_target` | `standard`, `delta`, `standard_per_city` |

The day of year of the target day is always added as sine and cosine. All statistics are fitted on the training windows only.

```python
from pathlib import Path

from weather_mlp.daily import build_all_daily
from weather_mlp.features import FeatureConfig, build_datasets
from weather_mlp.io import load_cities
from weather_mlp.windows import build_windows

data_dir = Path("data")
daily = build_all_daily(data_dir)
windows = build_windows(daily)
encoder, datasets = build_datasets(
    daily, windows, load_cities(data_dir), FeatureConfig()
)
train = datasets["train"]
train.input_matrix()  # (37237, 65)
```

## Baselines

```
uv run python scripts/run_baselines.py --workers 4
```

Evaluates three reference predictors per task on the validation and test windows. The linear models are networks without hidden layers, trained with 5 seeds (the table shows the mean):

| Predictor | Validation | Test |
| --- | --- | --- |
| temperature, persistence (last input day) | 50.7% hits | 50.3% hits |
| temperature, climatology (city, day of year) | 42.3% hits | 44.9% hits |
| temperature, linear regression | 52.8% hits | 52.3% hits |
| strong wind, persistence (maximum speed of the input days) | AUC 0.674 | AUC 0.654 |
| strong wind, climatology (city, month) | AUC 0.676 | AUC 0.689 |
| strong wind, logistic regression | AUC 0.722 | AUC 0.717 |

Every predictor is stored as a run in `results/e00_baselines/`, in the format described in [Experiments](#experiments).

## Models

`weather_mlp.models` contains four networks built from `torch.nn.Linear` layers with ReLU and He initialization:

| Model | Description |
| --- | --- |
| `MLP` | any number of hidden layers; without them it is a linear model |
| `DayBlockMLP` | one small encoder with shared weights reads every input day |
| `MultiTaskMLP` | shared hidden layers with separate temperature and wind heads |
| `TwoStageMLP` | first predicts the skipped day `X`, then uses that prediction for day `O` |

All of them take the `weather` and `static` parts of a dataset. The wind output is a logit.

## Training

`weather_mlp.training` trains any of the models with Adam on shuffled mini-batches. The loss is MSE, MAE or Huber for the temperature and binary cross-entropy for strong wind (`weather_mlp.losses`). After every epoch the losses and metrics are measured on the training and validation windows. Training stops when the validation loss has not improved for 15 epochs, and the best weights are restored.

```python
_, datasets = build_datasets(daily, windows, cities, FeatureConfig())
torch.manual_seed(0)
model = MLP(65, [64, 64])
result = train(
    model, "temp", datasets["train"], datasets["val"], TrainingConfig(), seed=0
)
celsius = predict(model, datasets["val"], "temp")["temperature"]
```

The seed of `torch.manual_seed` controls the initial weights and `seed` the order of the windows. Two runs with the same seeds on the same machine give identical results.

## Experiments

An experiment is a TOML file. The base configurations of both tasks are in `configs/`: two hidden layers of 64 neurons, Adam with learning rate 3e-4, 5 seeds. Other experiments list variants, each of which changes selected values of the base files:

```toml
[experiment]
name = "losses"
bases = ["base_temp.toml"]

[[variants]]
name = "mse"

[[variants]]
name = "huber_1"
training = { loss = "huber", huber_delta = 1.0 }
```

Unknown keys and values that do not apply to the chosen task or model are reported before the training starts.

```
uv run python scripts/run_experiment.py --config configs/base_temp.toml configs/base_wind.toml --workers 4
uv run python scripts/summarize_results.py base_temp e00_baselines
uv run python scripts/make_plots.py base_temp --reference e00_baselines
```

The first command trains every variant with every seed, `--workers` sets the number of runs executed at the same time and does not change the results. The second one prints the mean and standard deviation over seeds and saves them as CSV and LaTeX tables in `docs/report/tables/`. The third one draws learning curves, a comparison of variants, ROC curves and prediction errors in `docs/report/figures/`. Only the validation split is used, the test split is left for the [final evaluation](#final-model).

Every run is stored in `results/<experiment>/<variant>/seed_<k>/`:

```
config.toml          complete configuration
meta.json            seed, git commit, package versions, split dates, best epoch
metrics.json         metrics per split
predictions.csv.gz   target and prediction of every window (without the training split)
history.csv          losses and metrics after every epoch (trained models only)
```

The files in `configs/experiments/` compare:

- `e01_losses` - loss functions of the temperature model
- `e02_normalization` - normalizations of the inputs
- `e03_city_encoding` - encodings of the city
- `e04_temperature_target` - encodings of the temperature target
- `e05_aggregation` - ways of passing the three input days, including day blocks with shared weights
- `e06_skipped_day` - two-stage models that first predict the skipped day
- `e07_multitask` - one network for both tasks and two separate ones
- `e08_repeatability`, `e08_key_variants`, `e08_skipped_day` - the base configuration and the closest comparisons repeated with 20 seeds
- `e16_combinations` - all combinations of the changes that improved the temperature model, 20 seeds
- `learning_rate` - learning rates of the base configuration

Their results are described in `notes/experiments_log.md` (in Polish).

Base configurations on the validation split (mean and standard deviation over 5 seeds):

| Model | Temperature | Strong wind |
| --- | --- | --- |
| MLP, 2 x 64 neurons | 53.5 +- 0.3% hits | AUC 0.739 +- 0.001 |
| linear or logistic regression | 52.8 +- 0.3% hits | AUC 0.722 +- 0.000 |

## Final model

```
uv run python scripts/evaluate_final.py --workers 4
uv run python scripts/summarize_results.py final --split test
```

`configs/final.toml` describes the models chosen on the validation split. Both are two-stage networks: the first network learns to predict the skipped day `X` and stays frozen, the second one uses its prediction. The temperature model is trained with the MAE loss to predict the change since the last input day.

Every network is trained twice with the same seed: on the training split with early stopping, and again on the training and validation splits together for the same number of epochs. The final forecast is the average of 20 networks with different seeds. The first command trains all of them, together with the base configurations, and evaluates them on the test split (about 12 minutes with 5 workers).

Results on the test split:

| Model | Temperature | Strong wind |
| --- | --- | --- |
| final model, average of 20 networks | 57.9% hits, MAE 2.29 C | AUC 0.740 |
| final model, single network | 56.5 +- 0.4% hits | AUC 0.732 +- 0.002 |
| base configuration, single network | 54.6 +- 0.3% hits | AUC 0.729 +- 0.003 |
| separate linear regression for every city | 55.2% hits | - |
| linear or logistic regression (training split only) | 52.3 +- 0.2% hits | AUC 0.717 +- 0.000 |

### Error analysis

```
uv run python scripts/analyze_errors.py
```

Uses the stored predictions of the final models on the test split. It writes tables with the results in every city and season and the largest temperature errors, and figures with the hit rate per city, the error compared with the variability of the weather, the results for small and large changes of temperature, the calibration of the strong wind probabilities and the share of strong wind in time.

- The temperature error follows the variability of the weather: from 86% of hits in Nahariyya to 39% in Denver, and from 74% in summer to 45% in winter. The model is better than persistence in every city.
- Strong wind became more frequent (37% of days in the training split, 57% in the test split). The model underestimates its probability by 5 percentage points on average.

## Exploratory data analysis

```
uv run python scripts/eda.py
```

Writes figures to `docs/outline/figures/` and CSV tables to `docs/outline/tables/`.

## Documents

The project outline (`docs/outline/`) and the final report (`docs/report/`) are written in LaTeX, in Polish. The compiled files are [outline.pdf](docs/outline/outline.pdf) and [report.pdf](docs/report/report.pdf). Building them requires a LaTeX distribution with `latexmk`, `pdflatex` and `biber` (for example MiKTeX or TeX Live):

```
uv run python scripts/make_report.py
cd docs/report
latexmk -pdf report.tex
```

The first command creates the tables and figures of the report (`report_*`) from the stored runs of all experiments, `e00_baselines` and `final`. It also prints the 95% confidence intervals of the differences on the test split, estimated with a bootstrap over whole weeks. The figures and tables of the error analysis (`final_*`) come from `analyze_errors.py`.

## Project structure

```
src/weather_mlp/   Python package
scripts/           command line scripts
configs/           experiment configurations
tests/             pytest test suite
docs/              outline, tables and figures of the report
notes/             project notes and plans
data/              dataset (not tracked)
results/           outputs of runs (not tracked)
```
