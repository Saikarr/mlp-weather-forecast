from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from weather_mlp.features import Dataset
from weather_mlp.losses import LossConfig
from weather_mlp.metrics import roc_auc, temperature_metrics
from weather_mlp.models import MLP, DayBlockMLP, MultiTaskMLP, TwoStageMLP
from weather_mlp.training import (
    Batch,
    TrainingConfig,
    compute_losses,
    compute_outputs,
    predict,
    train,
    train_two_stage,
)

N_DAYS, N_VARIABLES, N_STATIC, N_SKIPPED = 3, 2, 2, 2
N_INPUTS = N_DAYS * N_VARIABLES + N_STATIC
FAST = TrainingConfig(learning_rate=1e-2, batch_size=32, max_epochs=30, patience=30)


def make_dataset(n: int, seed: int) -> Dataset:
    """Random windows whose targets depend on the inputs and on day X."""
    rng = np.random.default_rng(seed)
    weather = rng.normal(size=(n, N_DAYS, N_VARIABLES))
    static = rng.normal(size=(n, N_STATIC))
    skipped_day = weather[:, -1] + 0.3 * rng.normal(size=(n, N_SKIPPED))
    signal = 0.8 * skipped_day[:, 0] + 0.4 * weather[:, 0, 1] + 0.3 * static[:, 0]
    temperature = signal + 0.1 * rng.normal(size=n)
    scale = np.where(np.arange(n) % 2 == 0, 10.0, 5.0)
    offset = np.where(np.arange(n) % 2 == 0, 12.0, -3.0)
    dates = pd.date_range("2013-01-01", periods=n)
    return Dataset(
        windows=pd.MultiIndex.from_product([["A"], dates], names=["city", "date"]),
        weather=weather.astype(np.float32),
        static=static.astype(np.float32),
        temperature=temperature.astype(np.float32),
        temperature_offset=offset,
        temperature_scale=scale,
        temperature_celsius=temperature * scale + offset,
        wind=(skipped_day[:, 1] > 0).astype(np.float32),
        skipped_day=skipped_day.astype(np.float32),
    )


TRAIN, VAL = make_dataset(320, seed=0), make_dataset(160, seed=1)


def build(name: str, seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    if name == "mlp":
        return MLP(N_INPUTS, [16])
    if name == "blocks":
        return DayBlockMLP(N_DAYS, N_VARIABLES, N_STATIC, [8], [16])
    if name == "multitask":
        return MultiTaskMLP(N_INPUTS, [16])
    return TwoStageMLP(N_INPUTS, N_SKIPPED, [16], [16])


def weights(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.parameters()]).clone()


@pytest.mark.parametrize(
    ("name", "task"),
    [
        ("mlp", "temp"),
        ("mlp", "wind"),
        ("blocks", "temp"),
        ("multitask", "multitask"),
        ("two_stage", "temp"),
        ("two_stage", "wind"),
    ],
)
def test_training_reduces_loss_and_beats_trivial_model(name, task) -> None:
    model = build(name)

    history = train(model, task, TRAIN, VAL, FAST).history

    assert history["train_loss"].iloc[-1] < 0.5 * history["train_loss"].iloc[0]
    if "val_hit_rate" in history:
        constant = np.full(len(VAL), TRAIN.temperature_celsius.mean())
        trivial = temperature_metrics(VAL.temperature_celsius, constant)
        assert history["val_mae"].min() < 0.5 * trivial["mae"]
    if "val_auc" in history:
        assert history["val_auc"].max() > 0.8


def test_same_seed_gives_identical_training() -> None:
    first, second, other = build("mlp"), build("mlp"), build("mlp")

    first_result = train(first, "temp", TRAIN, VAL, FAST, seed=3)
    second_result = train(second, "temp", TRAIN, VAL, FAST, seed=3)
    train(other, "temp", TRAIN, VAL, FAST, seed=4)

    pd.testing.assert_frame_equal(first_result.history, second_result.history)
    assert torch.equal(weights(first), weights(second))
    # The initial weights were equal, only the order of windows was different.
    assert not torch.equal(weights(first), weights(other))


def test_history_covers_every_epoch_with_losses_and_metrics() -> None:
    config = TrainingConfig(max_epochs=4, patience=10)

    temperature = train(build("mlp"), "temp", TRAIN, VAL, config).history
    both = train(build("multitask"), "multitask", TRAIN, VAL, config).history

    assert list(temperature.index) == [1, 2, 3, 4]
    names = {"loss", "hit_rate", "mae", "rmse", "bias"}
    expected = {f"{split}_{name}" for split in ("train", "val") for name in names}
    assert set(temperature.columns) == expected
    assert set(both.columns) == expected | {"train_auc", "val_auc"}


@pytest.mark.parametrize("monitor", ["loss", "metric"])
def test_best_weights_are_restored_after_early_stopping(monitor) -> None:
    config = TrainingConfig(
        learning_rate=3e-2, batch_size=16, max_epochs=200, patience=5, monitor=monitor
    )
    model = build("mlp")

    result = train(model, "temp", TRAIN, VAL, config)

    history = result.history
    if monitor == "loss":
        assert result.best_epoch == history["val_loss"].idxmin()
    else:
        assert result.best_epoch == history["val_hit_rate"].idxmax()
    assert len(history) == result.best_epoch + config.patience < config.max_epochs
    # The predictions reproduce the metrics of the best epoch, not of the last one.
    metrics = temperature_metrics(
        VAL.temperature_celsius, predict(model, VAL, "temp")["temperature"]
    )
    best = history.loc[result.best_epoch]
    assert metrics["mae"] == pytest.approx(best["val_mae"], rel=1e-6)
    assert metrics["mae"] != pytest.approx(history["val_mae"].iloc[-1], rel=1e-6)


def test_predictions_are_celsius_and_probabilities() -> None:
    model = build("multitask")
    history = train(model, "multitask", TRAIN, VAL, FAST).history
    best = history.loc[history["val_loss"].idxmin()]

    predictions = predict(model, VAL, "multitask")

    assert set(predictions) == {"temperature", "wind"}
    assert ((predictions["wind"] > 0) & (predictions["wind"] < 1)).all()
    assert roc_auc(VAL.wind, predictions["wind"]) == pytest.approx(best["val_auc"])
    error = np.abs(predictions["temperature"] - VAL.temperature_celsius)
    assert error.mean() == pytest.approx(best["val_mae"])


def test_loss_of_two_tasks_is_a_weighted_sum() -> None:
    model, batch = build("multitask"), Batch.from_dataset(VAL, "cpu")
    outputs = compute_outputs(model, batch, "multitask")
    single = {name: {name: values} for name, values in outputs.items()}

    config = LossConfig(wind_weight=0.25)
    total, main = compute_losses(outputs, batch, config)
    temperature, _ = compute_losses(single["temperature"], batch, config)
    wind, _ = compute_losses(single["wind"], batch, config)

    torch.testing.assert_close(total, temperature + 0.25 * wind)
    assert total is main


def test_skipped_day_loss_is_minimized_but_not_reported_as_main() -> None:
    model, batch = build("two_stage"), Batch.from_dataset(VAL, "cpu")
    outputs = compute_outputs(model, batch, "temp")

    total, main = compute_losses(outputs, batch, LossConfig(skipped_day_weight=2.0))

    skipped = torch.mean((outputs["skipped_day"] - batch.skipped_day) ** 2)
    torch.testing.assert_close(total, main + 2.0 * skipped)


def test_frozen_mode_trains_networks_one_after_another() -> None:
    model = build("two_stage")

    results = train_two_stage(model, "temp", TRAIN, VAL, FAST, "frozen")

    assert set(results) == {"first", "main"}
    first = results["first"].history["val_loss"]
    assert first.min() < 0.5 * first.iloc[0]
    # The first network still predicts day X as well as after its own training.
    batch = Batch.from_dataset(VAL, "cpu")
    skipped = compute_outputs(model, batch, "temp")["skipped_day"]
    loss = torch.mean((skipped - batch.skipped_day) ** 2).item()
    assert loss == pytest.approx(first.min(), rel=1e-5)


def test_joint_mode_trains_both_networks() -> None:
    model = build("two_stage")
    initial = weights(model.first)

    results = train_two_stage(model, "temp", TRAIN, VAL, FAST, "joint")

    assert set(results) == {"main"}
    assert not torch.equal(initial, weights(model.first))


def test_true_day_mode_ignores_first_network_and_predicts_better() -> None:
    diagnostic, joint = build("two_stage"), build("two_stage")
    initial = weights(diagnostic.first)

    true_day = train_two_stage(diagnostic, "temp", TRAIN, VAL, FAST, "true_day")
    predicted = train_two_stage(joint, "temp", TRAIN, VAL, FAST, "joint")

    assert torch.equal(initial, weights(diagnostic.first))
    best = true_day["main"].history["val_loss"].min()
    assert best < 0.7 * predicted["main"].history["val_loss"].min()
    # Without the true day X the model gives other predictions.
    with_day = predict(diagnostic, VAL, "temp", use_true_day=True)["temperature"]
    without = predict(diagnostic, VAL, "temp")["temperature"]
    assert not np.allclose(with_day, without)


def test_validation_windows_do_not_influence_weights() -> None:
    config = TrainingConfig(max_epochs=1)
    first, second = build("mlp"), build("mlp")

    train(first, "temp", TRAIN, VAL, config)
    train(second, "temp", TRAIN, make_dataset(50, seed=9), config)

    assert torch.equal(weights(first), weights(second))


def test_training_without_validation_windows_has_fixed_length() -> None:
    config = replace(FAST, max_epochs=7, patience=1)
    model = build("mlp")

    result = train(model, "temp", TRAIN, None, config)

    assert result.best_epoch == len(result.history) == 7
    assert all(column.startswith("train_") for column in result.history)


@pytest.mark.parametrize("name", ["mlp", "two_stage"])
def test_fixed_number_of_epochs_repeats_early_stopped_training(name) -> None:
    config = replace(FAST, learning_rate=0.03, patience=3)
    stopped, repeated = build(name), build(name)

    if name == "mlp":
        epochs = train(stopped, "temp", TRAIN, VAL, config).best_epoch
        train(repeated, "temp", TRAIN, None, replace(config, max_epochs=epochs))
    else:
        results = train_two_stage(stopped, "temp", TRAIN, VAL, config, "frozen")
        epochs = results["main"].best_epoch
        train_two_stage(
            repeated,
            "temp",
            TRAIN,
            None,
            replace(config, max_epochs=epochs),
            "frozen",
            first_max_epochs=results["first"].best_epoch,
        )

    assert epochs < config.max_epochs
    assert torch.equal(weights(stopped), weights(repeated))


def test_diverging_training_is_reported() -> None:
    config = TrainingConfig(learning_rate=1e30, max_epochs=5)

    with pytest.raises(FloatingPointError, match="diverged"):
        train(build("mlp"), "temp", TRAIN, VAL, config)


def test_undefined_monitored_metric_is_reported() -> None:
    calm = replace(VAL, wind=np.zeros_like(VAL.wind))

    with pytest.raises(ValueError, match="val_auc is undefined"):
        train(build("mlp"), "wind", TRAIN, calm, TrainingConfig(monitor="metric"))


def test_mismatched_model_and_task_are_rejected() -> None:
    with pytest.raises(ValueError, match="needs 2 outputs"):
        train(build("mlp"), "multitask", TRAIN, VAL, FAST)
    with pytest.raises(ValueError, match="needs 1 outputs"):
        train(build("multitask"), "temp", TRAIN, VAL, FAST)
    with pytest.raises(ValueError, match="two-stage"):
        train(build("mlp"), "temp", TRAIN, VAL, FAST, use_true_day=True)
    with pytest.raises(ValueError, match="Unknown mode"):
        train_two_stage(build("two_stage"), "temp", TRAIN, VAL, FAST, "both")


def test_metric_of_two_tasks_cannot_be_monitored() -> None:
    config = TrainingConfig(monitor="metric")

    with pytest.raises(ValueError, match="no single metric"):
        train(build("multitask"), "multitask", TRAIN, VAL, config)


@pytest.mark.parametrize(
    "options",
    [
        {"monitor": "accuracy"},
        {"learning_rate": 0.0},
        {"batch_size": 0},
        {"patience": 0},
        {"weight_decay": -0.1},
    ],
)
def test_invalid_training_configuration_is_rejected(options) -> None:
    with pytest.raises(ValueError):
        TrainingConfig(**options)
