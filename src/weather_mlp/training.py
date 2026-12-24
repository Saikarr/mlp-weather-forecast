"""Training of the networks on mini-batches with early stopping."""

import copy
from dataclasses import dataclass, replace
from typing import Literal, get_args

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional

from weather_mlp.features import Dataset
from weather_mlp.losses import LossConfig, temperature_loss, wind_loss
from weather_mlp.metrics import roc_auc, temperature_metrics
from weather_mlp.models import TwoStageMLP, TwoStageMode

Task = Literal["temp", "wind", "multitask", "skipped_day"]
Monitor = Literal["loss", "metric"]

# Meaning of the output columns of a model trained for the given task.
TASK_OUTPUTS = {
    "temp": ("temperature",),
    "wind": ("wind",),
    "multitask": ("temperature", "wind"),
}
MAIN_METRICS = {"temp": "hit_rate", "wind": "auc"}


@dataclass(frozen=True)
class TrainingConfig:
    """Parameters of the optimizer and of early stopping.

    Training stops when the monitored validation value has not improved for
    ``patience`` epochs. ``monitor`` is ``loss`` or ``metric``: the hit rate for
    the temperature and the AUC for strong wind.
    """

    learning_rate: float = 3e-4
    weight_decay: float = 0.0
    batch_size: int = 256
    max_epochs: int = 200
    patience: int = 15
    monitor: Monitor = "loss"

    def __post_init__(self) -> None:
        if self.monitor not in get_args(Monitor):
            raise ValueError(
                f"Unknown monitor: {self.monitor!r}, "
                f"expected one of {get_args(Monitor)}"
            )
        for name in ("learning_rate", "batch_size", "max_epochs", "patience"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must not be negative")


@dataclass(frozen=True)
class TrainingResult:
    """Course of a training. The trained model keeps the weights of ``best_epoch``.

    ``history`` has one row per epoch, numbered from 1, with the losses and
    metrics on the training and validation windows measured after that epoch.
    Without validation windows ``best_epoch`` is the last one.
    """

    history: pd.DataFrame
    best_epoch: int


@dataclass(frozen=True)
class Batch:
    """Tensors of a set of windows, one row per window."""

    weather: Tensor
    static: Tensor
    temperature: Tensor
    temperature_scale: Tensor
    wind: Tensor
    skipped_day: Tensor

    @classmethod
    def from_dataset(cls, dataset: Dataset, device: torch.device | str) -> "Batch":
        return cls(
            *(
                torch.as_tensor(values, dtype=torch.float32, device=device)
                for values in (
                    dataset.weather,
                    dataset.static,
                    dataset.temperature,
                    dataset.temperature_scale,
                    dataset.wind,
                    dataset.skipped_day,
                )
            )
        )

    def __len__(self) -> int:
        return len(self.weather)

    def select(self, rows: Tensor) -> "Batch":
        return Batch(*(getattr(self, name)[rows] for name in self.__annotations__))


def compute_outputs(
    model: nn.Module, batch: Batch, task: Task, use_true_day: bool = False
) -> dict[str, Tensor]:
    """Run the model and name its outputs.

    The result holds, depending on the task, ``temperature`` (encoded), ``wind``
    (logit) and ``skipped_day`` (standardized values). ``use_true_day`` gives
    the true values of day ``X`` to the second network of a two-stage model, for
    diagnostics only.
    """
    skipped_day = None
    if isinstance(model, TwoStageMLP):
        true_day = batch.skipped_day if use_true_day else None
        output, skipped_day = model(batch.weather, batch.static, true_day)
    elif use_true_day:
        raise ValueError("Only a two-stage model can use the true day X")
    else:
        output = model(batch.weather, batch.static)

    if task == "skipped_day":
        expected = batch.skipped_day.shape[1]
    else:
        expected = len(TASK_OUTPUTS[task])
    if output.shape[1] != expected:
        raise ValueError(
            f"Task {task!r} needs {expected} outputs, the model has {output.shape[1]}"
        )

    if task == "skipped_day":
        return {"skipped_day": output}
    outputs = dict(zip(TASK_OUTPUTS[task], output.unbind(dim=1), strict=True))
    if skipped_day is not None and not use_true_day:
        outputs["skipped_day"] = skipped_day
    return outputs


def compute_losses(
    outputs: dict[str, Tensor], batch: Batch, config: LossConfig
) -> tuple[Tensor, Tensor]:
    """Return the loss to minimize and its part that concerns the main target.

    The two differ only in two-stage models, where the minimized loss includes
    the weighted error on day ``X``. The main part does not, so it can be
    compared with models that do not predict day ``X``.
    """
    parts = []
    if "temperature" in outputs:
        parts.append(
            temperature_loss(
                outputs["temperature"],
                batch.temperature,
                batch.temperature_scale,
                config,
            )
        )
    if "wind" in outputs:
        weight = config.wind_weight if "temperature" in outputs else 1.0
        parts.append(weight * wind_loss(outputs["wind"], batch.wind))

    if "skipped_day" not in outputs:
        main = sum(parts)
        return main, main
    skipped = functional.mse_loss(outputs["skipped_day"], batch.skipped_day)
    if not parts:
        return skipped, skipped
    main = sum(parts)
    return main + config.skipped_day_weight * skipped, main


def _to_numpy(values: Tensor) -> np.ndarray:
    return values.double().cpu().numpy()


def _evaluate(
    model: nn.Module,
    dataset: Dataset,
    batch: Batch,
    task: Task,
    loss: LossConfig,
    use_true_day: bool,
) -> dict[str, float]:
    """Compute the main loss and the metrics of all windows of a dataset."""
    with torch.no_grad():
        outputs = compute_outputs(model, batch, task, use_true_day)
        result = {"loss": compute_losses(outputs, batch, loss)[1].item()}
    if not np.isfinite(result["loss"]):
        raise FloatingPointError("Training diverged: the loss is not finite")
    if "temperature" in outputs:
        celsius = dataset.decode_temperature(_to_numpy(outputs["temperature"]))
        result |= temperature_metrics(dataset.temperature_celsius, celsius)
    if "wind" in outputs:
        result["auc"] = roc_auc(dataset.wind, _to_numpy(outputs["wind"]))
    return result


def predict(
    model: nn.Module, dataset: Dataset, task: Task, use_true_day: bool = False
) -> dict[str, np.ndarray]:
    """Return predictions of day ``O`` for all windows.

    ``temperature`` is given in degrees Celsius and ``wind`` as the probability
    of strong wind.
    """
    batch = Batch.from_dataset(dataset, next(model.parameters()).device)
    with torch.no_grad():
        outputs = compute_outputs(model, batch, task, use_true_day)
    predictions = {}
    if "temperature" in outputs:
        encoded = _to_numpy(outputs["temperature"])
        predictions["temperature"] = dataset.decode_temperature(encoded)
    if "wind" in outputs:
        predictions["wind"] = _to_numpy(torch.sigmoid(outputs["wind"].double()))
    return predictions


def train(
    model: nn.Module,
    task: Task,
    train_set: Dataset,
    val_set: Dataset | None,
    config: TrainingConfig,
    loss: LossConfig | None = None,
    seed: int = 0,
    use_true_day: bool = False,
    device: torch.device | str = "cpu",
) -> TrainingResult:
    """Train the model in place with Adam and restore its best weights.

    ``seed`` controls the order of the training windows only. The initial
    weights are those of the given model.

    Without validation windows there is no early stopping: the training always
    lasts ``max_epochs`` epochs and the model keeps its last weights.
    """
    loss = loss or LossConfig()
    monitored = "loss"
    if config.monitor == "metric":
        if task not in MAIN_METRICS:
            raise ValueError(f"Task {task!r} has no single metric to monitor")
        monitored = MAIN_METRICS[task]
    # The loss is minimized, the metrics are maximized.
    sign = 1.0 if monitored == "loss" else -1.0

    model.to(device)
    datasets = {"train": train_set}
    if val_set is not None:
        datasets["val"] = val_set
    batches = {
        split: Batch.from_dataset(dataset, device)
        for split, dataset in datasets.items()
    }
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    shuffling = torch.Generator().manual_seed(seed)

    history = []
    best_value, best_epoch, best_weights = float("inf"), 0, None
    for epoch in range(1, config.max_epochs + 1):
        order = torch.randperm(len(train_set), generator=shuffling).to(device)
        for rows in order.split(config.batch_size):
            batch = batches["train"].select(rows)
            optimizer.zero_grad()
            outputs = compute_outputs(model, batch, task, use_true_day)
            compute_losses(outputs, batch, loss)[0].backward()
            optimizer.step()

        row = {"epoch": epoch}
        for split, dataset in datasets.items():
            values = _evaluate(model, dataset, batches[split], task, loss, use_true_day)
            row |= {f"{split}_{name}": value for name, value in values.items()}
        history.append(row)
        if val_set is None:
            continue

        value = sign * row[f"val_{monitored}"]
        if np.isnan(value):
            raise ValueError(f"val_{monitored} is undefined for these windows")
        if value < best_value:
            best_value, best_epoch = value, epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break

    if val_set is None:
        best_epoch = config.max_epochs
    else:
        model.load_state_dict(best_weights)
    return TrainingResult(pd.DataFrame(history).set_index("epoch"), best_epoch)


def train_two_stage(
    model: TwoStageMLP,
    task: Task,
    train_set: Dataset,
    val_set: Dataset | None,
    config: TrainingConfig,
    mode: TwoStageMode,
    loss: LossConfig | None = None,
    seed: int = 0,
    first_max_epochs: int | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, TrainingResult]:
    """Train a two-stage model in one of three ways.

    - ``frozen``: the first network learns day ``X`` and is then frozen, the
      second one learns day ``O`` from its predictions,
    - ``joint``: both networks learn at the same time and the loss covers both
      days,
    - ``true_day``: the second network gets the true values of day ``X`` in
      training and evaluation, for diagnostics only.

    The result ``main`` describes the training on day ``O``. In the ``frozen``
    mode there is also ``first``, the training of the first network, which lasts
    at most ``first_max_epochs`` epochs (by default as many as the main one).
    """
    if mode not in get_args(TwoStageMode):
        raise ValueError(
            f"Unknown mode: {mode!r}, expected one of {get_args(TwoStageMode)}"
        )
    loss = loss or LossConfig()
    data = {"train_set": train_set, "val_set": val_set, "seed": seed, "device": device}
    results = {}
    if mode == "frozen":
        first_config = replace(
            config, monitor="loss", max_epochs=first_max_epochs or config.max_epochs
        )
        results["first"] = train(
            model.first, "skipped_day", config=first_config, loss=loss, **data
        )
        model.freeze_first()
        loss = replace(loss, skipped_day_weight=0.0)
    results["main"] = train(
        model, task, config=config, loss=loss, use_true_day=mode == "true_day", **data
    )
    return results
