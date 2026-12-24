"""Loss functions minimized during training.

Every function returns the mean over the given windows. Temperature losses are
computed in the units of the encoded target.
"""

from dataclasses import dataclass
from typing import Literal, get_args

import torch
from torch import Tensor
from torch.nn import functional

TemperatureLoss = Literal["mse", "mae", "huber"]


@dataclass(frozen=True)
class LossConfig:
    """Choice of the loss functions and of their weights.

    ``huber_delta`` is the error in degrees Celsius at which the Huber loss
    changes from quadratic to linear. It is required for ``huber`` only.

    ``wind_weight`` multiplies the wind loss in models that predict both the
    temperature and strong wind. ``skipped_day_weight`` multiplies the loss on
    day ``X`` in models that predict it as an additional target.
    """

    temperature: TemperatureLoss = "mse"
    huber_delta: float | None = None
    wind_weight: float = 1.0
    skipped_day_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.temperature not in get_args(TemperatureLoss):
            raise ValueError(
                f"Unknown temperature loss: {self.temperature!r}, "
                f"expected one of {get_args(TemperatureLoss)}"
            )
        if (self.temperature == "huber") != (self.huber_delta is not None):
            raise ValueError("huber_delta has to be given for the huber loss only")
        if self.huber_delta is not None and self.huber_delta <= 0:
            raise ValueError("huber_delta must be positive")
        if self.wind_weight < 0 or self.skipped_day_weight < 0:
            raise ValueError("Loss weights must not be negative")


def huber_loss(prediction: Tensor, target: Tensor, delta: Tensor) -> Tensor:
    """Quadratic loss for errors up to ``delta`` and linear for larger ones.

    ``delta`` is given separately for every window.
    """
    error = (prediction - target).abs()
    quadratic = 0.5 * error**2
    linear = delta * (error - 0.5 * delta)
    return torch.where(error <= delta, quadratic, linear).mean()


def temperature_loss(
    prediction: Tensor, target: Tensor, scale: Tensor, config: LossConfig
) -> Tensor:
    """Loss of encoded temperatures.

    ``scale`` is the number of degrees Celsius per unit of the encoded target of
    every window.
    """
    if config.temperature == "mse":
        return functional.mse_loss(prediction, target)
    if config.temperature == "mae":
        return functional.l1_loss(prediction, target)
    return huber_loss(prediction, target, config.huber_delta / scale)


def wind_loss(logit: Tensor, label: Tensor) -> Tensor:
    """Binary cross-entropy computed directly from logits."""
    return functional.binary_cross_entropy_with_logits(logit, label)
