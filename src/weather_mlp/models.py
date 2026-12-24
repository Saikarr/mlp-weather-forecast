"""Multilayer perceptrons assembled from linear layers.

All models take the same two inputs: ``weather``, which depends on the input
days, and ``static``, which describes the city and the day of the year. They
return raw outputs with one row per window: an encoded temperature or, for
strong wind, a logit. The sigmoid of a logit is the predicted probability.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args

import torch
from torch import Tensor, nn

ModelType = Literal["mlp", "blocks", "multitask", "two_stage"]
TwoStageMode = Literal["frozen", "joint", "true_day"]

# Options that have to be given for a model type and are not used by the others.
MODEL_OPTIONS = {
    "mlp": (),
    "blocks": ("encoder_sizes",),
    "multitask": ("head_sizes",),
    "two_stage": ("first_sizes", "mode"),
}


@dataclass(frozen=True)
class ModelConfig:
    """Choice of the network and of its layer sizes.

    ``hidden_sizes`` are the hidden layers of ``mlp``, of the head of ``blocks``,
    of the shared part of ``multitask`` or of the second network of ``two_stage``.

    ``encoder_sizes`` are the layers of the day encoder of ``blocks``,
    ``head_sizes`` the hidden layers of both heads of ``multitask`` and
    ``first_sizes`` the hidden layers of the first network of ``two_stage``.
    ``mode`` is the way of training a two-stage model.
    """

    type: ModelType = "mlp"
    hidden_sizes: tuple[int, ...] = (64, 64)
    encoder_sizes: tuple[int, ...] | None = None
    head_sizes: tuple[int, ...] | None = None
    first_sizes: tuple[int, ...] | None = None
    mode: TwoStageMode | None = None

    def __post_init__(self) -> None:
        if self.type not in get_args(ModelType):
            raise ValueError(
                f"Unknown model type: {self.type!r}, "
                f"expected one of {get_args(ModelType)}"
            )
        for model_type, options in MODEL_OPTIONS.items():
            for option in options:
                given = getattr(self, option) is not None
                if given and model_type != self.type:
                    raise ValueError(f"{option} does not apply to {self.type!r}")
                if not given and model_type == self.type:
                    raise ValueError(f"{option} is required for {self.type!r}")
        if self.mode is not None and self.mode not in get_args(TwoStageMode):
            raise ValueError(
                f"Unknown mode: {self.mode!r}, expected one of {get_args(TwoStageMode)}"
            )
        for sizes in (
            self.hidden_sizes,
            self.encoder_sizes,
            self.head_sizes,
            self.first_sizes,
        ):
            if any(size <= 0 for size in sizes or ()):
                raise ValueError(f"Layer sizes must be positive: {sizes}")


def _linear(n_inputs: int, n_outputs: int, nonlinearity: str) -> nn.Linear:
    """Create a linear layer with He normal weights and zero biases."""
    layer = nn.Linear(n_inputs, n_outputs)
    nn.init.kaiming_normal_(layer.weight, nonlinearity=nonlinearity)
    nn.init.zeros_(layer.bias)
    return layer


class HiddenLayers(nn.Module):
    """Fully connected layers, each followed by ReLU.

    With an empty list of ``sizes`` the input is passed through unchanged.
    """

    def __init__(self, n_inputs: int, sizes: Sequence[int]) -> None:
        super().__init__()
        widths = [n_inputs, *sizes]
        self.layers = nn.ModuleList(
            _linear(before, after, "relu")
            for before, after in zip(widths[:-1], widths[1:], strict=True)
        )
        self.n_outputs = widths[-1]

    def forward(self, values: Tensor) -> Tensor:
        for layer in self.layers:
            values = torch.relu(layer(values))
        return values


class MLP(nn.Module):
    """Fully connected network with linear outputs.

    Without hidden layers it is a linear model: linear regression for the
    temperature or logistic regression for strong wind.
    """

    def __init__(
        self, n_inputs: int, hidden_sizes: Sequence[int], n_outputs: int = 1
    ) -> None:
        super().__init__()
        self.hidden = HiddenLayers(n_inputs, hidden_sizes)
        self.output = _linear(self.hidden.n_outputs, n_outputs, "linear")

    def forward(self, *inputs: Tensor) -> Tensor:
        """Join the inputs into one vector per window and return (n, n_outputs)."""
        return self.output(self.hidden(_join(*inputs)))


class DayBlockMLP(nn.Module):
    """Network that reads every input day with the same small encoder.

    The encoder turns the variables of one day into a short description. Its
    weights are shared by all days, and a day is not connected with the
    encoders of the other days. The descriptions of the days, in chronological
    order, and the static inputs go to a fully connected head.
    """

    def __init__(
        self,
        n_days: int,
        n_variables: int,
        n_static: int,
        encoder_sizes: Sequence[int],
        head_sizes: Sequence[int],
        n_outputs: int = 1,
    ) -> None:
        super().__init__()
        self.n_days = n_days
        self.encoder = HiddenLayers(n_variables, encoder_sizes)
        self.head = MLP(
            n_days * self.encoder.n_outputs + n_static, head_sizes, n_outputs
        )

    def forward(self, weather: Tensor, static: Tensor) -> Tensor:
        """Take weather of shape (n, n_days, n_variables), return (n, n_outputs)."""
        if weather.ndim != 3 or weather.shape[1] != self.n_days:
            raise ValueError(
                f"Expected weather of shape (n, {self.n_days}, variables), "
                f"got {tuple(weather.shape)}"
            )
        days = [self.encoder(weather[:, day]) for day in range(self.n_days)]
        return self.head(*days, static)


class MultiTaskMLP(nn.Module):
    """Network with shared hidden layers and a separate head for every task."""

    def __init__(
        self,
        n_inputs: int,
        shared_sizes: Sequence[int],
        head_sizes: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.shared = HiddenLayers(n_inputs, shared_sizes)
        self.temperature_head = MLP(self.shared.n_outputs, head_sizes)
        self.wind_head = MLP(self.shared.n_outputs, head_sizes)

    def forward(self, weather: Tensor, static: Tensor) -> Tensor:
        """Return (n, 2): the encoded temperature and the strong wind logit."""
        shared = self.shared(_join(weather, static))
        return torch.cat([self.temperature_head(shared), self.wind_head(shared)], dim=1)


class TwoStageMLP(nn.Module):
    """Two networks linked by a prediction of the skipped day ``X``.

    The first network predicts selected values of day ``X`` from the input
    days. The second one predicts day ``O`` from the same inputs and the values
    of day ``X`` predicted by the first network.
    """

    def __init__(
        self,
        n_inputs: int,
        n_skipped_day: int,
        first_sizes: Sequence[int],
        second_sizes: Sequence[int],
        n_outputs: int = 1,
    ) -> None:
        super().__init__()
        self.first = MLP(n_inputs, first_sizes, n_skipped_day)
        self.second = MLP(n_inputs + n_skipped_day, second_sizes, n_outputs)

    def forward(
        self, weather: Tensor, static: Tensor, true_skipped_day: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Return the prediction for day ``O`` and the one for day ``X``.

        ``true_skipped_day`` replaces the input of the second network with
        observed values of day ``X``. They are unknown when a real forecast is
        made, so this is only meant for diagnostics.
        """
        skipped_day = self.first(weather, static)
        used = skipped_day if true_skipped_day is None else true_skipped_day
        return self.second(weather, static, used), skipped_day

    def freeze_first(self) -> None:
        """Exclude the first network from further training."""
        self.first.requires_grad_(False)


def build_model(
    config: ModelConfig,
    weather_shape: Sequence[int],
    n_static: int,
    n_skipped_day: int = 0,
) -> nn.Module:
    """Create the network described by ``config`` with random initial weights.

    ``weather_shape`` is the shape of the weather inputs of one window: (inputs,)
    or, for ``blocks``, (days, variables). ``n_skipped_day`` is the number of
    values of day ``X`` predicted by a two-stage model.
    """
    n_inputs = math.prod(weather_shape) + n_static
    if config.type == "mlp":
        return MLP(n_inputs, config.hidden_sizes)
    if config.type == "blocks":
        n_days, n_variables = weather_shape
        return DayBlockMLP(
            n_days, n_variables, n_static, config.encoder_sizes, config.hidden_sizes
        )
    if config.type == "multitask":
        return MultiTaskMLP(n_inputs, config.hidden_sizes, config.head_sizes)
    if n_skipped_day == 0:
        raise ValueError("A two-stage model needs values of day X to predict")
    return TwoStageMLP(n_inputs, n_skipped_day, config.first_sizes, config.hidden_sizes)


def _join(*inputs: Tensor) -> Tensor:
    """Flatten every input to one vector per window and join the vectors."""
    return torch.cat([part.flatten(start_dim=1) for part in inputs], dim=1)


def count_parameters(model: nn.Module) -> int:
    """Return the number of weights and biases, counting shared ones once."""
    return sum(parameter.numel() for parameter in model.parameters())
