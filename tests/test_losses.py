import math

import pytest
import torch

from weather_mlp.losses import LossConfig, huber_loss, temperature_loss, wind_loss

PREDICTION = torch.tensor([0.0, 1.0, -2.0, 5.0])
TARGET = torch.tensor([0.5, 1.0, 0.0, 1.0])
# Errors: 0.5, 0, 2, 4.
ONES = torch.ones(4)


def test_mse_and_mae_match_hand_computed_values() -> None:
    mse = temperature_loss(PREDICTION, TARGET, ONES, LossConfig("mse"))
    mae = temperature_loss(PREDICTION, TARGET, ONES, LossConfig("mae"))

    assert mse.item() == pytest.approx((0.25 + 0 + 4 + 16) / 4)
    assert mae.item() == pytest.approx((0.5 + 0 + 2 + 4) / 4)


def test_huber_is_quadratic_then_linear() -> None:
    config = LossConfig("huber", huber_delta=1.0)

    loss = temperature_loss(PREDICTION, TARGET, ONES, config)

    assert loss.item() == pytest.approx((0.125 + 0 + 1.5 + 3.5) / 4)


def test_huber_agrees_with_library_implementation() -> None:
    torch.manual_seed(0)
    prediction, target = 3 * torch.randn(100), 3 * torch.randn(100)

    for delta in (0.1, 1.0, 10.0):
        expected = torch.nn.functional.huber_loss(prediction, target, delta=delta)
        actual = huber_loss(prediction, target, torch.full((100,), delta))
        torch.testing.assert_close(actual, expected)


def test_huber_delta_is_converted_from_celsius_for_every_window() -> None:
    config = LossConfig("huber", huber_delta=2.0)
    # An encoded error of 1 means 1 degree, 2 degrees and 10 degrees.
    scale = torch.tensor([1.0, 2.0, 10.0])
    error = torch.ones(3)

    loss = temperature_loss(error, torch.zeros(3), scale, config)

    # The first two are quadratic, the third is linear with delta 2 / 10.
    assert loss.item() == pytest.approx((0.5 + 0.5 + 0.2 * (1 - 0.1)) / 3)


def test_wind_loss_matches_definition_and_is_stable() -> None:
    logit = torch.tensor([0.0, 2.0, -1.0])
    label = torch.tensor([1.0, 1.0, 0.0])
    probability = torch.sigmoid(logit)
    expected = -torch.log(torch.where(label == 1, probability, 1 - probability)).mean()

    torch.testing.assert_close(wind_loss(logit, label), expected)
    assert wind_loss(torch.zeros(1), torch.ones(1)).item() == pytest.approx(math.log(2))
    # The probability of such a logit rounds to 1 and its logarithm would be lost.
    assert wind_loss(torch.tensor([200.0]), torch.zeros(1)).item() == 200.0


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": "cubic"},
        {"temperature": "huber"},
        {"temperature": "mse", "huber_delta": 1.0},
        {"temperature": "huber", "huber_delta": 0.0},
        {"wind_weight": -1.0},
        {"skipped_day_weight": -0.5},
    ],
)
def test_invalid_configuration_is_rejected(options) -> None:
    with pytest.raises(ValueError):
        LossConfig(**options)
