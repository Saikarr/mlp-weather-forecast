import pytest
import torch
from torch import nn

from weather_mlp.models import (
    MLP,
    DayBlockMLP,
    HiddenLayers,
    MultiTaskMLP,
    TwoStageMLP,
    count_parameters,
)

N_WINDOWS = 5
N_DAYS = 3
N_VARIABLES = 9
N_STATIC = 38
N_INPUTS = N_DAYS * N_VARIABLES + N_STATIC

OWN_MODULES = (HiddenLayers, MLP, DayBlockMLP, MultiTaskMLP, TwoStageMLP)


@pytest.fixture(autouse=True)
def fixed_seed() -> None:
    torch.manual_seed(0)


@pytest.fixture
def weather() -> torch.Tensor:
    return torch.randn(N_WINDOWS, N_DAYS, N_VARIABLES)


@pytest.fixture
def static() -> torch.Tensor:
    return torch.randn(N_WINDOWS, N_STATIC)


def all_models() -> dict[str, nn.Module]:
    return {
        "linear": MLP(N_INPUTS, []),
        "mlp": MLP(N_INPUTS, [64, 64]),
        "blocks": DayBlockMLP(N_DAYS, N_VARIABLES, N_STATIC, [16, 8], [32]),
        "multitask": MultiTaskMLP(N_INPUTS, [64], [16]),
        "two_stage": TwoStageMLP(N_INPUTS, 2, [32], [32]),
    }


def test_output_shapes(weather, static) -> None:
    models = all_models()

    for name in ("linear", "mlp", "blocks"):
        assert models[name](weather, static).shape == (N_WINDOWS, 1)
    assert models["multitask"](weather, static).shape == (N_WINDOWS, 2)
    output, skipped_day = models["two_stage"](weather, static)
    assert output.shape == (N_WINDOWS, 1)
    assert skipped_day.shape == (N_WINDOWS, 2)


def test_mlp_matches_hand_computed_example() -> None:
    model = MLP(2, [2])
    with torch.no_grad():
        model.hidden.layers[0].weight.copy_(torch.tensor([[1.0, 2.0], [-1.0, 1.0]]))
        model.hidden.layers[0].bias.copy_(torch.tensor([0.5, 0.0]))
        model.output.weight.copy_(torch.tensor([[2.0, 3.0]]))
        model.output.bias.copy_(torch.tensor([-1.0]))

    output = model(torch.tensor([[1.0, -1.0], [1.0, 2.0]]))

    # Row 1: hidden (-0.5, -2) -> (0, 0), row 2: hidden (5.5, 1).
    assert output.flatten().tolist() == [-1.0, 2 * 5.5 + 3 * 1 - 1]


def test_mlp_accepts_flat_and_daily_weather(weather, static) -> None:
    model = MLP(N_INPUTS, [16])

    torch.testing.assert_close(
        model(weather, static), model(weather.flatten(start_dim=1), static)
    )


def test_model_without_hidden_layers_is_linear(weather, static) -> None:
    model = MLP(N_INPUTS, [])
    zero = model(torch.zeros_like(weather), torch.zeros_like(static))

    output = model(weather, static) - zero
    doubled = model(2 * weather, 2 * static) - zero

    torch.testing.assert_close(doubled, 2 * output)


def test_parameter_counts() -> None:
    models = all_models()

    assert count_parameters(models["linear"]) == 65 + 1
    # 65 -> 64 -> 64 -> 1, each layer with biases.
    assert count_parameters(models["mlp"]) == 66 * 64 + 65 * 64 + 65
    # Encoder 9 -> 16 -> 8 counted once, head 3 * 8 + 38 = 62 -> 32 -> 1.
    encoder = 10 * 16 + 17 * 8
    assert count_parameters(models["blocks"]) == encoder + 63 * 32 + 33
    assert count_parameters(models["multitask"]) == 66 * 64 + 2 * (65 * 16 + 17)
    first, second = 66 * 32 + 33 * 2, 68 * 32 + 33
    assert count_parameters(models["two_stage"]) == first + second


def test_only_linear_layers_are_used() -> None:
    allowed = (nn.Linear, nn.ModuleList, *OWN_MODULES)

    for name, model in all_models().items():
        used = {type(module) for module in model.modules()}
        assert used <= set(allowed), name


def test_hidden_layers_use_he_initialization() -> None:
    model = MLP(400, [1000])
    weight = model.hidden.layers[0].weight

    # Standard deviation sqrt(2 / number of inputs) for ReLU layers.
    assert weight.std().item() == pytest.approx((2 / 400) ** 0.5, rel=0.02)
    assert weight.mean().item() == pytest.approx(0.0, abs=0.001)
    assert model.output.weight.std().item() == pytest.approx(1000**-0.5, rel=0.1)
    for name, parameter in model.named_parameters():
        if name.endswith("bias"):
            assert (parameter == 0).all()


def test_same_seed_gives_same_weights() -> None:
    torch.manual_seed(3)
    first = MLP(10, [8])
    torch.manual_seed(3)
    second = MLP(10, [8])
    third = MLP(10, [8])

    torch.testing.assert_close(first.output.weight, second.output.weight)
    assert not torch.equal(second.output.weight, third.output.weight)


def test_day_encoder_is_shared_between_days(weather, static) -> None:
    model = DayBlockMLP(N_DAYS, N_VARIABLES, N_STATIC, [16, 8], [32])
    inputs = []
    model.encoder.register_forward_hook(lambda _, args, out: inputs.append(args[0]))

    model(weather, static)

    # One set of encoder weights was applied to every day separately.
    assert len(list(model.encoder.parameters())) == 4
    assert len(inputs) == N_DAYS
    for day, values in enumerate(inputs):
        torch.testing.assert_close(values, weather[:, day])


def test_day_descriptions_keep_their_order(weather, static) -> None:
    model = DayBlockMLP(N_DAYS, N_VARIABLES, N_STATIC, [16], [])

    reversed_days = model(weather.flip(1), static)

    assert not torch.allclose(model(weather, static), reversed_days)


def test_day_blocks_reject_flat_weather(weather, static) -> None:
    model = DayBlockMLP(N_DAYS, N_VARIABLES, N_STATIC, [16], [])

    with pytest.raises(ValueError, match="Expected weather of shape"):
        model(weather.flatten(start_dim=1), static)
    with pytest.raises(ValueError, match="Expected weather of shape"):
        model(weather[:, :2], static)


def test_multitask_losses_reach_shared_layers_and_own_head(weather, static) -> None:
    model = MultiTaskMLP(N_INPUTS, [16], [8])

    model(weather, static)[:, 0].sum().backward()

    assert model.shared.layers[0].weight.grad.abs().sum() > 0
    assert model.temperature_head.output.weight.grad.abs().sum() > 0
    assert all(
        p.grad is None or p.grad.eq(0).all() for p in model.wind_head.parameters()
    )


def test_two_stage_passes_predicted_day_to_second_network(weather, static) -> None:
    model = TwoStageMLP(N_INPUTS, 2, [16], [16])

    output, skipped_day = model(weather, static)
    same, _ = model(weather, static, true_skipped_day=skipped_day)
    other, unchanged = model(weather, static, true_skipped_day=skipped_day + 1)

    torch.testing.assert_close(output, same)
    torch.testing.assert_close(skipped_day, unchanged)
    assert not torch.allclose(output, other)


def test_two_stage_joint_and_frozen_training(weather, static) -> None:
    model = TwoStageMLP(N_INPUTS, 2, [16], [16])

    model(weather, static)[0].sum().backward()
    assert model.first.output.weight.grad.abs().sum() > 0

    model.zero_grad(set_to_none=True)
    model.freeze_first()
    model(weather, static)[0].sum().backward()
    assert all(parameter.grad is None for parameter in model.first.parameters())
    assert model.second.output.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("name", list(all_models()))
def test_every_parameter_gets_a_gradient(name, weather, static) -> None:
    model = all_models()[name]

    output = model(weather, static)
    if isinstance(output, tuple):
        output = torch.cat(output, dim=1)
    output.pow(2).sum().backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert parameter.grad.abs().sum() > 0
