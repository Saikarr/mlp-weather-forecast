from pathlib import Path

import pytest

from weather_mlp.config import RunConfig, load_experiment

CONFIGS = Path(__file__).parents[1] / "configs"

BASES = {
    "temp.toml": """
        [experiment]
        name = "base_temp"
        [target]
        task = "temp"
        [model]
        hidden_sizes = [16]
        [training]
        loss = "mse"
        batch_size = 64
    """,
    "wind.toml": """
        [experiment]
        name = "base_wind"
        [target]
        task = "wind"
        [training]
        loss = "bce"
    """,
}


def write(directory: Path, content: str) -> Path:
    for name, text in BASES.items():
        (directory / name).write_text(text, encoding="utf-8")
    path = directory / "experiment.toml"
    path.write_text(content, encoding="utf-8")
    return path


def experiment(variants: str, bases: str = '["temp.toml", "wind.toml"]') -> str:
    return f'[experiment]\nname = "e99"\nbases = {bases}\n{variants}'


@pytest.mark.parametrize("path", sorted(CONFIGS.rglob("*.toml")), ids=lambda p: p.stem)
def test_repository_configurations_are_valid(path) -> None:
    loaded = load_experiment(path)

    assert loaded.name == path.stem
    assert loaded.variants


def test_base_file_describes_one_variant(tmp_path) -> None:
    write(tmp_path, "")

    loaded = load_experiment(tmp_path / "temp.toml")

    assert loaded.name == "base_temp"
    assert loaded.seeds == (0, 1, 2, 3, 4)
    assert list(loaded.variants) == ["temp_base"]
    config = loaded.variants["temp_base"]
    assert config.model.hidden_sizes == (16,)
    assert config.training.batch_size == 64
    # Values that are not given in the file have defaults.
    assert config.training.learning_rate == 3e-4
    assert config.features.aggregation == "flatten"


def test_variants_change_selected_values_of_every_base(tmp_path) -> None:
    path = write(
        tmp_path,
        experiment("""
            seeds = [3, 5]
            [training]
            max_epochs = 7
            [[variants]]
            name = "standard"
            [[variants]]
            name = "minmax"
            data = { normalization = "minmax" }
            [[variants]]
            name = "huber"
            tasks = ["temp"]
            training = { loss = "huber", huber_delta = 1 }
        """),
    )

    loaded = load_experiment(path)

    assert loaded.name == "e99"
    assert loaded.seeds == (3, 5)
    assert list(loaded.variants) == [
        "temp_standard",
        "wind_standard",
        "temp_minmax",
        "wind_minmax",
        "temp_huber",
    ]
    assert loaded.variants["temp_minmax"].features.normalization == "minmax"
    assert loaded.variants["temp_standard"].features.normalization == "standard"
    huber = loaded.variants["temp_huber"]
    assert (huber.loss.temperature, huber.loss.huber_delta) == ("huber", 1)
    # Other values come from the base file and from the common sections.
    assert huber.training.batch_size == 64
    assert {c.training.max_epochs for c in loaded.variants.values()} == {7}


def test_variant_can_change_task_and_model(tmp_path) -> None:
    path = write(
        tmp_path,
        experiment("""
            [[variants]]
            name = "both"
            tasks = ["temp"]
            target = { task = "multitask" }
            model = { type = "multitask", head_sizes = [] }
            training = { wind_weight = 0.5 }
        """),
    )

    variants = load_experiment(path).variants

    assert list(variants) == ["multitask_both"]
    assert variants["multitask_both"].loss.wind_weight == 0.5


@pytest.mark.parametrize(
    "sections",
    [
        {"target": {"task": "wind"}},
        {
            "data": {"variables": ["temp_mean"], "aggregation": "blocks"},
            "target": {"task": "temp", "temperature": "delta"},
            "model": {"type": "blocks", "encoder_sizes": [4]},
            "training": {"loss": "huber", "huber_delta": 0.5},
        },
        {
            "target": {"task": "wind", "skipped_day": ["temp_mean"]},
            "model": {"type": "two_stage", "first_sizes": [8], "mode": "joint"},
            "training": {"skipped_day_weight": 0.3},
        },
        {
            "target": {"task": "multitask"},
            "model": {"type": "multitask", "head_sizes": [8]},
            "training": {"wind_weight": 2.0},
        },
    ],
)
def test_resolved_configuration_can_be_read_back(sections) -> None:
    config = RunConfig.from_dict(sections)

    resolved = config.to_dict()

    assert RunConfig.from_dict(resolved) == config
    for name, values in sections.items():
        assert resolved[name] | values == resolved[name]


@pytest.mark.parametrize(
    ("sections", "message"),
    [
        ({"target": {}}, "target.task is required"),
        ({"target": {"task": "rain"}}, "Unknown task"),
        ({"optimizer": {}}, "Unknown section 'optimizer'"),
        ({"training": {"learning_rat": 0.1}}, "Unknown key training.learning_rat"),
        ({"training": {"batch_size": "256"}}, "batch_size must be an integer"),
        ({"training": {"batch_size": True}}, "batch_size must be an integer"),
        ({"training": {"loss": "bce"}}, "'bce' cannot be used for task 'temp'"),
        ({"training": {"wind_weight": 1.0}}, "applies to task 'multitask' only"),
        ({"training": {"skipped_day_weight": 1.0}}, "applies to 'two_stage' only"),
        ({"data": {"normalization": "log"}}, "Unknown normalization"),
        ({"data": {"variables": ["rain"]}}, "Invalid input variables"),
        ({"data": {"aggregation": "blocks"}}, "'blocks' have to be used together"),
        ({"model": {"type": "blocks"}}, "encoder_sizes is required"),
        ({"model": {"encoder_sizes": [4]}}, "encoder_sizes does not apply"),
        ({"model": {"hidden_sizes": [0]}}, "must be positive"),
        ({"model": {"type": "cnn"}}, "Unknown model type"),
        (
            {"model": {"type": "two_stage", "first_sizes": [4], "mode": "joint"}},
            "needs target.skipped_day",
        ),
        (
            {"model": {"type": "multitask", "head_sizes": []}},
            "'multitask' have to be used together",
        ),
    ],
)
def test_invalid_values_are_rejected(sections, message) -> None:
    with pytest.raises(ValueError, match=message):
        RunConfig.from_dict({"target": {"task": "temp"}} | sections)


def test_wind_task_rejects_temperature_options() -> None:
    target = {"task": "wind", "temperature": "delta"}

    with pytest.raises(ValueError, match="no effect for task 'wind'"):
        RunConfig.from_dict({"target": target})
    with pytest.raises(ValueError, match="'mse' cannot be used"):
        RunConfig.from_dict({"target": {"task": "wind"}, "training": {"loss": "mse"}})


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[experiment]\nseeds = [1]", "experiment.name is required"),
        ('[experiment]\nname = "a/b"', "Invalid name"),
        ("[experiment", "experiment.toml"),
        (experiment("[[variants]]\ntasks = ['temp']"), "every variant needs a name"),
        (experiment("seeds = [1, 1]"), "seeds must be different"),
        (experiment("epochs = 3"), "Unknown key experiment.epochs"),
        (
            experiment("[[variants]]\nname = 'a'\n[[variants]]\nname = 'a'"),
            "'temp_a' is defined more than once",
        ),
        (
            experiment("[[variants]]\nname = 'a'\ntasks = ['rain']"),
            "no base file has one of the tasks",
        ),
        (
            experiment("[[variants]]\nname = 'a'\ndata = { scaling = 'x' }"),
            "variant 'a': Unknown key data.scaling",
        ),
        (experiment("", bases='["experiment.toml"]'), "cannot have variants"),
    ],
)
def test_invalid_experiment_files_are_rejected(tmp_path, content, message) -> None:
    with pytest.raises(ValueError, match=message):
        load_experiment(write(tmp_path, content))
