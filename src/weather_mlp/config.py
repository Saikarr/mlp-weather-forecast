"""Configuration of experiments read from TOML files.

A configuration has four sections: ``data``, ``target``, ``model`` and
``training``. An experiment file adds the section ``experiment`` and may list
variants. Every variant changes selected values of one or more base files:

    [experiment]
    name = "e01_losses"
    bases = ["../base_temp.toml"]

    [[variants]]
    name = "huber_1"
    training = { loss = "huber", huber_delta = 1.0 }
"""

import re
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from weather_mlp.daily import DEFAULT_MIN_HOURS
from weather_mlp.features import FeatureConfig
from weather_mlp.losses import LossConfig
from weather_mlp.models import ModelConfig
from weather_mlp.training import TrainingConfig

DEFAULT_SEEDS = (0, 1, 2, 3, 4)
TASKS = ("temp", "wind", "multitask")
WIND_LOSS = "bce"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_list_of(check: Callable[[object], bool]) -> Callable[[object], bool]:
    return lambda value: isinstance(value, list) and all(map(check, value))


# Description of a type -> function that recognizes its values.
TYPES = {
    "a string": lambda value: isinstance(value, str),
    "an integer": _is_int,
    "a number": lambda value: _is_int(value) or isinstance(value, float),
    "a list of strings": _is_list_of(lambda value: isinstance(value, str)),
    "a list of integers": _is_list_of(_is_int),
}

SECTIONS = {
    "data": {
        "min_hours": "an integer",
        "variables": "a list of strings",
        "aggregation": "a string",
        "normalization": "a string",
        "city_encoding": "a string",
    },
    "target": {
        "task": "a string",
        "temperature": "a string",
        "skipped_day": "a list of strings",
    },
    "model": {
        "type": "a string",
        "hidden_sizes": "a list of integers",
        "encoder_sizes": "a list of integers",
        "head_sizes": "a list of integers",
        "first_sizes": "a list of integers",
        "mode": "a string",
    },
    "training": {
        "loss": "a string",
        "huber_delta": "a number",
        "wind_weight": "a number",
        "skipped_day_weight": "a number",
        "learning_rate": "a number",
        "weight_decay": "a number",
        "batch_size": "an integer",
        "max_epochs": "an integer",
        "patience": "an integer",
        "monitor": "a string",
    },
}
EXPERIMENT_KEYS = {
    "name": "a string",
    "seeds": "a list of integers",
    "bases": "a list of strings",
}
VARIANT_KEYS = {"name": "a string", "tasks": "a list of strings"}


@dataclass(frozen=True)
class RunConfig:
    """Everything that defines a training run except for the seed.

    ``task`` is ``temp``, ``wind`` or ``multitask``. Windows are limited to those
    with a complete day ``X`` when ``features.skipped_day`` is not empty.
    """

    task: str
    features: FeatureConfig = FeatureConfig()
    min_hours: int = DEFAULT_MIN_HOURS
    model: ModelConfig = ModelConfig()
    loss: LossConfig = LossConfig()
    training: TrainingConfig = TrainingConfig()

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"Unknown task: {self.task!r}, expected one of {TASKS}")
        if (self.task == "multitask") != (self.model.type == "multitask"):
            raise ValueError("Task and model type 'multitask' have to be used together")
        if (self.features.aggregation == "blocks") != (self.model.type == "blocks"):
            raise ValueError(
                "Aggregation and model type 'blocks' have to be used together"
            )
        if self.model.type == "two_stage" and not self.features.skipped_day:
            raise ValueError("Model 'two_stage' needs target.skipped_day")

    @classmethod
    def from_dict(cls, sections: dict[str, dict]) -> "RunConfig":
        """Create a configuration from the sections of a TOML file."""
        _check_sections(sections)
        data, target, model, training = (
            {
                key: tuple(value) if isinstance(value, list) else value
                for key, value in sections.get(name, {}).items()
            }
            for name in SECTIONS
        )
        if "task" not in target:
            raise ValueError("target.task is required")
        task = target["task"]
        _check_applicable(task, model.get("type", "mlp"), target, training)

        loss = {
            field.name: training.pop(field.name)
            for field in fields(LossConfig)
            if field.name in training
        }
        name = training.pop("loss", WIND_LOSS if task == "wind" else "mse")
        if (name == WIND_LOSS) != (task == "wind"):
            raise ValueError(f"Loss {name!r} cannot be used for task {task!r}")
        if name != WIND_LOSS:
            loss["temperature"] = name

        min_hours = data.pop("min_hours", DEFAULT_MIN_HOURS)
        if "temperature" in target:
            data["temperature_target"] = target["temperature"]
        return cls(
            task=task,
            features=FeatureConfig(**data, skipped_day=target.get("skipped_day", ())),
            min_hours=min_hours,
            model=ModelConfig(**model),
            loss=LossConfig(**loss),
            training=TrainingConfig(**training),
        )

    def to_dict(self) -> dict[str, dict]:
        """Return all values that apply to this configuration, also the defaults."""
        features = asdict(self.features)
        target = {
            "task": self.task,
            "temperature": features.pop("temperature_target"),
            "skipped_day": features.pop("skipped_day"),
        }
        loss = asdict(self.loss)
        name = loss.pop("temperature")
        if self.task == "wind":
            name = WIND_LOSS
            del target["temperature"]
        if self.task != "multitask":
            del loss["wind_weight"]
        if self.model.type != "two_stage":
            del loss["skipped_day_weight"]
        sections = {
            "data": {"min_hours": self.min_hours, **features},
            "target": target,
            "model": asdict(self.model),
            "training": {"loss": name, **loss, **asdict(self.training)},
        }
        return {
            section: {
                key: list(value) if isinstance(value, tuple) else value
                for key, value in values.items()
                if value is not None
            }
            for section, values in sections.items()
        }


@dataclass(frozen=True)
class Experiment:
    """Named set of configurations, each trained once for every seed."""

    name: str
    seeds: tuple[int, ...]
    variants: dict[str, RunConfig]


def load_experiment(path: Path) -> Experiment:
    """Read an experiment file or a single base file.

    Names of variants are preceded by their task, for example ``temp_huber_1``.
    A file without variants describes one variant called ``base``. ``tasks``
    limits a variant to the base files of the given tasks.
    """
    path = Path(path)
    content = _read(path)
    header = content.pop("experiment", {})
    _check_keys("experiment", header, EXPERIMENT_KEYS)
    overrides = content.pop("variants", [{"name": "base"}])
    if "name" not in header:
        raise ValueError(f"{path}: experiment.name is required")
    _check_name(header["name"])

    bases = [{}]
    if "bases" in header:
        bases = [_read_base(path.parent / base) for base in header["bases"]]
    seeds = tuple(header.get("seeds", DEFAULT_SEEDS))
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError(f"{path}: seeds must be different non-negative integers")

    variants = {}
    for override in overrides:
        sections = dict(override)
        limits = {key: sections.pop(key) for key in VARIANT_KEYS if key in sections}
        _check_keys("variants", limits, VARIANT_KEYS)
        if "name" not in limits:
            raise ValueError(f"{path}: every variant needs a name")
        _check_name(limits["name"])

        created = []
        for base in bases:
            try:
                common = _merge(base, content)
                task = common.get("target", {}).get("task")
                if task not in limits.get("tasks", [task]):
                    continue
                config = RunConfig.from_dict(_merge(common, sections))
            except ValueError as error:
                raise ValueError(
                    f"{path}, variant {limits['name']!r}: {error}"
                ) from error
            created.append((f"{config.task}_{limits['name']}", config))
        if not created:
            raise ValueError(
                f"{path}, variant {limits['name']!r}: no base file has one of the "
                f"tasks {limits['tasks']}"
            )
        for name, config in created:
            if name in variants:
                raise ValueError(f"{path}: variant {name!r} is defined more than once")
            variants[name] = config
    return Experiment(header["name"], seeds, variants)


def _read(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ValueError(f"{path}: {error}") from error


def _read_base(path: Path) -> dict:
    content = _read(path)
    if "variants" in content or "bases" in content.get("experiment", {}):
        raise ValueError(f"{path}: a base file cannot have variants or other bases")
    content.pop("experiment", None)
    return content


def _merge(base: dict[str, dict], override: dict[str, dict]) -> dict[str, dict]:
    """Return the sections of ``base`` with single values replaced."""
    _check_sections(override)
    return {
        name: {**base.get(name, {}), **override.get(name, {})}
        for name in SECTIONS
        if name in base or name in override
    }


def _check_name(name: str) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", name):
        raise ValueError(
            f"Invalid name {name!r}: use lowercase letters, digits, '_', '-' and '.'"
        )


def _check_sections(sections: dict) -> None:
    for name, values in sections.items():
        if name not in SECTIONS or not isinstance(values, dict):
            raise ValueError(
                f"Unknown section {name!r}, expected one of {list(SECTIONS)}"
            )
        _check_keys(name, values, SECTIONS[name])


def _check_keys(section: str, values: dict, allowed: dict[str, str]) -> None:
    for key, value in values.items():
        if key not in allowed:
            raise ValueError(
                f"Unknown key {section}.{key}, expected one of {list(allowed)}"
            )
        if not TYPES[allowed[key]](value):
            raise ValueError(f"{section}.{key} must be {allowed[key]}, got {value!r}")


def _check_applicable(task: str, model: str, target: dict, training: dict) -> None:
    """Reject values that would have no effect."""
    if task == "wind" and "temperature" in target:
        raise ValueError("target.temperature has no effect for task 'wind'")
    if task != "multitask" and "wind_weight" in training:
        raise ValueError("training.wind_weight applies to task 'multitask' only")
    if model != "two_stage" and "skipped_day_weight" in training:
        raise ValueError("training.skipped_day_weight applies to 'two_stage' only")
