import json
import random

import numpy as np
import torch

from weather_mlp.reproducibility import run_metadata, set_seed


def draw() -> tuple[float, float, float]:
    return random.random(), np.random.rand(), torch.rand(1).item()


def test_seed_controls_all_generators() -> None:
    set_seed(5)
    first = draw()
    set_seed(5)
    second = draw()
    set_seed(6)
    third = draw()

    assert first == second
    assert all(a != b for a, b in zip(first, third, strict=True))


def test_run_metadata_identifies_program_and_data_split() -> None:
    meta = run_metadata(seed=7)

    assert meta["seed"] == 7
    assert set(meta["packages"]) == {"weather-mlp", "numpy", "pandas", "torch"}
    assert meta["split_ranges"]["val"] == ["2015-12-01", "2016-11-30"]
    assert json.loads(json.dumps(meta)) == meta
    assert meta["git_commit"] is None or len(meta["git_commit"]) == 40
