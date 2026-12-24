"""Information that identifies the program version and the environment of a run."""

import platform
import random
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from weather_mlp.windows import SPLIT_RANGES

RECORDED_PACKAGES = ("weather-mlp", "numpy", "pandas", "torch")


def set_seed(seed: int) -> None:
    """Seed all random number generators that are not passed explicitly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _git(*args: str) -> str | None:
    """Return the output of a git command run in the source tree, if possible."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def run_metadata(seed: int | None) -> dict:
    """Describe a run: seed, program version, environment and data split.

    ``seed`` is None for deterministic models. ``git_dirty`` tells whether the
    source tree had uncommitted changes, in which case the commit hash alone
    does not identify the code. Git fields are None outside a repository.
    """
    status = _git("status", "--porcelain")
    return {
        "seed": seed,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in RECORDED_PACKAGES},
        "split_ranges": {
            name: [str(start.date()), str(end.date())]
            for name, (start, end) in SPLIT_RANGES.items()
        },
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
