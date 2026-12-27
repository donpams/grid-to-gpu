"""The README must not describe a winner the model no longer picks, and the one-command run must find every step."""

from importlib import import_module

import pytest

import grid_to_gpu
from grid_to_gpu.readme import write


def test_readme_refuses_to_describe_a_different_winner():
    with pytest.raises(SystemExit, match="Rewrite the README"):
        write({"lead": "Omaha", "backup": "Memphis"}, None)


def test_every_pipeline_step_exists():
    assert all(callable(import_module(f"grid_to_gpu.{step}").main) for step in grid_to_gpu.STEPS)
