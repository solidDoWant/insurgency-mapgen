"""A saved checkpoint of each stage starts the next run from the same weights, and a training step runs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import numpy as np
import pytest

from tests.sim import test_aimexam, test_grenadeexam, test_shootexam


@pytest.mark.parametrize(
    "environment",
    [test_aimexam._environment, test_shootexam._environment, test_grenadeexam._environment],
    ids=["aim", "shoot", "grenade"],
)
def test_a_saved_checkpoint_starts_the_next_run(environment: Callable[[], Any]) -> None:
    env = environment()
    state = env.step(env.start(None), 0)
    assert state.step == 1
    again = env.start(env.save(state))
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(np.array_equal(a, b)), again.params, state.params))
