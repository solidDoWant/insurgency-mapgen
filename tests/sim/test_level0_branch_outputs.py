"""The branches of a level-0 step return only a few bytes per episode.

On a GPU, a branch (`lax.cond`) writes its results to new buffers: a branch that returned the whole state copied
every array of it on every step, which made the aim stage's rollout a fifth slower. The step's jaxpr shows each
branch and its results, so this check needs no GPU or timer.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest
from jax.extend import core as jcore

from mapgen.sim.level0env import reset, scripted_policy, step
from tests.sim.test_level0_device_loops import CONFIG

BATCH = 8
# The bots' places (2 x 3 floats) and whether the target is in sight: 25 bytes per episode.
MOST_BYTES_PER_EPISODE = 32


def _branch_results(jaxpr: Any) -> Iterator[int]:
    """The bytes each `cond` in `jaxpr` (and the jaxprs inside it) returns."""
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "cond":
            yield sum(int(np.prod(v.aval.shape)) * v.aval.dtype.itemsize for v in eqn.outvars)
        for sub in jcore.jaxprs_in_params(eqn.params):
            yield from _branch_results(sub)


@pytest.mark.parametrize("with_target", [True, False], ids=["target", "parked"])
def test_no_branch_of_a_level0_step_returns_more_than_a_few_bytes_per_episode(with_target: bool) -> None:
    config = replace(CONFIG, batch=BATCH, with_target=with_target)
    state, obs = reset(jax.random.key(0), config)
    action = scripted_policy(obs, jax.random.key(1))
    results = list(_branch_results(jax.make_jaxpr(step)(state, action).jaxpr))
    assert results, "the step has no branch left to check"
    assert max(results) <= MOST_BYTES_PER_EPISODE * BATCH
