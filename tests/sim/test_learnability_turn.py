"""Turning onto an ordered point can be learned in the simulator, and the probe that says so can fail."""

from __future__ import annotations

import jax.numpy as jnp

from mapgen.sim import learnability, level0skills
from tests.sim.learnability_shared import assert_learnable


def test_turning_onto_an_ordered_point_is_learned_by_every_seed() -> None:
    assert_learnable("turn")


def test_a_bot_that_cannot_see_its_order_does_not_learn_to_turn() -> None:
    result = learnability.probe(
        level0skills.SKILLS["turn"], iterations=learnability.ITERATIONS["turn"], seeds=2, seen=jnp.zeros_like
    )
    found = learnability.failures(result, least_gain=learnability.LEAST_GAINS["turn"])
    assert [f.split(" gained")[0] for f in found] == ["seed 0", "seed 1"], learnability.report(result)
