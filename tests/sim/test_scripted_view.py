"""A scripted bot of level 1 turns to its enemy, whatever the learners do with their own views."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.level0order import to_intents
from tests.sim import parity_world as world


def test_a_scripted_opponent_turns_to_a_learner_that_turns_its_own_view() -> None:
    def hold_view(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
        del params, own
        return to_intents(order)._replace(view_change=jnp.zeros(2, jnp.float32)), carry

    source = world.yard(sees=True)
    env = world.level1_env(source, world.FLOOR_START, hold_view)
    stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    for _ in range(30):
        env.batch.state["health"] = np.full((1, 2), 1e6, np.float32)
        env.step(stay)
    learner, enemy = np.asarray(env.batch.state["positions"])[0]
    wanted = np.degrees(np.arctan2(learner[1] - enemy[1], learner[0] - enemy[0]))
    off = (float(np.asarray(env.batch.state["view"])[0, 1, 0]) - wanted + 180.0) % 360.0 - 180.0
    assert abs(off) < 5.0
