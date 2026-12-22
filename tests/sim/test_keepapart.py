"""A stock bot's move is pushed away from the teammates near it."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.jaxplay import ATTACK, DEFEND, spawn_agents
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.jaxstock import stock_policies
from mapgen.sim.keepapart import PUSH, push_of, pushed
from tests.sim.jax_support import corridor_map
from tests.sim.support import on_motor

DT = 0.1


def _push(*others: tuple[float, float, float], living: Any = True) -> np.ndarray[Any, Any]:
    at = jnp.zeros((1, 3))
    result = push_of(at, jnp.asarray(others), jnp.broadcast_to(jnp.asarray(living), (1, len(others))))
    return np.asarray(result)[0]


def test_the_push_is_fifty_units_a_second_away_from_the_teammates_within_reach() -> None:
    np.testing.assert_allclose(_push((40.0, 0.0, 0.0)), [-50.0, 0.0], atol=1e-4)
    # As strong for one far away as for one near: only the direction is weighed.
    np.testing.assert_allclose(_push((71.0, 0.0, 0.0)), [-50.0, 0.0], atol=1e-4)
    np.testing.assert_array_equal(_push((73.0, 0.0, 0.0)), [0.0, 0.0])
    np.testing.assert_array_equal(_push((40.0, 0.0, 0.0), living=False), [0.0, 0.0])
    # Weights 1/2 (36 of 72 units) and 1/4 (54): the direction is (-2, -1).
    both = _push((36.0, 0.0, 0.0), (0.0, 54.0, 0.0))
    np.testing.assert_allclose(both, [-50.0 * 2 / 5**0.5, -50.0 / 5**0.5], atol=1e-3)


def _moved(goal: float | None, push: tuple[float, float]) -> tuple[Any, np.ndarray[Any, Any]]:
    walk_to = jnp.asarray([[goal or 0.0, 0.0, 0.0]])
    intents, to = pushed(
        idle_intents(1), jnp.zeros((1, 3)), walk_to, jnp.asarray([goal is not None]), jnp.asarray([push]), 200.0, DT
    )
    return intents, np.asarray(to)[0]


def test_a_walking_bot_heads_aside_and_a_standing_one_drifts() -> None:
    intents, to = _moved(400.0, (0.0, PUSH))
    # 200 ahead and 50 to the side a second.
    assert to[1] / to[0] == pytest.approx(0.25)
    assert not bool(intents.has_move_point[0])
    intents, _ = _moved(None, (0.0, PUSH))
    assert bool(intents.has_move_point[0])
    np.testing.assert_allclose(np.asarray(intents.move_point)[0], [0.0, PUSH * DT, 0.0], atol=1e-5)
    assert float(intents.speed[0]) == PUSH
    intents, to = _moved(400.0, (0.0, 0.0))
    np.testing.assert_array_equal(to, [400.0, 0.0, 0.0])
    assert not bool(intents.has_move_point[0])


@pytest.mark.parametrize("stock", [True, False])
def test_only_the_stock_bots_of_a_round_are_pushed(stock: bool) -> None:
    sim = corridor_map()
    build = stock_policies if stock else scripted_policies
    motor = on_motor(build(sim, attackers=ATTACK, defenders=DEFEND), (ATTACK, DEFEND))
    hooks = (motor, JaxCheckpointRules(sim))
    JaxBatch(sim, spawn_agents(sim, 2, 2), seed=1, rounds=1, time_limit=5.0, hooks=hooks)
    if not stock:
        assert motor._stock_mates is None
        return
    mates = np.asarray(motor._stock_mates)
    # The two defenders are stock bots and mates of each other; the attackers are ours.
    np.testing.assert_array_equal(np.argwhere(mates), [[2, 3], [3, 2]])
