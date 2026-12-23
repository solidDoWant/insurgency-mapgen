"""The scripted benchmark of level 1 reads nothing that the level-1 network does not get.

Every field of the observation reaches the network or a mask, except those that only the host reads
(`test_level1_input_fields`). So the benchmark's orders must not follow from one of those."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.level1env import Level1Env, Observation
from mapgen.sim.level1policy import ScriptedLevel1Policy
from tests.sim import test_level1_cache, test_level1_input_fields

# Not looked at here, as the network has what they say: `area` is the area of the bot's own position, `area_ids` names
# the rows that the network chooses from, and `time` only counts the benchmark's wait for the item it threw.
DERIVED = {"area", "area_ids", "time"}
HIDDEN = sorted(test_level1_input_fields.HOST_ONLY - DERIVED)


def _played(env: Level1Env, obs: Observation, cache: bool) -> list[np.ndarray[Any, Any]]:
    """What a fresh benchmark orders: the goals, and the throws where it orders one."""
    action = ScriptedLevel1Policy(env, attacks_cache=cache)(obs)
    orders = action.orders
    assert orders is not None
    only = np.asarray(orders.throw_only)
    throws = [np.where(only, np.asarray(x), -1) for x in (orders.throw_kind, orders.throw_area)]
    given = (
        action.kind,
        action.area,
        action.point,
        action.waypoints,
        action.urgency,
        orders.active,
        orders.detonate,
        orders.plant,
    )
    return [np.asarray(x) for x in (*given, only, *throws) if x is not None]


def _another(value: Any) -> Any:
    def one(x: Any) -> Any:
        x = jnp.asarray(x)
        return ~x if x.dtype == jnp.bool_ else x + 1

    return jax.tree.map(one, value)


@pytest.mark.parametrize("cache", [False, True])
def test_the_benchmark_orders_the_same_whatever_only_the_host_reads(cache: bool) -> None:
    env = test_level1_cache._env() if cache else test_level1_input_fields._full()
    obs = env.observation()
    before = _played(env, obs, cache)
    changed = []
    for name in HIDDEN:
        value = getattr(obs, name)
        if value is None:
            continue
        after = _played(env, obs._replace(**{name: _another(value)}), cache)
        if not all(np.array_equal(a, b) for a, b in zip(before, after, strict=True)):
            changed.append(name)
    assert changed == []
    # The check sees a change of an order.
    moved = _played(env, obs._replace(position=obs.position + 5000.0, order_kind=None, alive=~obs.alive), cache)
    assert cache is False or not all(np.array_equal(a, b) for a, b in zip(before, moved, strict=True))
