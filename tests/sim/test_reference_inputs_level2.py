"""The scripted commanders of level 2 do what the commander's own inputs tell them to do, in orders that it can give.

A learned commander passes its stage when it does as well as the scripted one (`level2stage.LEVEL2`). So the scripted
one may read nothing that the network does not get, and its orders must be in the network's own heads."""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.level2env import CommanderObs, _scripted_orders
from mapgen.sim.level2policy import decode_orders, encode_orders, features
from mapgen.sim.level2stage import _defend_orders, defend_tables
from mapgen.sim.ordercontract import GOAL_HOLD
from tests.sim.test_level2_cache import CACHE, SPAWN, _env, _sim
from tests.sim.test_reference_inputs import _read_beyond_the_inputs

ROUNDS = 64
# An area that is neither the objective's nor the place for a new kit.
ELSEWHERE = next(a.id for a in _sim().areas if a.id not in (CACHE, SPAWN))


@functools.cache
def _known() -> tuple[CommanderObs, Any]:
    """Rounds of the cache stage with bots in either place, with and without items, throws and charges, and the key."""
    env = _env()
    obs = env.observation()
    draw = np.random.default_rng(5)
    many = jax.tree.map(lambda x: jnp.repeat(x[:1], ROUNDS, axis=0), obs._replace(key=None))
    bots = many.alive.shape

    def pick(shape: tuple[int, ...], *values: int) -> Any:
        return jnp.asarray(draw.choice(values, shape), jnp.int32)

    many = many._replace(
        alive=jnp.asarray(draw.random(bots) < 0.8),
        area=pick(bots, CACHE, SPAWN, ELSEWHERE),
        position=jnp.asarray(draw.normal(size=(*bots, 3)) * 500.0, jnp.float32),
        kit_report=jnp.asarray(draw.integers(0, 2, many.kit_report.shape), many.kit_report.dtype),
        thrown=pick(bots, 0, 0, 0, *(1 << k for k in range(8))),
        utility_status=pick(bots, 0, 1, 2),
        counterattack=jnp.asarray(draw.random(ROUNDS) < 0.5),
        time=jnp.asarray(draw.random(ROUNDS) * 300.0, jnp.float32),
    )
    return many, jax.random.split(jax.random.key(2), ROUNDS)


def _scripted(side: str) -> Any:
    env = _env()
    if side == "attack":
        return lambda obs: _scripted_orders(env.tables, obs, env.config.scripted)
    held = defend_tables(env.sim_map, env.config.scripted)
    return lambda obs: _defend_orders(held, obs, env.config.scripted.rotate_seconds)


@pytest.mark.parametrize("side", ["attack", "defend"])
def test_a_scripted_commander_reads_only_what_the_network_reads(side: str) -> None:
    obs, keys = _known()
    play = _scripted(side)
    read = _read_beyond_the_inputs(
        lambda o: play(o._replace(key=keys)), lambda o: features(o, 100.0), obs, hidden_leaves=1
    )
    # The network reads of `area` only whether it is known. The area of a bot is the area of its reported position,
    # which the network reads, so this is no hidden knowledge.
    assert set(read) <= {".area"}


@pytest.mark.parametrize("side", ["attack", "defend"])
def test_the_network_can_give_every_order_of_the_scripted_commander(side: str) -> None:
    env = _env()
    obs, keys = _known()
    orders = _scripted(side)(obs._replace(key=keys))
    said = decode_orders(encode_orders(orders, env.tables, obs), env.tables, obs)
    if side == "attack":
        # The hold where a bot stands, on an area that is neither the objective's nor the place for a new kit.
        stands = (orders.goal_kind == GOAL_HOLD) & (orders.area == obs.area) & (obs.area == ELSEWHERE)
        assert stands.any()
    wrong = [
        name
        for name, mine, theirs in zip(orders._fields, orders, said, strict=True)
        if not np.array_equal(mine, theirs)
    ]
    assert wrong == []
