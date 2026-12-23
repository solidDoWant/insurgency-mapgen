"""Every order that a scripted commander gives can be said by the learned commander's heads, for both sides: it is the
same order after `encode_orders` and `decode_orders`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from test_level2_cache import _env

from mapgen.sim.jaxscripted import choice_tables
from mapgen.sim.level2env import (
    KNOB_NAMES,
    KNOB_RANGES,
    CommanderObs,
    Level2Env,
    Orders,
    scripted_commander,
)
from mapgen.sim.level2policy import HERE_SLOT, SHELTER_SLOT, decode_orders, encode_orders, head_columns
from mapgen.sim.level2stage import scripted_defend_commander
from mapgen.sim.ordercontract import GOAL_HOLD, GOAL_TAKE, UTILITY_NONE

ROUNDS = 3000
BOTS = 16


def _many(env: Level2Env, side: int, seed: int = 0) -> CommanderObs:
    """Observations of many rounds, with everything that the scripted commanders read drawn anew in each."""
    base = env.observation("attack")
    assert base.kit_report is not None
    rng = np.random.default_rng(seed)
    ids = np.asarray([-1, *(a.id for a in env.sim_map.areas)])
    shape = (ROUNDS, BOTS)
    knobs = np.stack([rng.uniform(*KNOB_RANGES[n], ROUNDS) for n in KNOB_NAMES], axis=-1)
    report = rng.integers(0, 2, (*shape, base.kit_report.shape[-1])) * (rng.random(shape) < 0.8)[..., None]
    stage = rng.integers(0, len(env.sim_map.stages), ROUNDS)
    return base._replace(
        time=jnp.asarray(rng.uniform(0.0, 600.0, ROUNDS), jnp.float32),
        stage=jnp.asarray(stage, jnp.int32),
        alive=jnp.asarray(rng.random(shape) < 0.8),
        area=jnp.asarray(rng.choice(ids, shape), jnp.int32),
        position=jnp.asarray(rng.uniform(-2000.0, 2000.0, (*shape, 3)), jnp.float32),
        counterattack=jnp.asarray(rng.random(ROUNDS) < 0.3),
        side=jnp.full(ROUNDS, side, jnp.float32),
        knobs=jnp.asarray(knobs, jnp.float32),
        settings=jnp.asarray(rng.random((ROUNDS, base.settings.shape[-1])), jnp.float32),
        key=jnp.repeat(base.key[:1], ROUNDS, axis=0) if seed < 0 else _keys(seed),
        kit_report=jnp.asarray(report, base.kit_report.dtype),
        thrown=jnp.asarray(rng.integers(0, 64, shape) * (rng.random(shape) < 0.5), jnp.int32),
        utility_status=jnp.asarray(rng.integers(0, 4, shape) * (rng.random(shape) < 0.1), jnp.int32),
        takes_cache=jnp.asarray(env._is_cache[stage]),
    )


def _keys(seed: int) -> jnp.ndarray:
    import jax  # noqa: PLC0415

    return jax.random.split(jax.random.key(seed), ROUNDS)


def _lost(env: Level2Env, obs: CommanderObs, orders: Orders, tables: object) -> dict[str, int]:
    """For each field of the orders, how many of them encode and decode changes."""
    back = decode_orders(encode_orders(orders, tables, obs), tables, obs)
    lost = {name: int((np.asarray(getattr(back, name)) != np.asarray(getattr(orders, name))).sum()) for name in Orders._fields}
    return {name: count for name, count in lost.items() if count}


def _away(env: Level2Env) -> object:
    """The tables with a place away from the charge that is neither a place for a new kit nor near the objective."""
    tables = env.tables
    assert tables.choices is not None and tables.shelter is not None
    named = {int(a) for a in np.asarray(tables.choices.places).ravel()} | {int(a) for a in np.asarray(tables.resupply).ravel()}
    far = next(a.id for a in env.sim_map.areas if a.id not in named)
    tables = tables._replace(shelter=jnp.full_like(tables.shelter, far))
    return tables._replace(choices=choice_tables(env.sim_map, env.config.scripted, tables))


def test_every_order_of_the_scripted_attackers_can_be_said() -> None:
    env = _env()
    tables = _away(env)
    obs = _many(env, 0)
    orders = scripted_commander(env.sim_map, tables=tables)(obs)
    assert _lost(env, obs, orders, tables) == {}
    # Every branch of the script gave an order: the walk to the objective, the throw, the stop where the bot stands,
    # the way back for a kit and the way out of the blast.
    area = np.asarray(orders.area)
    assert (np.asarray(orders.goal_kind) == GOAL_TAKE).any()
    assert (np.asarray(orders.utility) != UTILITY_NONE).any()
    assert ((np.asarray(orders.goal_kind) == GOAL_HOLD) & (area == np.asarray(obs.area))).any()
    assert (area == np.asarray(tables.resupply)[np.asarray(obs.stage), 0][:, None]).any()
    classes = np.asarray(encode_orders(orders, tables, obs))[..., head_columns()["area"]]
    assert (classes == SHELTER_SLOT).any()
    assert (classes == HERE_SLOT).any()


def test_every_order_of_the_scripted_defenders_can_be_said() -> None:
    env = _env()
    obs = _many(env, 1, seed=1)
    orders = scripted_defend_commander(env.sim_map)(obs)
    assert _lost(env, obs, orders, env.tables) == {}
    goal = np.asarray(orders.goal_kind)
    assert (goal == GOAL_HOLD).any() and (goal == GOAL_TAKE).any()
    # Without the hold positions among the choices, orders are lost.
    assert env.tables.choices is not None
    zone = np.asarray(env.tables.zone)
    places = np.full(env.tables.choices.places.shape, -1)
    places[:, : zone.shape[1]] = zone
    without = env.tables._replace(choices=env.tables.choices._replace(places=jnp.asarray(places, jnp.int32)))
    assert _lost(env, obs, orders, without).get("area", 0) > 0
