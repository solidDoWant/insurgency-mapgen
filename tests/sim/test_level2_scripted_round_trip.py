"""Every order that a scripted commander gives can be said by the learned commander's heads, for both sides: it is the
same order after `encode_orders` and `decode_orders`."""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxbatch import _axes_of, _side_by_side
from mapgen.sim.jaxscripted import AttackTables, choice_tables
from mapgen.sim.joined import Joined
from mapgen.sim.level2env import (
    KNOB_NAMES,
    KNOB_RANGES,
    CommanderObs,
    Level2Env,
    Orders,
    _commander_tables,
    scripted_commander,
)
from mapgen.sim.level2policy import (
    AREA_CHOICES,
    CACHE_AIM_SLOT,
    HEADS,
    HERE_SLOT,
    SHELTER_SLOT,
    decode_orders,
    encode_orders,
    head_columns,
    masks_of,
)
from mapgen.sim.level2stage import scripted_defend_commander
from mapgen.sim.map import SimMap, SimObjective
from mapgen.sim.ordercontract import GOAL_HOLD, GOAL_TAKE, UTILITY_NONE
from tests.sim.test_level2_cache import CACHE, SPAWN, _env, _sim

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
        key=jax.random.split(jax.random.key(seed), ROUNDS),
        round_key=jax.random.split(jax.random.key(seed), ROUNDS),
        kit_report=jnp.asarray(report, base.kit_report.dtype),
        thrown=jnp.asarray(rng.integers(0, 64, shape) * (rng.random(shape) < 0.5), jnp.int32),
        utility_status=jnp.asarray(rng.integers(0, 4, shape) * (rng.random(shape) < 0.1), jnp.int32),
        takes_cache=jnp.asarray(env._is_cache[stage]),
    )


def _lost(env: Level2Env, obs: CommanderObs, orders: Orders, tables: AttackTables) -> dict[str, int]:
    """For each field of the orders, how many of them encode and decode changes."""
    back = decode_orders(encode_orders(orders, tables, obs), tables, obs)
    lost = {n: int((np.asarray(getattr(back, n)) != np.asarray(getattr(orders, n))).sum()) for n in Orders._fields}
    return {name: count for name, count in lost.items() if count}


def _away(env: Level2Env) -> AttackTables:
    """Tables in which every branch of the attackers' script names an area of its own kind: a bot reaches the cache from
    any area (so it stops where it stands, far from the objective too), the choices have no hold positions, and the
    place away from a charge is neither a place of the stage nor the one for a new kit, and neither is the area that
    a throw at the cache goes to."""
    tables = env.tables
    assert tables.choices is not None
    assert tables.shelter is not None
    assert tables.cache_reach is not None
    near = choice_tables(env.sim_map, replace(env.config.scripted, hold_radius=0.0), tables)
    named = {int(a) for t in (near.places, tables.resupply) for a in np.asarray(t).ravel()}
    far = next(a.id for a in env.sim_map.areas if a.id not in named)
    tables = tables._replace(
        shelter=jnp.full_like(tables.shelter, far),
        cache_reach=jnp.ones_like(tables.cache_reach),
        cache_aim=jnp.full_like(tables.shelter, far),
    )
    return tables._replace(choices=choice_tables(env.sim_map, replace(env.config.scripted, hold_radius=0.0), tables))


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
    throws = np.asarray(encode_orders(orders, tables, obs))[..., head_columns()["utility_area"]]
    assert (throws == CACHE_AIM_SLOT).any()


def test_every_order_of_the_scripted_defenders_can_be_said() -> None:
    env = _env()
    obs = _many(env, 1, seed=1)
    orders = scripted_defend_commander(env.sim_map)(obs)
    assert _lost(env, obs, orders, env.tables) == {}
    goal = np.asarray(orders.goal_kind)
    assert (goal == GOAL_HOLD).any()
    assert (goal == GOAL_TAKE).any()
    # Without the hold positions among the choices, orders are lost.
    assert env.tables.choices is not None
    zone = np.asarray(env.tables.zone)
    places = np.full(env.tables.choices.places.shape, -1)
    places[:, : zone.shape[1]] = zone
    without = env.tables._replace(choices=env.tables.choices._replace(places=jnp.asarray(places, jnp.int32)))
    assert _lost(env, obs, orders, without).get("area", 0) > 0


def _two_stages() -> SimMap:
    """The fixture's map with a second stage, whose objective has two areas."""
    sim = _sim()
    first = sim.stages[0]
    assert first.objective is not None
    second = replace(first, index=1, objective=SimObjective("cache", first.objective.position, (CACHE, SPAWN)))
    return replace(sim, stages=(first, second))


def test_joined_tables_of_maps_of_other_sizes_give_each_map_its_own_choices() -> None:
    """Environments on different maps that play in one loop read their tables joined (`jaxbatch._side_by_side`): the
    maps here differ in their stages and in the areas of an objective."""
    env = _env()
    sims = [env.sim_map, _two_stages()]
    maps = [_commander_tables(sim, env.config.scripted) for sim in sims]
    maps = [m._replace(cache_aim=jnp.full(len(sim.stages), SPAWN)) for m, sim in zip(maps, sims, strict=True)]
    assert maps[0].zone.shape != maps[1].zone.shape
    base = _many(env, 0)
    rng = np.random.default_rng(3)
    seen = [
        base._replace(stage=jnp.asarray(rng.integers(0, len(sim.stages), ROUNDS), jnp.int32), key=None, round_key=None)
        for sim in sims
    ]
    drawn = [rng.integers(0, AREA_CHOICES if name == "area" else size, (2, ROUNDS, BOTS)) for name, size in HEADS]
    actions = jnp.asarray(np.stack(drawn, axis=-1), jnp.int32)

    def said(tables: AttackTables, obs: CommanderObs, classes: jax.Array) -> tuple[object, ...]:
        orders = decode_orders(classes, tables, obs)
        return masks_of(tables, obs), orders, encode_orders(orders, tables, obs)

    joined = jax.tree.map(lambda a, b: _side_by_side([a, b]), *maps)
    both = jax.tree.map(lambda *x: jnp.stack(x), *seen)
    axes = jax.tree.map(lambda x: _axes_of(x, True), joined, is_leaf=lambda x: isinstance(x, Joined))
    together = jax.vmap(said, in_axes=(axes, 0, 0))(joined, both, actions)
    for k, (tables, obs) in enumerate(zip(maps, seen, strict=True)):
        alone = jax.tree.leaves(said(tables, obs, actions[k]))
        for mine, theirs in zip(jax.tree.leaves(together), alone, strict=True):
            np.testing.assert_array_equal(mine[k], theirs)
