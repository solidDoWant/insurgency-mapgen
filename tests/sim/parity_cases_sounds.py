"""What a player hears of an enemy: its steps, and a round that passes. The parity guard compares the levels
(see `test_parity_guard.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import fireperception
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import JaxEngagement, device_tree
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED, WALK_SPEED
from tests.sim import parity_world as world
from tests.sim.parity_world import FLOOR_START

# The learner makes the sound and the other one listens.
MAKER, LISTENER = 0, 1
GAITS: Final = (WALK_SPEED, RUN_SPEED, SPRINT_SPEED)
# How far off the listener stands from the walker, and from the way of the round (units).
AWAY: Final = np.arange(20.0, 6000.0, 20.0)
ASIDE: Final = np.arange(5.0, 400.0, 5.0)
_TICK: Final = 50


def _env(level: str) -> Any:
    if level == "level1":
        return world.level1_env(world.yard(), FLOOR_START, footsteps=True)
    return world.level2_env(world.yard(), FLOOR_START, FLOOR_START)


def _told(level: str, field: str, changes: Callable[[Any], tuple[Any, dict[str, Any], Any]], values: Any) -> Any:
    """`field` of the listener after one tick, for each of `values`: the world's own policies perceive it.

    `changes` gives, for a value, the place of the listener, what else is so in the round and the maker's speed along
    y. Nobody fires by itself or has an order."""
    env = _env(level)
    batch, tick = env.batch, jnp.int32(_TICK)
    engagement = next(i for i, hook in enumerate(batch.hooks) if isinstance(hook, JaxEngagement))
    mover = next(i for i, hook in enumerate(batch.hooks) if hasattr(hook, "policies"))
    policies: Any = batch.hooks[mover].policies
    team = next(team for team, players in policies._players.items() if LISTENER in players)
    slot = list(policies._players[team]).index(LISTENER)
    core, *own = (
        {name: jnp.asarray(leaf[0]) for name, leaf in device_tree(state).items()}
        for state in (batch.state, batch.hook_state[engagement], batch.hook_state[mover])
    )
    no = jnp.zeros(2, jnp.bool_)

    def told(value: Any) -> Any:
        listener, more, speed = changes(value)
        places = jnp.stack([jnp.asarray(FLOOR_START, jnp.float32), listener])
        now = core | {
            "positions": places,
            "shot_from": places,
            "eye_z": places[:, 2],
            "area_index": jnp.asarray(batch.area_at(places)).astype(jnp.int32),
            "health": jnp.full(2, world.UNHURT, jnp.float32),
            "alive": jnp.ones(2, jnp.bool_),
            "round_over": jnp.bool_(False),
            "own_trigger": no,
            "fire_hold": no,
            "climbing": no,
            "view": jnp.zeros((2, 2), jnp.float32),
        }
        key = jax.random.key(0)
        now, sight = batch._sight(now, tick)
        now, _ = batch.hooks[engagement].tick(batch, now, own[0], sight=sight, key=key, tick=tick)
        before = places.at[MAKER, 1].add(-speed * TICK)
        held = {**own[1], "perceived.view_from": before}
        seen = policies._perceive_fire(batch, {**now, **more}, held, sight=sight, key=key, tick=tick)
        return seen[f"{field}.{team}"][slot]

    return np.asarray(jax.jit(jax.vmap(told))(jnp.asarray(values, jnp.float32)))


def step_heard(level: str) -> np.ndarray[Any, Any]:
    """How far off, in the open, an enemy that walks, runs and sprints is last heard (units; 0: never)."""

    def walker(value: Any) -> tuple[Any, dict[str, Any], Any]:
        return jnp.asarray(FLOOR_START, jnp.float32).at[0].add(value[0]), {}, value[1]

    grid = np.asarray([(away, speed) for speed in GAITS for away in AWAY])
    heard = ~np.isnan(_told(level, "steps.time", walker, grid)[:, MAKER]).reshape(len(GAITS), len(AWAY))
    return np.where(heard, AWAY, 0.0).max(axis=1)


def round_passes(level: str) -> float:
    """How far beside the way of a round a player still hears it pass (units). The round flies along x, and the
    listener stands 500 units down its way."""
    start = jnp.asarray(FLOOR_START, jnp.float32)

    def shot(aside: Any) -> tuple[Any, dict[str, Any], Any]:
        ends = jnp.full((2, 3), jnp.nan, jnp.float32).at[MAKER].set(start.at[0].add(1000.0))
        fired = {"fired_at": jnp.asarray([LISTENER, -1], jnp.int32), "shot_end": ends}
        return start + jnp.stack([jnp.float32(500.0), aside, jnp.float32(0.0)]), fired, 0.0

    kinds = _told(level, "perceived.seen_fire_kind", shot, ASIDE)
    heard = (kinds == fireperception.NEAR_MISS).any(axis=1)
    return float(np.where(heard, ASIDE, 0.0).max())


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "step_heard": (step_heard, 0.0),
    "round_passes": (round_passes, 0.0),
}
# Level 0 has no hearing.
NO_LEVEL_0: tuple[str, ...] = ("step_heard", "round_passes")
NO_LEVEL_2: dict[str, str] = {}
