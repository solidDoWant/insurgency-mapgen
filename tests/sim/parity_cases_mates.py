"""What a bot does with a teammate in its way. The parity guard compares the levels (see `test_parity_guard.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.level0hook import Level0Hook
from tests.sim import parity_world as world

# How far the enemy stands from the shooter, and the teammate, which steps `ASIDE` out of the line.
ENEMY, MATE, ASIDE = 180.0, 90.0, 70.0
# The gun is drawn after this many steps; then the teammate stands `STAY` steps in the line and as many beside it.
DRAWN, STAY = 60, 15


def held_fire(level: str, patch: pytest.MonkeyPatch) -> np.ndarray[Any, Any]:
    """Whether the first bot of a team fires in each step (`STAY` with its teammate between it and an enemy, then
    `STAY` with the teammate beside the line), its trigger held and its view on the enemy."""
    source = world.yard(sees=True)
    field = world.field_of(source)
    if level == "level1":
        env: Any = world.level1_env(source, world.FLOOR_START, field=field, learners=2)
        stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    else:
        env, stay = world.level2_env(source, world.FLOOR_START, world.FLOOR_START, field=field, size=2), None
    count = len(env.batch.team)
    start = np.asarray(world.FLOOR_START, np.float32)
    # Everyone else stands behind the shooter, out of the way.
    away = np.asarray([(0.0, 0.0), (MATE, 0.0), (ENEMY, 0.0), (-90.0, 90.0)], np.float32)[:count]
    places = np.tile(start, (count, 1))
    places[:, :2] += away
    motor = Level0Hook.tick

    def tick(self: Any, batch: Any, core: Any, own: Any, **kw: Any) -> Any:
        """The hook's own step, then everybody at their place and the first bot with its trigger held."""
        core, own = motor(self, batch, core, own, **kw)
        aside = jnp.where(kw["tick"] > DRAWN + STAY, ASIDE, 0.0)
        at = jnp.asarray(places, jnp.float32).at[1, 1].add(aside)
        first = jnp.arange(count) == 0
        core = {
            **core,
            "positions": at,
            "shot_from": at,
            "view": core["view"].at[0].set(0.0),
            "shot_error": jnp.zeros_like(core["shot_error"]),
            "own_trigger": first & (kw["tick"] > DRAWN),
            "fire_hold": ~first,
            "reload_request": jnp.zeros(count, jnp.bool_),
            "climbing": jnp.zeros(count, jnp.bool_),
            "eye_offset": jnp.zeros((count, 3), jnp.float32).at[:, 2].set(64.0),
            "health": jnp.full(count, 1e6, jnp.float32),
        }
        return core, own

    patch.setattr(Level0Hook, "tick", tick)
    fired = []
    for _ in range(DRAWN + 2 * STAY):
        env.step(stay) if level == "level1" else env.tick()
        fired.append(int(np.asarray(env.batch.state["shots_fired"])[0, 0]) > 0)
    return np.asarray(fired[DRAWN:])


def teammate_in_line(level: str) -> np.ndarray[Any, Any]:
    """Whether a bot fires at all with a teammate in its line of fire, and once the teammate has stepped aside."""
    with pytest.MonkeyPatch.context() as patch:
        fired = held_fire(level, patch)
    return np.array([fired[:STAY].any(), fired[STAY:].any()], np.float64)


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "teammate_in_line": (teammate_in_line, 0.0),
}
NO_LEVEL_0: tuple[str, ...] = ("teammate_in_line",)
NO_LEVEL_2: dict[str, str] = {}
