"""The view of a bot after a burst. The parity guard compares the levels (see `test_parity_guard.py`)."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env
from mapgen.sim.kits import attacker_weapons
from tests.sim import parity_world as world

BURST: Final = 8  # steps with the trigger held
WATCHED: Final = 30  # steps after it
# The kick of the last round has turned the view by then.
SETTLED: Final = BURST + 3


def _fires_first(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """A level 0 that holds the trigger for as many steps as its carry says, and never turns."""
    held, _ = world._hold_trigger(params, carry, own, order)
    # An aim of the order would turn the view.
    return held._replace(fire=carry > 0, aim_at=jnp.int32(-1), has_aim_point=jnp.bool_(False)), carry - 1


def _pitches_level0() -> list[float]:
    state, obs = world._start_level0(BURST + WATCHED, attacker_weapons(1)[0])
    stepper = jax.jit(level0env.step)
    pitches = [float(np.asarray(state.motors.pitch)[0, 0])]
    for k in range(BURST + WATCHED):
        action = world._standing(level0env.scripted_policy(obs, jax.random.key(k)))
        action = action._replace(
            fire=jnp.full_like(action.fire, k < BURST),
            aim_at=jnp.full_like(action.aim_at, -1),
            has_aim_point=jnp.zeros_like(action.has_aim_point),
            view_change=jnp.zeros((1, 2), jnp.float32),
        )
        result = stepper(state, action)
        state, obs = result.state, result.observation
        pitches.append(float(np.asarray(state.motors.pitch)[0, 0]))
    return pitches


def _pitches_level1() -> list[float]:
    source = world.yard(sees=True)
    level0 = functools.partial(_fires_first)
    env = world.level1_env(source, world.FLOOR_START, level0, carry=np.int32(BURST), ahead=True)
    world._even_recoil(env)
    world._ready_guns(env)
    stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    pitches = []
    for _ in range(BURST + WATCHED + 1):
        health = np.asarray(env.batch.state["health"]).copy()
        health[:, 1] = world.UNKILLABLE
        env.batch.state["health"] = health
        env.step(stay)
        pitches.append(float(np.asarray(env.batch.state["view"])[0, 0, 1]))
    return pitches


def view_return(level: str) -> float:
    """The degrees that the view comes back down in the three seconds after a burst, by itself."""
    pitches = _pitches_level0() if level == "level0" else _pitches_level1()
    assert pitches[SETTLED] - pitches[0] > 1.0, "the burst does not move the view"
    return pitches[SETTLED] - min(pitches[SETTLED:])


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "view_return": (view_return, 1e-3),
}
NO_LEVEL_0: tuple[str, ...] = ()
NO_LEVEL_2: dict[str, str] = {"view_return": "none of its bots reads its own view"}
