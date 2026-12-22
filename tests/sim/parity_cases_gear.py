"""What the attachments of a gun do and do not change. The parity guard compares the levels (see
`test_parity_guard.py`)."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from tests.sim import parity_puppets as puppets
from tests.sim import parity_world as world

ROUNDS = 16
STEPS = 30


def _laser_trace(level: str, *, on: bool) -> np.ndarray[Any, Any]:
    """The rounds that the first bot of each of `ROUNDS` rounds has fired and the health they took from its
    enemy after each step (steps x rounds x 2). Its gun has a laser, switched on or not, and all of its own spread and
    recoil. In level 1 it is a learner that holds the trigger and is turned back to its enemy after each step, in
    level 2 a bot that its commander gives no order."""
    if level == "level1":
        one = puppets.Told(*(leaf[jnp.asarray([puppets.NAMES.index("sprays_0")])] for leaf in puppets._told()))
        told = jax.tree.map(lambda leaf: jnp.repeat(leaf, ROUNDS, axis=0), one)
        # The guns are a constant of the compiled tick, and worlds over one level 0 can share it: these get their own.
        env = puppets.level1_puppets(told, rounds=ROUNDS, level0=functools.partial(puppets._puppet))
        stay = world.move_to_area(env, world.nearest_area(world.yard(sees=True), world.FLOOR_START))
        step = functools.partial(env.step, stay)
    else:
        source = world.yard(sees=True)
        env = world.level2_env(source, world.FLOOR_START, world.FLOOR_START, rounds=ROUNDS, walks=False)
        step = env.tick
    engagement = world.level1_engagement(env)
    engagement._guns = engagement._guns._replace(laser=jnp.ones_like(engagement._guns.laser))
    state = env.batch.state
    order = np.zeros_like(np.asarray(state["siderail_order"]))
    order[:, 0] = on
    state["siderail_order"] = order
    state["health"] = np.full_like(np.asarray(state["health"]), world.UNKILLABLE)
    fired, rows = np.zeros(ROUNDS), []
    for _ in range(STEPS):
        step()
        if level == "level1":
            hook = env._level0_hook
            world.face_the_enemy(env, hook, env.batch.hooks.index(hook))
        now = env.batch.state
        assert (np.asarray(now["siderail_on"])[:, 0] == on).all()
        fired = fired + np.asarray(now["shots_fired"])[:, 0]
        rows.append(np.stack([fired, world.UNKILLABLE - np.asarray(now["health"])[:, 1]], axis=-1))
    return np.stack(rows)


def laser_change(level: str) -> float:
    """The most that a laser switched on changes at any step: the rounds fired or the health they took."""
    off, on = (_laser_trace(level, on=lit) for lit in (False, True))
    for trace in (off, on):
        assert trace[-1].sum(axis=0).min() > 0.0, "nobody fired or nobody hit, so the laser had nothing to change"
    return float(np.abs(on - off).max())


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "laser_changes_no_round": (laser_change, 0.0),
}
# Level 0 has no lasers.
NO_LEVEL_0: tuple[str, ...] = ("laser_changes_no_round",)
NO_LEVEL_2: dict[str, str] = {}
