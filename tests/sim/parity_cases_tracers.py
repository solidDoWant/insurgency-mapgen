"""Which rounds of a gun show where it stands. The parity guard compares the levels (see `test_parity_guard.py`)."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, Final
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxbatch import JaxEngagement, device_tree
from tests.sim import parity_world as world
from tests.sim.parity_world import FLOOR_START, Point

# Every round of this gun that the rule names draws a line, without an upgrade. It fires one round a tick.
GUN: Final = "weapon_rpk"
# The rounds in the gun before the shot, one shot for each.
COUNTS: Final = np.arange(1, 25)
# Out of earshot of the gun, so only the line tells of it.
WATCHER: Final[Point] = (FLOOR_START[0] + 9000.0, FLOOR_START[1], FLOOR_START[2])
SHOOTER, OTHER = 0, 1


def _env(level: str) -> Any:
    module = importlib.import_module(f"mapgen.sim.{level}env")
    with mock.patch.object(module, "attacker_weapons", lambda count: [GUN] * count):
        if level == "level1":
            return world.level1_env(world.yard(), FLOOR_START)
        return world.level2_env(world.yard(), FLOOR_START, FLOOR_START)


def tracer_line(level: str) -> float:
    """What an enemy 9000 units away learns of the gun: the shots that show it, by the rounds in the gun before each
    (one bit for each of `COUNTS`), times 1000, plus how far off the middle of the view, in degrees, a line is seen.

    The world's own engagement fires the round, and its own policies perceive it. Nobody has an order."""
    env = _env(level)
    batch, tick = env.batch, 50
    engagement = next(i for i, hook in enumerate(batch.hooks) if isinstance(hook, JaxEngagement))
    mover = next(i for i, hook in enumerate(batch.hooks) if hasattr(hook, "policies"))
    policies: Any = batch.hooks[mover].policies
    team = next(team for team, players in policies._players.items() if OTHER in players)
    core, *own = (
        {name: jnp.asarray(leaf[0]) for name, leaf in device_tree(state).items()}
        for state in (batch.state, batch.hook_state[engagement], batch.hook_state[mover])
    )
    places = jnp.asarray([FLOOR_START, WATCHER], jnp.float32)
    core |= {
        "positions": places,
        "shot_from": places,
        "eye_z": places[:, 2],
        "area_index": jnp.asarray(batch.area_at(places)).astype(jnp.int32),
        "health": jnp.full(2, world.UNHURT, jnp.float32),
        "alive": jnp.ones(2, jnp.bool_),
        "round_over": jnp.bool_(False),
        # The learner pulls its trigger, to the side of the watcher.
        "own_trigger": jnp.asarray([True, False]),
        "fire_hold": jnp.zeros(2, jnp.bool_),
    }
    gun = {"gun_wait": 0.0, "gun_kind": 0, "gun_racked": True, "gun_pending": -1}
    ready = {name: jnp.full_like(own[0][name], value) for name, value in gun.items()}

    def told(count: Any, off: Any) -> Any:
        view = jnp.stack([jnp.asarray([90.0, 0.0]), jnp.stack([180.0 - off, 0.0])]).astype(jnp.float32)
        now, sight = batch._sight({**core, "view": view}, jnp.int32(tick))
        clip = own[0]["gun_clip"].at[SHOOTER].set(count)
        key = jax.random.key(0)
        held = {**own[0], **ready, "gun_clip": clip}
        fired, after = batch.hooks[engagement].tick(batch, now, held, sight=sight, key=key, tick=jnp.int32(tick))
        seen = policies._perceive_fire(batch, fired, own[1], sight=sight, key=key, tick=jnp.int32(tick))
        slot = list(policies._players[team]).index(OTHER)
        return after["gun_shots"][SHOOTER], ~jnp.isnan(seen[f"perceived.heard_time.{team}"][slot]).all()

    play = jax.jit(jax.vmap(told))
    shots, known = (np.asarray(x) for x in play(jnp.asarray(COUNTS), jnp.zeros(len(COUNTS), jnp.float32)))
    assert (shots == 1).all(), "the gun fires one round for each count"
    assert known.any()
    assert not known.all()
    drawn = int(COUNTS[known].max())
    angles = np.arange(0.0, 180.0)
    _, seen = play(jnp.full(len(angles), drawn), jnp.asarray(angles, jnp.float32))
    wide = angles[np.asarray(seen)]
    assert 0 < len(wide) < len(angles)
    return 1e3 * float((2.0 ** (COUNTS[known] - 1)).sum()) + float(wide.max())


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "tracer_line": (tracer_line, 0.0),
}
# A bot of level 0 fights one enemy that it is told of, and reads no gunfire.
NO_LEVEL_0: tuple[str, ...] = ("tracer_line",)
NO_LEVEL_2: dict[str, str] = {}
