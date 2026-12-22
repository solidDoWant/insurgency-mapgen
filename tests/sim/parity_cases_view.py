"""What a bot sees with an enemy beside its view. The parity guard compares the levels (see `test_parity_guard.py`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxbatch import device_tree
from tests.sim import parity_world as world
from tests.sim.parity_world import Point
from tests.sim.test_hull_clip import SPACING

START: Point = (2 * SPACING, 2 * SPACING, 0.0)
GOAL: Point = (4 * SPACING, 2 * SPACING, 0.0)


def view_cone(level: str) -> float:
    """How far off the middle of its view a bot sees an enemy, in degrees: at rest, plus 1000 times the same while it
    remembers an enemy, plus 1e6 times the steps for which it remembers one."""
    source = world.yard(sees=True)
    env: Any = world.level1_env(source, START) if level == "level1" else world.level2_env(source, START, GOAL)
    batch, now = env.batch, 1000
    core = {name: jnp.asarray(leaf[0]) for name, leaf in device_tree(batch.state).items()}
    places = jnp.asarray([START, GOAL], jnp.float32)
    core |= {
        "positions": places,
        "eye_z": places[:, 2],
        "area_index": jnp.asarray(batch.area_at(places)).astype(jnp.int32),
        "alive": jnp.ones(2, jnp.bool_),
        "round_over": jnp.bool_(False),
    }

    def sees(yaw: Any, last: Any) -> Any:
        mine = {
            **core,
            "view": core["view"].at[0].set(jnp.stack([yaw, 0.0])),
            "enemy_tick": core["enemy_tick"].at[0].set(last),
        }
        return batch._sight(mine, jnp.int32(now))[1][0, 1]

    look = jax.jit(jax.vmap(sees))
    angles = np.arange(0.5, 180.0)

    def widest(last: int) -> float:
        seen = np.asarray(look(jnp.asarray(angles, jnp.float32), jnp.full(len(angles), last, jnp.int32)))
        assert seen[0]
        assert not seen[-1]
        return float(np.floor(angles[seen].max()) + 1.0)

    rest, attack = widest(-1), widest(now - 1)
    assert attack < rest
    ages = np.arange(1, 400)
    beside = jnp.full(len(ages), (rest + attack) / 2, jnp.float32)
    wide = np.asarray(look(beside, jnp.asarray(now - ages, jnp.int32)))
    assert wide[-1]
    return rest + 1e3 * attack + 1e6 * float(np.argmax(wide))


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "view_cone": (view_cone, 0.0),
}
# Only levels 1 and 2 play it (row `sight.enemy_fov` of the ledger).
NO_LEVEL_0: tuple[str, ...] = ("view_cone",)
NO_LEVEL_2: dict[str, str] = {}
