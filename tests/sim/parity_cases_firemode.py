"""The parity case of the fire mode: what a gun fires while its order changes from single to automatic fire."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0guns
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

GUN = Gun(
    cycle=0.1,
    magazine=90,
    spares=1,
    chamber=False,
    tactical=1.0,
    empty=1.5,
    rack=0.0,
    draw=0.4,
    holster=0.3,
    has_semi=True,
    mode_change=0.75,
)
# The bot asks for single fire from the start, fires from this tick on, and asks for the gun's own mode this many ticks
# after its first round.
FIRES, SINGLE, TICKS = 30, 10, 75

Step = Callable[[int, bool, bool], int]


def _level_0() -> Step:
    tables, start = level0guns.initial(GUN, 1)
    held = {k: v[0] for k, v in start.items()}
    no = jnp.bool_(False)

    def step(tick: int, fire: bool, semi: bool) -> int:
        gun, shots = level0guns.tick(
            tables,
            held,
            unlimited=no,
            firing=jnp.bool_(fire),
            reload=no,
            key=jax.random.key(tick),
            semi=jnp.bool_(semi),
        )
        held.update(gun)
        return int(shots)

    return step


def _level_1() -> Step:
    engagement = JaxEngagement(["rifle"] * 2, reactions=[0.1] * 2, rate_scales=[0.0] * 2, guns=[GUN] * 2)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=60.0, hooks=(engagement,), ends_on_arrival=False
    )

    def step(_: int, fire: bool, semi: bool) -> int:
        batch.state["fire_hold"] = np.full((1, 2), not fire)
        batch.state["fire_semi"] = np.full((1, 2), semi)
        batch.step()
        return int(np.asarray(batch.hook_state[0]["gun_shots"])[0, 0])

    return step


def fire_mode_order(level: str) -> float:
    """The rounds of the single fire (times 10000), the ticks without a round when the order changes (times 100) and
    the rounds of the 15 ticks after them. Level 0 plays its gun step here, not its environment."""
    step = _level_0() if level == "level0" else _level_1()
    shots: list[int] = []
    for tick in range(TICKS):
        fired = np.flatnonzero(shots)
        single = not len(fired) or tick < fired[0] + SINGLE
        shots.append(step(tick, tick >= FIRES, single))
    first = int(np.flatnonzero(shots)[0])
    change = first + SINGLE
    quiet = int(np.flatnonzero(shots[change:])[0])
    after = shots[change + quiet :][:15]
    assert len(after) == 15
    return float(sum(shots[first:change]) * 10_000 + quiet * 100 + sum(after))


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "fire_mode_order": (fire_mode_order, 0.0),
}
NO_LEVEL_0: tuple[str, ...] = ()
NO_LEVEL_2: dict[str, str] = {
    "fire_mode_order": "its bots fire in the mode their guns start in, and level 1's guns fire"
}
