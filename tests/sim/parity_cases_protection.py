"""How long a player that has just spawned cannot be hurt. The parity guard compares the levels (see
`test_parity_guard.py`)."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Final

import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import DeviceState
from mapgen.sim.level1cache import cache_round, cache_sites
from mapgen.sim.level1env import Level1Env
from mapgen.sim.level1exam import Task
from tests.sim import parity_world as world
from tests.sim.parity_world import FLOOR_START
from tests.sim.test_level1env import _config, _region_map, _tables

# Seconds after the start of the round at which the flag is read: longer than the protection of the server.
TIMES: Final = np.arange(0.5, 40.0, 0.5)


def _env(level: str) -> Any:
    if level == "level2":
        return world.level2_env(world.yard(), FLOOR_START, FLOOR_START, walks=False)
    # Level 1 has a spawn zone of its own only in a round with a weapon cache.
    site = cache_sites(_region_map())[-1]
    tasks = (Task("take", site, 0.5, cache=True), Task("hold", site, 0.5, cache=True))
    config = replace(_config(0, heads=True, contract=True, area_rows=6), episode_seconds=60.0)
    sim, config = cache_round(_region_map(), config, tasks)
    return Level1Env(sim, config, 5, explosive_tables=_tables())


def spawn_protection(level: str) -> float:
    """The seconds of a round during which nobody can hurt an attacker that stays in its spawn zone and does not
    shoot. The level's own world plays one tick at each of `TIMES`, each time from its state at the start. So no bot has
    moved, died or had the time to shoot at an enemy that it sees: a bullet ends the protection."""
    batch = _env(level).batch
    start, hooks = batch.state.copy(), [own.copy() for own in batch.hook_state]
    attacks = np.asarray(batch.team) == batch.sim_map.attacking_team
    safe = []
    for time in TIMES:
        batch.state = DeviceState(copy.deepcopy(start))
        batch.hook_state = [DeviceState(copy.deepcopy(own)) for own in hooks]
        batch.tick = round(time / TICK) - 1
        batch.step()
        assert not np.asarray(batch.state["shots_fired"]).any(), "a bot shot"
        flags = np.asarray(batch.state["protected"])
        assert not flags[:, ~attacks].any(), "a defender is protected"
        safe.append(flags[:, attacks].all())
    held = np.asarray(safe)
    assert held[0], "an attacker starts without protection"
    assert not held[held.argmin() :].any(), "the protection came back"
    assert not held[-1], "the protection does not end"
    return float(TIMES[held].max())


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "spawn_protection": (spawn_protection, 0.0),
}
# A world of level 0 has no spawn zone.
NO_LEVEL_0: tuple[str, ...] = ("spawn_protection",)
NO_LEVEL_2: dict[str, str] = {}
