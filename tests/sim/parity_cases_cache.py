"""The blast of a weapon cache that a grenade destroys. The parity guard compares the levels (see
`test_parity_guard.py`)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, Final
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.explosive_use import FRAG, ExplosiveFeatures
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.level1env import CacheHealth, Level0Plug, Level1Config, Level1Env, Level1Episode
from mapgen.sim.map import SimMap, SimObjective, SimStage, SimZone
from mapgen.sim.settings import GameSettings, Level0Knobs
from tests.sim import parity_squads as squads
from tests.sim import parity_world as world
from tests.sim.parity_squads import FAR_AWAY, HERE, NOTHING, SHED, SPAWN, THERE, Asked
from tests.sim.parity_world import Point

STEPS: Final = 80
SERVER: Final = GameSettings(counterattack_disable=True)
KIT: Final = (("frag", 1),)
SWITCHES: Final = ExplosiveFeatures(frag=True, fuse_timing=True)
# Where the thrower, its teammate and its two enemies stand, all off the line of the throw and clear of the plateau. The
# last one is out of reach of the cache's blast.
PLACES: Final[tuple[Point, ...]] = (
    HERE,
    (THERE[0] + 100.0, THERE[1], 0.0),
    (THERE[0] + 127.0, THERE[1] - 127.0, 0.0),
    (THERE[0], THERE[1] + 300.0, 0.0),
)
# A grenade at the cache takes at least this much of its health.
LAST_HEALTH: Final = 1.0


def _stages() -> SimMap:
    """The yard with a cache where the grenade goes. A second one keeps the round going after the first."""
    away, there = squads._area(SPAWN), squads._area(FAR_AWAY)
    zones = SimZone("attack", 2, (SPAWN,), (away,)), SimZone("defend", 3, (FAR_AWAY,), (there,))
    stages = tuple(
        SimStage(i, SimObjective("cache", point, (squads._area(point),)), *zones)
        for i, point in enumerate((THERE, SHED))
    )
    return replace(world.yard(sees=True).sim, attacking_team=2, stages=stages)


def _stage(objectives: str) -> CurriculumStage:
    features = Features(respawns=True, counterattacks=False, objectives=objectives, explosives=SWITCHES)
    return CurriculumStage("parity-cache", features)


def _level1() -> tuple[Any, Callable[[], object]]:
    env = Level1Env(
        _stages(),
        Level1Config(
            stage=_stage("cache"),
            learners=2,
            opponents_count=2,
            rounds=1,
            episode_seconds=60.0,
            kit=KIT,
            contract=True,
        ),
        3,
        episode=Level1Episode((Level0Knobs(),) * 4, SERVER),
        explosive_tables=squads._yard_tables(),
        level0=Level0Plug(squads._throws, carry=Asked(jnp.int32(-1), jnp.int32(-1))),
        hull_field=world.field_of(world.yard(sees=True)),
    )
    world.set_carry(env, Asked(np.array([[FRAG, NOTHING]], np.int32), np.array([[squads._area(THERE), -1]], np.int32)))
    return env, env.step


def _level2() -> tuple[Any, Callable[[], object]]:
    from mapgen.sim import level2env  # noqa: PLC0415
    from mapgen.sim.level2env import (  # noqa: PLC0415
        CommanderKnobs,
        Level2Config,
        Level2Env,
        no_orders,
        sample_episode,
    )

    config = Level2Config(stage=_stage("all"), attackers=2, defenders=2, rounds=1, kit=KIT, time_limit=60.0)
    with mock.patch.object(level2env, "layered_defenders", squads.standing_defenders):
        env = Level2Env(
            _stages(),
            config,
            3,
            # The commander's orders arrive at once.
            episode=replace(sample_episode(config, 3), knobs=CommanderKnobs(), settings=SERVER),
            hull_field=world.field_of(world.yard(sees=True)),
            explosive_tables=squads._yard_tables(),
        )
    idle = jax.tree.map(lambda leaf: np.broadcast_to(np.asarray(leaf), (1, 2)).copy(), no_orders(2))
    orders = idle._replace(
        utility=np.where([[True, False]], FRAG + 1, idle.utility).astype(np.int32),
        utility_area=np.array([[squads._area(THERE), -1]], np.int32),
    )

    def step() -> None:
        env.set_orders(orders)
        env.tick()

    return env, step


def cache_blast(level: str) -> np.ndarray[Any, Any]:
    """The steps from the destruction of the cache to its blast, then the health that this blast takes from the thrower,
    its teammate, an enemy in reach and one out of reach.

    The bots stand still with empty guns and more health than any blast takes. The cache is nearly gone, so the first
    frag destroys it.

    The enemies are level 1's "passive" opponents and level 2's scripted defenders (not the stock bots). Such a defender
    crouches when it holds its place and sees an enemy, so here it is made to stand like the passive ones. Crouched, the
    enemy in reach lost 278.6, and at level 1 249.8."""
    env, step = _level1() if level == "level1" else _level2()
    batch, places = env.batch, np.asarray([PLACES], np.float32)
    areas = np.asarray(batch.area_at(jnp.asarray(places)))
    guns = world._held_guns(env)
    guns |= {name: np.zeros_like(np.asarray(guns[name])) for name in ("gun_clip", "gun_mags")}
    for hook, own in zip(batch.hooks, batch.hook_state, strict=True):
        if isinstance(hook, CacheHealth):
            own["left"] = np.full_like(np.asarray(own["left"]), LAST_HEALTH)
        elif "cache_health" in own:
            own["cache_health"] = np.full_like(np.asarray(own["cache_health"]), LAST_HEALTH)
    batch.state["health"] = np.full((1, 4), world.UNHURT, np.float32)
    gone, lost = [], []
    for _ in range(STEPS):
        batch.state["positions"], batch.state["area_index"] = places.copy(), areas.copy()
        before = np.asarray(batch.state["health"])[0].copy()
        step()
        lost.append(before - np.asarray(batch.state["health"])[0])
        gone.append(int(np.asarray(batch.state["stage"])[0]) == 1)
    assert any(gone), f"{level}: nothing destroyed the cache"
    end = gone.index(True)
    # In the step of the destruction the frag hurts too, and the capture changes the health of the attackers.
    after = np.asarray(lost[end + 1 :])
    hurt = np.flatnonzero((after != 0.0).any(axis=-1))
    assert len(hurt) == 1, f"{level}: {len(hurt)} steps after the destruction take health"
    return np.concatenate([[hurt[0] + 1.0], after[hurt[0]]])


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    # The health is a 32-bit number near 10,000, so a difference of two is right to about 0.001.
    "cache_blast": (cache_blast, 0.01),
}
# A bot of level 0 has no cache.
NO_LEVEL_0: tuple[str, ...] = ("cache_blast",)
NO_LEVEL_2: dict[str, str] = {}
