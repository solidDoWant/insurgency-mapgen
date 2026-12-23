"""Where the dead come back, and a fire under a sprinkler. The parity guard compares the levels (see
`test_parity_guard.py`)."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import sprinklers
from mapgen.sim.explosive_use import FIRE, ExplosiveFeatures
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.jaxbatch import JaxCheckpointRules
from mapgen.sim.level1env import Level0Plug, Level1Config, Level1Env, Level1Episode
from mapgen.sim.regions import RegionSource
from mapgen.sim.settings import GameSettings, Level0Knobs
from mapgen.sim.spawnplaces import PLAYER_WIDTH
from tests.sim import parity_squads as squads
from tests.sim import parity_world as world
from tests.sim.parity_world import SPACING, Point

STEPS: Final = 60
# A sprinkler hangs over the fire, as high as most of the game's do. In the second round it is broken from the start.
UNDER: Point = (4 * SPACING, 0.0, 0.0)
SPRINKLER: Final = (UNDER[0], UNDER[1], 180.0, 0.0)
HITS: Final = {"level1": (0, 2), "level2": (0, 2)}
KIT: Final = (("fire", 1),)
SERVER: Final = GameSettings(counterattack_disable=True)


@functools.cache
def env_of(level: str) -> Any:
    """Two rounds of `level`'s world with two bots on each side, fire and a sprinkler. Nobody walks or shoots."""
    source = world.yard(sees=True)
    # A world reads the sprinklers when it is made. Afterwards the yard of the other cases has none again.
    sprinklers._LEARNED[source.sim.map_name] = np.asarray([SPRINKLER], np.float32)
    try:
        return _env_of(level, source)
    finally:
        del sprinklers._LEARNED[source.sim.map_name]


def _env_of(level: str, source: RegionSource) -> Any:
    switches = ExplosiveFeatures(fire=True)
    if level == "level2":
        features = Features(respawns=True, counterattacks=False, objectives="capture", stages=1, explosives=switches)
        return world.level2_env(
            source,
            squads.SPAWN,
            squads.THERE,
            walks=False,
            stage=CurriculumStage("parity-rounds", features),
            size=2,
            rounds=2,
            kit=KIT,
            tables=squads._yard_tables(),
            server=SERVER,
            time_limit=60.0,
            # Two players side by side, 40 units apart.
            beside=(-20.0, 20.0),
        )
    features = Features(respawns=True, counterattacks=False, objectives="none", explosives=switches)
    config = Level1Config(
        stage=CurriculumStage("parity-rounds", features),
        learners=2,
        opponents_count=2,
        rounds=2,
        episode_seconds=60.0,
        kit=KIT,
        contract=True,
        # The only fire is the one that the case places.
        scripted_fire=False,
    )
    env = Level1Env(
        source.sim,
        config,
        3,
        episode=Level1Episode((Level0Knobs(),) * 4, SERVER),
        explosive_tables=squads._yard_tables(),
        level0=Level0Plug(squads._throws, carry=squads.Asked(jnp.int32(-1), jnp.int32(-1), jnp.bool_(False))),
        hull_field=world.field_of(source),
    )
    nothing = np.full((2, 2), squads.NOTHING, np.int32)
    world.set_carry(env, squads.Asked(nothing, nothing, np.zeros((2, 2), np.bool_)))
    return env


def respawn_gap(level: str, draws: int = 16) -> float:
    """The least distance, at most a player's width, between two bots of a side after the dead came back: one that lives
    and one that comes back, and two that come back together."""
    batch = env_of(level).batch
    rules = next(h for h in batch.hooks if isinstance(h, JaxCheckpointRules))
    core = {name: jnp.asarray(np.asarray(leaf)[0]) for name, leaf in batch.state.items()}
    least = float(PLAYER_WIDTH)
    for seed in range(draws):
        # The first bot lives, and stands where its teammate came back in the draw before.
        core["alive"] = jnp.asarray([True, False, False, False])
        back = rules._respawn_dead(batch, core, 0, True, 2, ~rules._attacks, jax.random.key(seed))
        assert np.asarray(back["alive"]).all()
        at = np.asarray(back["positions"])[:, :2]
        for one, other in ((0, 1), (2, 3)):
            least = min(least, float(np.abs(at[one] - at[other]).max()))
        core["positions"] = core["positions"].at[0].set(back["positions"][1])
    return least


def sprinkler(level: str) -> float:
    """The steps that a molotov burns under a sprinkler, at most `STEPS`."""
    env = env_of(level)
    state = env.batch.state
    start = int(env.batch.tick)
    placed = {"fire_start": start, "fire_kind": FIRE, "fire_center": UNDER, "fire_area": squads._area(UNDER)}
    for name, value in placed.items():
        column = np.asarray(state[name]).copy()
        column[:, 0, 0] = value
        state[name] = column
    state["sprinkler_from"] = np.full_like(np.asarray(state["sprinkler_from"]), -1)
    # In the type that the world has: another one makes the step a second program.
    hits = np.empty_like(np.asarray(state["sprinkler_hits"]))
    hits[:] = np.asarray(HITS[level])[:, None]
    state["sprinkler_hits"] = hits
    if level == "level2":
        from mapgen.sim.level2env import no_orders  # noqa: PLC0415

        env.set_orders(jax.tree.map(lambda leaf: np.broadcast_to(np.asarray(leaf), (2, 2)).copy(), no_orders(2)))
    burns = []
    for _ in range(STEPS):
        env.step() if level == "level1" else env.tick()
        burns.append((np.asarray(env.batch.state["fire_start"]) >= 0).any(axis=(1, 2)))
    lasted = np.asarray(burns).sum(axis=0)
    assert lasted[1] == STEPS, "under a broken sprinkler the fire burns on"
    return float(lasted[0])


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "respawn_gap": (respawn_gap, 0.0),
    "sprinkler": (sprinkler, 0.0),
}
# Level 0 has one life and no fires.
NO_LEVEL_0: tuple[str, ...] = ("respawn_gap", "sprinkler")
NO_LEVEL_2: dict[str, str] = {}
