"""Helpers for simulator tests on maps built in code."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import spawnpoints
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.builderhash import running_builder
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement, JaxPolicies
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level0tables import map_world
from mapgen.sim.map import SimMap, source_stamp_path
from mapgen.sim.screen import load_sim_map
from mapgen.sim.settings import ROUND_SERVER, STOCK_FIELDS, GameSettings, PlayValues, TrainingWaves

# A world with nothing in it: no ray is ever blocked.
OPEN_AIR = CollisionMesh([], [])


def with_rays_like_nav(sim: SimMap) -> SimMap:
    """The map with a ray matrix equal to its nav matrix, for tests that only need some sight filter."""
    return replace(sim, ray_visibility=sim.visibility.copy())


def on_the_games_server(episode: Any) -> Any:
    """The drawn `episode` of level 1 or 2 with the game's own values of the movement, the damage and the stock bots,
    which training draws, for scenes that are held against the game or against level 0, which plays the game's."""
    games = {name: getattr(ROUND_SERVER, name) for name in (*PlayValues._fields, *STOCK_FIELDS)}
    return replace(episode, settings=replace(episode.settings, **games))


# The simulator cores the core and rule tests run on: the JAX core is the only one.
BACKENDS = ("jax",)


def stamp_export(folder: Path, name: str, builder: str | None = None) -> None:
    """Mark the hand-made export of map `name` in `folder` as written by this code (or by the code `builder`), and give
    it the spawn file that an export must have. That file is empty: the zones keep the points of the map file."""
    digest = "0" * 64  # there is no BSP
    stamp = {"builder": running_builder() if builder is None else builder, "bsp_sha256": digest}
    source_stamp_path(folder / f"{name}.simmap.json").write_bytes(dumps(stamp))
    spawnpoints.write_points({}, digest, folder / f"{name}{spawnpoints.SUFFIX}")


def new_batch(backend: str, sim: SimMap, agents: Sequence[AgentSpec], **settings: Any) -> Any:
    """A batch of the backend (`BACKENDS`)."""
    assert backend == "jax"
    return JaxBatch(sim, agents, **settings)


def batch_bytes(backend: str, sim: SimMap, agents: Sequence[AgentSpec], **settings: Any) -> bytes:
    batch = new_batch(backend, sim, agents, **settings)
    batch.run()
    return dumps(batch.document())


def checkpoint_rules(backend: str, sim: SimMap, settings: GameSettings, waves: TrainingWaves | None = None) -> Any:
    assert backend == "jax"
    return JaxCheckpointRules(sim, settings, waves=waves)


def engagement(backend: str, weapons: Sequence[str]) -> Any:
    assert backend == "jax"
    return JaxEngagement(weapons)


def on_motor(policies: JaxPolicies, teams: Sequence[int]) -> Level0Hook:
    """`policies` with every bot of `teams` moved by the motor under the scripted level 0, at no order latency."""
    return Level0Hook(policies, teams[0], None, (), scripted_teams=tuple(teams), latency=0)


@functools.cache
def load_world(bsp: Path) -> SimMap:
    """The whole map at `bsp` with its hull field, as training and the exams play a map: they refuse one without."""
    sim = load_sim_map(bsp)
    return map_world(sim, sim.collision_mesh(player_clip=True))
