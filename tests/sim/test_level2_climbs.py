"""A commander's bots use the ladders that the nav mesh of a map leaves out."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mapgen.sim.level2env import LEVEL2_STAGES
from mapgen.sim.regions import RegionSource
from tests.sim import parity_world as world
from tests.sim.parity_world import Point

FLOOR: Point = (192.0, 0.0, 0.0)
PLATEAU: Point = (96.0, 0.0, world.PLATEAU)


def _yard() -> RegionSource:
    """The yard with a ladder, which its nav mesh does not have: a map file keeps it as a climb."""
    source = world.yard(ladder=True)
    ladders = tuple(e for e in source.sim.edges if e.kind == "ladder")
    edges = tuple(e for e in source.sim.edges if e.kind != "ladder" and not _joins_plateau(source, e.source, e.target))
    return RegionSource(replace(source.sim, edges=edges, climb_edges=ladders), source.mesh)


def _joins_plateau(source: RegionSource, first: int, second: int) -> bool:
    heights = {a.id: a.center[2] for a in source.sim.areas}
    return heights[first] != heights[second]


def test_every_stage_plays_the_ladders_and_surfaces() -> None:
    assert all(s.features.climbs.ladders and s.features.climbs.surfaces for s in LEVEL2_STAGES)


@pytest.mark.parametrize("on", [True, False])
def test_a_bot_ordered_up_to_a_place_that_only_a_ladder_reaches_climbs_it(on: bool) -> None:
    stage = LEVEL2_STAGES[1]
    if not on:
        stage = replace(stage, features=replace(stage.features, climbs=type(stage.features.climbs)()))
    env = world.level2_env(_yard(), FLOOR, PLATEAU, stage=stage)
    heights = []
    for _ in range(40):
        env.tick()
        heights.append(float(np.asarray(env.batch.positions)[0, 0, 2]))
    # The ladder of the yard hangs in front of the plateau, so a bot at its top falls and climbs again.
    if on:
        assert max(heights) >= world.PLATEAU - 1.0
    else:
        assert max(heights) < 1.0
