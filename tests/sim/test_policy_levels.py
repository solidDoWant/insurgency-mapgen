"""The scripted policies as three levels: team commander, skills and motor control.

The recorded rounds in `tests/fixtures/sim_rounds/` were written by the scripted policies before they
were split into levels; the split must play the same rounds byte for byte.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import AgentSpec, Batch
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.engagement import Engagement
from mapgen.sim.map import SimMap, build_sim_map, visibility_matrix
from mapgen.sim.scripted import ScriptedAttackerFactory, ScriptedDefenderFactory, ScriptedParams
from mapgen.sim.settings import OWNER_SERVER
from tests.sim.support import OPEN_AIR, with_rays_like_nav
from tests.sim.test_scripted import ATTACK, DEFEND, two_route_map

FIXTURES = Path(__file__).parents[1] / "fixtures"
RECORDED = FIXTURES / "sim_rounds"
SIDE = 6
# Counterattacks on, so the defenders' counterattack goal is played too.
SETTINGS = replace(OWNER_SERVER, counterattack_always=True)
PARAMS = ScriptedParams(aggression=0.3, rotate_seconds=5.0)


def _checkpoint_map() -> SimMap:
    return with_rays_like_nav(build_sim_map(FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.bsp"))


def _open_two_route_map() -> SimMap:
    """Every area sees every other, so the agents fight, die and respawn."""
    sim = two_route_map()
    ids = [a.id for a in sim.areas]
    return replace(sim, ray_visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)))


MAPS = {"fixture_checkpoint": _checkpoint_map, "open_two_routes": _open_two_route_map}


def play_rounds(sim: SimMap, *, one_round: bool) -> bytes:
    """Twelve rounds of six against six with the scripted policies, as deterministic JSON bytes."""
    stage = sim.stages[0]
    assert stage.attacker_spawn is not None and stage.defender_spawn is not None
    a_areas, d_areas = stage.attacker_spawn.nav_areas, stage.defender_spawn.nav_areas
    agents = [AgentSpec(ATTACK, ((a_areas[i % len(a_areas)],),)) for i in range(SIDE)] + [
        AgentSpec(DEFEND, ((d_areas[i % len(d_areas)],),)) for i in range(SIDE)
    ]
    rules = CheckpointRules(sim, SETTINGS)
    factories = {ATTACK: ScriptedAttackerFactory(PARAMS), DEFEND: ScriptedDefenderFactory(PARAMS)}
    driver = PolicyDriver(sim, factories, rules, one_round=one_round)  # type: ignore[arg-type]
    batch = Batch(
        sim,
        agents,
        seed=11,
        rounds=12,
        time_limit=240.0,
        hooks=(driver, Engagement(["rifle"] * (2 * SIDE)), rules),
        ends_on_arrival=False,
        mesh=OPEN_AIR,
    )
    batch.run()
    done = [[None if np.isnan(t) else float(t) for t in row] for row in rules.stage_done]
    return dumps({"batch": batch.document(), "outcome": rules.outcome.tolist(), "stage_done": done})


@pytest.mark.parametrize("name", sorted(MAPS))
def test_the_split_policies_play_the_rounds_recorded_before_the_split(name: str) -> None:
    expected = (RECORDED / f"{name}.json").read_bytes()
    sim = MAPS[name]()
    assert play_rounds(sim, one_round=False) == expected
    assert play_rounds(sim, one_round=True) == expected
