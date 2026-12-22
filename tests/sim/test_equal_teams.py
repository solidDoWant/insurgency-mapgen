"""On a mirrored map, the scripted attackers and defenders are equal."""

from __future__ import annotations

import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.kits import kit_guns
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from tests.sim.support import on_motor, with_rays_like_nav

ATTACK, DEFEND = 2, 3


def _duel() -> SimMap:
    """The two spawns, 512 units apart in sight of each other, and an objective far from both that nobody sees."""
    spots = {1: (0.0, -256.0), 2: (0.0, 256.0), 3: (3000.0, 0.0)}
    areas = tuple(
        SimArea(
            i,
            (x, y, 0.0),
            0,
            ((x - 60, y - 60, 0), (x + 60, y - 60, 0), (x + 60, y + 60, 0), (x - 60, y + 60, 0)),
            None,
        )
        for i, (x, y) in spots.items()
    )
    ways = ((1, 2, 512.0), (1, 3, 3011.0), (2, 3, 3011.0))
    edges = tuple(SimEdge(a, b, d, d / 220.0, "walk") for s, t, d in ways for a, b in ((s, t), (t, s)))
    stage = SimStage(
        0,
        SimObjective("capture_zone", (*spots[3], 0.0), (3,)),
        SimZone("a", ATTACK, ((*spots[1], 0.0),), (1,)),
        SimZone("d", DEFEND, ((*spots[2], 0.0),), (2,)),
    )
    sees = visibility_matrix(list(spots), {1: [2], 2: [1], 3: []})
    return with_rays_like_nav(SimMap("duel", ATTACK, areas, edges, sees, (stage,)))


def test_the_scripted_attackers_and_defenders_open_fire_in_the_same_tick() -> None:
    sim = _duel()
    batch = JaxBatch(
        sim,
        [
            *(AgentSpec(ATTACK, ((1,),)) for _ in range(2)),
            *(AgentSpec(DEFEND, ((2,),)) for _ in range(2)),
        ],
        seed=3,
        rounds=2,
        time_limit=20.0,
        hooks=(
            on_motor(scripted_policies(sim, attackers=ATTACK, defenders=DEFEND), (ATTACK, DEFEND)),
            JaxEngagement(["rifle"] * 4, guns=kit_guns(["weapon_akm"] * 4)),
        ),
        ends_on_arrival=False,
    )
    # Every bot has its gun in hand and racked, so the reaction alone decides when it fires.
    guns = batch.hook_state[1]
    guns["gun_wait"] = np.zeros_like(np.asarray(guns["gun_wait"]))
    guns["gun_racked"] = np.ones_like(np.asarray(guns["gun_racked"]))
    first = np.full(4, -1)
    for tick in range(20):
        batch.step()
        fired = np.asarray(batch.hook_state[1]["gun_shots"])[0] > 0
        first = np.where((first < 0) & fired, tick, first)
    assert (first >= 0).all()
    assert len(set(first.tolist())) == 1
