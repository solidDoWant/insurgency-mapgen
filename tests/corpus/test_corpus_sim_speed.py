"""The simulator's speed on a stock map.

The workload is fixed: 1,000 rounds of 15 game minutes, 6 attackers against 6 defenders, the scripted
policies, the default engagement model and checkpoint rules, and sight refined with rays. The limit is
60 seconds of wall clock on the VM for the batch itself; building the map and its ray matrix is not
counted, since a study builds them once and plays many batches.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import AgentSpec, Batch
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.engagement import Engagement
from mapgen.sim.map import build_sim_map
from mapgen.sim.scripted import ScriptedAttackerFactory, ScriptedDefenderFactory

pytestmark = pytest.mark.corpus

MAP = "ministry_coop"
ROUNDS = 1000
SIDE = 6
TIME_LIMIT = 900.0
LIMIT_SECONDS = 60.0
ATTACK, DEFEND = 2, 3


def test_a_thousand_rounds_of_fifteen_minutes_run_in_under_a_minute(corpus_dir: Path) -> None:
    sim = build_sim_map(corpus_dir / MAP / f"{MAP}.bsp")
    mesh = sim.collision_mesh()
    sim = sim.with_ray_visibility(mesh)
    zone = sim.stages[0].attacker_spawn
    hold = sim.stages[0].defender_spawn
    assert zone is not None
    assert hold is not None
    agents = [AgentSpec(ATTACK, ((zone.nav_areas[i % len(zone.nav_areas)],),)) for i in range(SIDE)] + [
        AgentSpec(DEFEND, ((hold.nav_areas[i % len(hold.nav_areas)],),)) for i in range(SIDE)
    ]
    start = time.perf_counter()
    rules = CheckpointRules(sim)
    driver = PolicyDriver(sim, {ATTACK: ScriptedAttackerFactory(), DEFEND: ScriptedDefenderFactory()}, rules)
    batch = Batch(
        sim,
        agents,
        seed=1,
        rounds=ROUNDS,
        time_limit=TIME_LIMIT,
        hooks=(driver, Engagement(["rifle"] * (2 * SIDE)), rules),
        mesh=mesh,
        ends_on_arrival=False,
    )
    batch.run()
    elapsed = time.perf_counter() - start
    assert elapsed < LIMIT_SECONDS, f"{ROUNDS} rounds took {elapsed:.1f} s"
