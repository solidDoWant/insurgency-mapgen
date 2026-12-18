"""The simulator's speed on a stock map.

The workload is fixed: 1,000 rounds of 15 game minutes, 6 attackers against 6 defenders, the scripted
policies, the default engagement model and checkpoint rules, and sight refined with rays. The speed test plays
them on the JAX core, whose sight is the map's ray matrix; the other test plays rounds on the NumPy core.
The limit is 60 seconds of wall clock on the VM for playing the rounds;
building the map and its ray matrix, and compiling the JAX loop, are not counted, since a study builds them
once and plays many batches.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import Batch
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.engagement import Engagement
from mapgen.sim.jaxplay import Played, ray_map
from mapgen.sim.jaxplay import play as jax_play
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.map import SimMap, build_sim_map
from mapgen.sim.policy import PolicyFactory
from mapgen.sim.scripted import ScriptedAttackerFactory, ScriptedDefenderFactory

pytestmark = pytest.mark.corpus

MAP = "ministry_coop"
ROUNDS = 1000
SIDE = 6
TIME_LIMIT = 900.0
LIMIT_SECONDS = 60.0
ATTACK, DEFEND = 2, 3


class _Rounds:
    """Plays a run of the rounds and returns the batch's and the checkpoint rules' documents."""

    def __init__(self, sim: SimMap, mesh: CollisionMesh, *, one_round: bool = False) -> None:
        self.sim = sim
        self.mesh = mesh
        self.one_round = one_round

    def __call__(self, first: int, rounds: int) -> list[dict[str, object]]:
        zone = self.sim.stages[0].attacker_spawn
        hold = self.sim.stages[0].defender_spawn
        assert zone is not None
        assert hold is not None
        agents = [AgentSpec(ATTACK, ((zone.nav_areas[i % len(zone.nav_areas)],),)) for i in range(SIDE)] + [
            AgentSpec(DEFEND, ((hold.nav_areas[i % len(hold.nav_areas)],),)) for i in range(SIDE)
        ]
        rules = CheckpointRules(self.sim)
        factories: dict[int, PolicyFactory] = {ATTACK: ScriptedAttackerFactory(), DEFEND: ScriptedDefenderFactory()}
        batch = Batch(
            self.sim,
            agents,
            seed=1,
            rounds=rounds,
            time_limit=TIME_LIMIT,
            hooks=(
                PolicyDriver(self.sim, factories, rules, one_round=self.one_round),
                Engagement(["rifle"] * (2 * SIDE)),
                rules,
            ),
            mesh=self.mesh,
            ends_on_arrival=False,
            first_round=first,
        )
        batch.run()
        return [batch.document(), rules.document(batch)]


@pytest.fixture(scope="module")
def stock_map(corpus_dir: Path) -> tuple[SimMap, CollisionMesh]:
    sim = build_sim_map(corpus_dir / MAP / f"{MAP}.bsp")
    mesh = sim.collision_mesh()
    return sim.with_ray_visibility(mesh), mesh


def test_a_thousand_rounds_of_fifteen_minutes_run_in_under_a_minute(stock_map: tuple[SimMap, CollisionMesh]) -> None:
    sim, mesh = stock_map
    sim = ray_map(sim, mesh)

    def play(time_limit: float) -> Played:
        return jax_play(
            sim,
            lambda agents: scripted_policies(sim, attackers=ATTACK, defenders=DEFEND),
            attackers=SIDE,
            defenders=SIDE,
            seed=1,
            rounds=ROUNDS,
            time_limit=time_limit,
        )

    play(1.0)  # compiles the loop for this batch size; a study compiles once and plays many batches
    start = time.perf_counter()
    played = play(TIME_LIMIT)
    elapsed = time.perf_counter() - start
    print(f"{ROUNDS} rounds in {elapsed:.1f} s")
    assert len(played.rounds) == ROUNDS
    assert elapsed < LIMIT_SECONDS, f"{ROUNDS} rounds took {elapsed:.1f} s"


def test_the_batch_call_plays_the_same_stock_map_rounds_as_the_one_round_call(
    stock_map: tuple[SimMap, CollisionMesh],
) -> None:
    sim, mesh = stock_map
    one = [dumps(d) for d in _Rounds(sim, mesh, one_round=True)(0, 12)]
    batch = [dumps(d) for d in _Rounds(sim, mesh)(0, 12)]
    assert batch == one
