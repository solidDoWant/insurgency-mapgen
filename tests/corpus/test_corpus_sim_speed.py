"""The simulator's speed on a stock map.

The workload is fixed: 1,000 rounds of 15 game minutes, 6 attackers against 6 defenders, the scripted
policies, the default engagement model and checkpoint rules, and sight from the map's ray matrix. They play
on the JAX core.
The limit is 60 seconds of wall clock on the VM for playing the rounds;
building the map and its ray matrix, and compiling the JAX loop, are not counted, since a study builds them
once and plays many batches.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.jaxplay import Played, ray_map
from mapgen.sim.jaxplay import play as jax_play
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.map import SimMap, build_sim_map

pytestmark = pytest.mark.corpus

MAP = "ministry_coop"
ROUNDS = 1000
SIDE = 6
TIME_LIMIT = 900.0
LIMIT_SECONDS = 60.0
ATTACK, DEFEND = 2, 3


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
