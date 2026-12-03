"""The sanity flags on a stock map's simulated round."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.sim import play
from mapgen.sim.map import build_sim_map
from mapgen.sim.workload import objective_scenario

pytestmark = pytest.mark.corpus

MAP = "ministry_coop"


def test_the_first_round_of_seed_one_is_flagged_idle_and_the_batch_is_suspect(corpus_dir: Path) -> None:
    """In this round every attacker is dead by 230 s and the rest of the round has agents standing still."""
    sim = build_sim_map(corpus_dir / MAP / f"{MAP}.bsp")
    sim = sim.with_ray_visibility(sim.collision_mesh())
    document, _, _ = play.play(objective_scenario(sim), seed=1, rounds=1)
    flags = document["flags"]
    assert flags["idle"]["round_ids"] == [0]
    assert flags["impossible"]["round_ids"] == []
    assert flags["suspect"] is True
