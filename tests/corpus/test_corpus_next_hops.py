"""On every stock map, the walks of the scripted policies' next-hop table are shortest paths along real edges."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.map import build_sim_map
from tests.corpus.passes import run_per_map
from tests.sim.test_next_hops import walk_problems

pytestmark = pytest.mark.corpus


def map_walk_problems(corpus_dir: Path, name: str) -> list[str]:
    """The walk problems of every (area, target) pair the scripted policies can walk to on one map."""
    sim = build_sim_map(corpus_dir / name / f"{name}.bsp")
    targets = list(scripted_policies(sim, attackers=2, defenders=3).targets)
    assert targets, name
    return [f"{name} {p}" for p in walk_problems(sim, targets)]


def test_every_policy_walk_on_the_stock_maps_is_a_shortest_path(corpus_dir: Path, corpus_maps: list[str]) -> None:
    results = run_per_map(map_walk_problems, corpus_dir, corpus_maps)
    assert results
    problems = [p for found in results.values() for p in found]
    assert problems == [], problems[:20]
