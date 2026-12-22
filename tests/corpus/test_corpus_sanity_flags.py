"""The sanity flags on a stock map's simulated rounds."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.sim import play
from mapgen.sim.map import build_sim_map
from mapgen.sim.sanity import FLAGS
from mapgen.sim.workload import objective_scenario

pytestmark = pytest.mark.corpus

MAP = "ministry_coop"


def _flags(corpus_dir: Path) -> dict[str, object]:
    sim = build_sim_map(corpus_dir / MAP / f"{MAP}.bsp")
    sim = sim.with_ray_visibility(sim.collision_mesh())
    document, _, _ = play.play(objective_scenario(sim), seed=1, rounds=1)
    flags: dict[str, object] = document["flags"]
    return flags


def test_the_flags_on_a_stock_map_are_consistent_and_repeatable(corpus_dir: Path) -> None:
    """Holds for any policy: shares are in [0, 1], `suspect` follows the share rule, runs repeat."""
    flags = _flags(corpus_dir)
    shares = [flags[name]["share"] for name in FLAGS]  # ty: ignore[not-subscriptable]
    assert all(0.0 <= share <= 1.0 for share in shares)
    assert 0.0 <= flags["idle_share"] <= 1.0  # ty: ignore[unsupported-operator]
    assert flags["suspect"] == any(share > 0.02 for share in shares)
    assert json.dumps(flags, sort_keys=True) == json.dumps(_flags(corpus_dir), sort_keys=True)
