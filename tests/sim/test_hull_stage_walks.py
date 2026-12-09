"""On the stock maps, a standing hull has a walk from the attacker spawn to the objective in every stage."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.sim.hullroutes import cut_off_stages
from mapgen.sim.regions import load_sources

pytestmark = pytest.mark.corpus

# Stages where the walk needs a ladder or a jump, which the hull walk does not do: map -> stage indices.
KNOWN_GAPS: dict[str, tuple[int, ...]] = {}

MAPS = ("buhriz_coop", "heights_coop", "ministry_coop", "sinjar_coop", "verticality_coop")


@pytest.mark.parametrize("name", MAPS)
def test_every_stage_has_a_hull_walk_from_spawn_to_objective(corpus_dir: Path, name: str) -> None:
    sim = load_sources(corpus_dir, [name])[name].sim
    cut = [k for k in cut_off_stages(sim) if k not in KNOWN_GAPS.get(name, ())]
    assert cut == []
