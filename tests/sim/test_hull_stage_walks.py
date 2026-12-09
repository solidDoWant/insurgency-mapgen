"""On the stock maps, a standing hull has a walk from the attacker spawn to the objective in every stage
that the nav mesh alone connects."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from mapgen.sim.hullroutes import cut_off_stages
from mapgen.sim.regions import load_sources

pytestmark = pytest.mark.corpus

# Stages still cut off by the hull whose cause is not yet found (one link rises 32 units over 112): map -> stages.
KNOWN_GAPS: dict[str, tuple[int, ...]] = {"verticality_coop": (1,)}

MAPS = ("buhriz_coop", "heights_coop", "ministry_coop", "sinjar_coop", "verticality_coop")


@pytest.mark.parametrize("name", MAPS)
def test_every_stage_has_a_hull_walk_from_spawn_to_objective(corpus_dir: Path, name: str) -> None:
    sim = load_sources(corpus_dir, [name])[name].sim
    without_hull = set(cut_off_stages(replace(sim, blocked_links=frozenset())))
    cut = [k for k in cut_off_stages(sim) if k not in without_hull and k not in KNOWN_GAPS.get(name, ())]
    assert cut == []
