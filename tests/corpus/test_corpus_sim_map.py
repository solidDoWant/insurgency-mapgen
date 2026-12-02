"""The simulator map on every stock map: it builds, its stages resolve, and rays are compared with nav visibility."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pytest

from mapgen.sim.map import PAIR_SAMPLE, SimMap, SimStage, build_sim_map

pytestmark = pytest.mark.corpus


# Stock stages whose objective the attackers' spawn cannot walk to in the nav
# as shipped: the objective's area is in a nav island, or only a one-way link
# leads away from it. Kept as listed exceptions with the reason.
EXCEPTIONS = {
    ("verticality_coop", 2): "the objective's nav area lies in a separate 20-area island",
    ("verticality_coop", 4): "the objective's nav area is joined to the spawn only against the links' direction",
}


def unresolved(sim: SimMap, stage: SimStage) -> list[str]:
    """What in the stage does not resolve to nav areas joined by a directed walk from the attackers' spawn."""
    graph = sim.graph()
    problems = list(stage.problems)
    if stage.objective is None or not stage.objective.nav_areas:
        problems.append("objective has no nav area")
        return problems
    zones = {"attacker": stage.attacker_spawn, "defender": stage.defender_spawn}
    for side, zone in zones.items():
        if zone is None or not zone.nav_areas:
            problems.append(f"{side} spawn zone has no nav area")
    attackers = stage.attacker_spawn
    if attackers is not None and attackers.nav_areas:
        reachable: set[int] = set()
        for source in attackers.nav_areas:
            if source in graph:
                reachable |= nx.descendants(graph, source) | {source}
        if not reachable & set(stage.objective.nav_areas):
            problems.append("no directed walk from the attackers' spawn to the objective")
    return problems


def test_every_stock_map_builds_and_its_stages_resolve(corpus_dir: Path, corpus_maps: list[str]) -> None:
    failures: dict[str, list[str]] = {}
    for name in corpus_maps:
        sim = build_sim_map(corpus_dir / name / f"{name}.bsp")
        assert sim.stages, name
        for stage in sim.stages:
            problems = unresolved(sim, stage)
            if (name, stage.index) in EXCEPTIONS:
                assert problems == ["no directed walk from the attackers' spawn to the objective"], (name, stage.index)
            elif problems:
                failures[f"{name} stage {stage.index}"] = problems
    assert not failures, failures


def test_bsp_rays_and_nav_visibility_are_compared_on_every_stock_map(
    corpus_dir: Path, corpus_maps: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """Measures the agreement only: the threshold is not decided yet, so nothing is asserted about its value."""
    for name in corpus_maps:
        sim = build_sim_map(corpus_dir / name / f"{name}.bsp")
        result = sim.ray_agreement(sim.collision_mesh(corpus_dir / "models"), PAIR_SAMPLE)
        with capsys.disabled():
            print(
                f"\nray agreement {name}: {result.share:.4f} "
                f"(pairs {result.pairs}, nav-only {result.nav_only}, ray-only {result.ray_only})"
            )
        assert result.pairs > 0, name
