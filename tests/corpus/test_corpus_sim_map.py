"""The simulator map on every stock map: it builds, its stages resolve, and rays are compared with nav visibility."""

from __future__ import annotations

import math
from pathlib import Path

import networkx as nx
import pytest

from mapgen.corpus.roles import STOCK_MAPS
from mapgen.sim.map import MAX_RANGE, PAIR_SAMPLE, Movement, SimMap, SimStage, build_sim_map
from mapgen.sim.reach import stages_without_route
from mapgen.sim.regions import load_sources
from tests.corpus.passes import run_per_map

pytestmark = pytest.mark.corpus


# Stock stages whose objective the attackers' spawn cannot walk to in the nav as shipped. The nav of every
# stock map holds no ladder record and the verticality BSP has no ladder, door or teleport entity, so no ladder
# or jump link leads there: in the stage 2 island, no connection of any area crosses its border; for stage 4,
# the 26-area group around the objective has no connection into it from outside.
EXCEPTIONS = {
    ("verticality_coop", 2): "the objective's nav area (44) lies in a separate 20-area island",
    ("verticality_coop", 4): "the objective's nav area (29) lies in a 26-area group nothing connects into",
}


def unresolved(sim: SimMap, stage: SimStage, movement: Movement) -> list[str]:
    """What in the stage does not resolve to nav areas joined by a directed walk of `movement` from the attackers'
    spawn."""
    graph = sim.graph(movement)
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
            # A player walks between areas that touch, so every stage has a walk. The game's own bots know the nav only.
            if problems := unresolved(sim, stage, "human"):
                failures[f"{name} stage {stage.index} (player)"] = problems
            problems = unresolved(sim, stage, "stock_bot")
            if (name, stage.index) in EXCEPTIONS:
                assert problems == ["no directed walk from the attackers' spawn to the objective"], (name, stage.index)
            elif problems:
                failures[f"{name} stage {stage.index}"] = problems
    assert not failures, failures


def test_every_objective_can_be_reached_on_the_map_as_played(corpus_dir: Path, corpus_maps: list[str]) -> None:
    names = [name for name in corpus_maps if name in STOCK_MAPS]
    if not names:
        pytest.skip("no stock map among the corpus maps")
    found = {(name, k) for name in names for k in stages_without_route(load_sources(corpus_dir, [name])[name].sim)}
    assert not found


def ray_checks(corpus_dir: Path, name: str) -> tuple[str, int | None]:
    """The agreement report line of one map and its nav-only pair count when that is over the gate.
    Fails when a sampled pair's ray matrix entry differs from the direct ray check."""
    sim = build_sim_map(corpus_dir / name / f"{name}.bsp")
    mesh = sim.collision_mesh(corpus_dir / "models")
    result = sim.ray_agreement(mesh, PAIR_SAMPLE)
    assert result.pairs == PAIR_SAMPLE, name
    line = (
        f"ray agreement {name}: {result.share:.4f} "
        f"(pairs {result.pairs}, nav-only {result.nav_only}, ray-only {result.ray_only})"
    )
    over = result.nav_only if result.nav_only * 100 > result.pairs else None
    rayed = sim.with_ray_visibility(mesh)
    # The matrix is the per-pair check, limited to the sight range, on a sample of pairs.
    pairs = sim.sample_area_pairs(200, seed=1)
    centers = {a.id: a.center for a in sim.areas}
    for a, b in pairs:
        near = sum((x - y) ** 2 for x, y in zip(centers[a], centers[b], strict=True)) <= MAX_RANGE**2
        assert rayed.ray_visible(a, b) == (near and sim.ray_sees(mesh, a, b)), (name, a, b)
    return line, over


def test_ray_matrix_builds_and_the_nav_rarely_sees_what_rays_block(
    corpus_dir: Path, corpus_maps: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """A nav-visible pair that rays block points to a reader or mesh bug, so those pairs are gated at 1% of the
    sample (20 of 2000), the limit the operator set. The agreement share is only reported: the nav lists less than
    the rays see. Maps run in parallel processes."""
    results = run_per_map(ray_checks, corpus_dir, corpus_maps)
    failures: dict[str, int] = {}
    for name, (line, over) in results.items():
        with capsys.disabled():
            print(f"\n{line}")
        if over is not None:
            failures[name] = over
    assert not failures, failures


def light_range(corpus_dir: Path, name: str) -> tuple[int, int, float, float]:
    """The number of areas, how many have a finite light level of 0 or more, and the lowest and highest level."""
    sim = build_sim_map(corpus_dir / name / f"{name}.bsp")
    levels = [a.light for a in sim.areas]
    good = sum(1 for v in levels if math.isfinite(v) and v >= 0)
    return len(levels), good, min(levels, default=0.0), max(levels, default=0.0)


def test_every_area_of_every_stock_map_gets_a_light_level(
    corpus_dir: Path, corpus_maps: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    results = run_per_map(light_range, corpus_dir, corpus_maps)
    for name, (count, good, low, high) in results.items():
        with capsys.disabled():
            print(f"\nlight {name}: {count} areas, level {low:.1f} to {high:.1f}")
        assert count > 0, name
        assert good == count, name
