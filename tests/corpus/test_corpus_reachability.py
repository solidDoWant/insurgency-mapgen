"""Every spawn zone reaches its stage objective on the shipped nav, except the gaps the operator confirmed."""

import json
from pathlib import Path

import pytest

from mapgen.corpus.roles import STOCK_MAPS
from mapgen.model.bsp_entities import merge_script_entities, read_bsp_entities
from mapgen.model.mapscript import read_map_script
from mapgen.model.nav import load_nav
from mapgen.model.navgraph import build_nav_graph, unreachable_targets
from mapgen.model.objectives import build_objective_graph

from .passes import run_per_map

pytestmark = pytest.mark.corpus

EXPECTED = json.loads((Path(__file__).parent / "expected.json").read_text())["unreachable_spawns"]


def unreachable_in_map(corpus_dir: Path, name: str) -> list[str]:
    """One line per stage and side whose spawn cannot reach the objective."""
    folder = corpus_dir / name
    script = read_map_script(folder / f"{name}.txt", name)
    entities = merge_script_entities(read_bsp_entities(folder / f"{name}.bsp", name), script)
    mesh = load_nav(folder / f"{name}.nav")
    graph = build_objective_graph(entities, script, mesh)
    nav = build_nav_graph(mesh)
    found = []
    for stage in graph.stages:
        if stage.objective is None:
            continue
        for role, zone in (("attacker", stage.attacker_spawn), ("defender", stage.defender_spawn)):
            if zone is None:
                continue
            if not zone.nav_areas or not stage.objective.nav_areas:
                found.append(f"{name} stage {stage.index}: {role} spawn {zone.name} or the objective has no nav areas")
            elif set(unreachable_targets(nav, zone.nav_areas, stage.objective.nav_areas)) == set(
                stage.objective.nav_areas
            ):
                found.append(f"{name} stage {stage.index}: {role} spawn {zone.name} cannot reach the objective")
    return found


def expected_lines(name: str) -> list[str]:
    return [
        f"{name} stage {row['stage']}: {row['role']} spawn {row['zone']} cannot reach the objective"
        for row in EXPECTED.get(name, [])
    ]


def test_every_spawn_zone_reaches_its_stage_objective_except_the_confirmed_gaps(
    corpus_dir: Path, corpus_maps: list[str]
) -> None:
    # The confirmed gaps are facts of the stock maps; a workshop map has none recorded.
    names = [name for name in corpus_maps if name in STOCK_MAPS]
    if not names:
        pytest.skip("no stock map among the corpus maps")
    found = sorted(line for lines in run_per_map(unreachable_in_map, corpus_dir, names).values() for line in lines)
    expected = sorted(line for name in names for line in expected_lines(name))
    assert found == expected, (
        f"unexpected: {sorted(set(found) - set(expected))}; missing: {sorted(set(expected) - set(found))}"
    )
