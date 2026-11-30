"""Every spawn zone can walk to its stage's objective on the shipped nav meshes."""

from pathlib import Path

import pytest

from mapgen.model.bsp_entities import merge_script_entities, read_bsp_entities
from mapgen.model.mapscript import read_map_script
from mapgen.model.nav import load_nav
from mapgen.model.navgraph import build_nav_graph, unreachable_targets
from mapgen.model.objectives import build_objective_graph

pytestmark = pytest.mark.corpus


def unreachable_in_map(corpus_dir: Path, name: str) -> list[str]:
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


def test_every_spawn_zone_reaches_its_stage_objective(corpus_dir: Path, corpus_maps: list[str]) -> None:
    found = [line for name in corpus_maps for line in unreachable_in_map(corpus_dir, name)]
    assert not found, "\n".join(found)
