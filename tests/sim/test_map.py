"""The simulator map built from the compiled fixture checkpoint map."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from mapgen.analyze.output import dumps
from mapgen.cli import main
from mapgen.model.bsp_entities import merge_script_entities, read_bsp_entities
from mapgen.model.mapscript import read_map_script
from mapgen.model.nav import Direction, load_nav
from mapgen.model.objectives import build_objective_graph
from mapgen.sim.map import (
    SimArea,
    SimEdge,
    SimMap,
    SimObjective,
    SimStage,
    SimZone,
    build_sim_map,
    read_sim_map,
    sim_map_document,
    write_sim_map,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"
BSP = FIXTURE / "fixture_checkpoint.bsp"


def test_every_nav_area_is_listed_with_connections_costs_and_visibility() -> None:
    nav = load_nav(FIXTURE / "fixture_checkpoint.nav")
    sim = build_sim_map(BSP)
    assert [a.id for a in sim.areas] == sorted(a.id for a in nav.areas)
    expected_links = {(a.id, other) for a in nav.areas for d in Direction for other in a.connections[d]}
    walked = {(e.source, e.target) for e in sim.edges}
    assert walked
    assert walked <= expected_links
    assert all(e.distance > 0 and e.seconds > 0 for e in sim.edges)
    for area in nav.areas:
        assert set(sim.visibility[area.id]) <= {a.id for a in nav.areas}
    seen = {a.id: {int(v) for v in a.visible_areas["area_id"]} for a in nav.areas if len(a.visible_areas)}
    assert seen, "the fixture nav carries visibility"
    for area_id, ids in seen.items():
        assert set(sim.visibility[area_id]) == ids


def test_every_stage_resolves_spawns_and_objective_to_nav_areas() -> None:
    nav = load_nav(FIXTURE / "fixture_checkpoint.nav")
    script = read_map_script(FIXTURE / "fixture_checkpoint.txt", "fixture_checkpoint")
    entities = merge_script_entities(read_bsp_entities(BSP, "fixture_checkpoint"), script)
    graph = build_objective_graph(entities, script, nav)
    sim = build_sim_map(BSP)
    assert graph.stages
    assert len(sim.stages) == len(graph.stages)
    ids = {a.id for a in sim.areas}
    for stage, expected in zip(sim.stages, graph.stages, strict=True):
        assert stage.objective is not None
        assert expected.objective is not None
        assert stage.objective.nav_areas == expected.objective.nav_areas
        assert stage.objective.nav_areas
        assert set(stage.objective.nav_areas) <= ids
        for zone, zone_expected in (
            (stage.attacker_spawn, expected.attacker_spawn),
            (stage.defender_spawn, expected.defender_spawn),
        ):
            assert zone is not None
            assert zone_expected is not None
            assert zone.nav_areas == tuple(sorted(zone_expected.nav_areas))
            assert zone.nav_areas
            assert set(zone.nav_areas) <= ids
            assert zone.spawn_points


def test_same_input_twice_writes_identical_bytes(tmp_path: Path) -> None:
    first = write_sim_map(build_sim_map(BSP), tmp_path / "a")
    second = write_sim_map(build_sim_map(BSP), tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()
    assert json.loads(first.read_bytes())["schema"] == {"name": "sim_map", "version": 1}


def test_written_file_reads_back_to_the_same_document(tmp_path: Path) -> None:
    sim = build_sim_map(BSP)
    again = read_sim_map(write_sim_map(sim, tmp_path), BSP)
    assert dumps(sim_map_document(again)) == dumps(sim_map_document(sim))


def test_collision_mesh_is_reachable_from_the_model() -> None:
    assert len(build_sim_map(BSP).collision_mesh().faces) > 0


def test_cli_writes_the_map_file(tmp_path: Path, capsys: object) -> None:
    bsp_dir = tmp_path / "in"
    shutil.copytree(FIXTURE, bsp_dir)
    assert main(["sim", "map", str(bsp_dir / "fixture_checkpoint.bsp"), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "fixture_checkpoint.simmap.json").is_file()


def test_map_can_be_built_in_code() -> None:
    sim = SimMap(
        "tiny",
        2,
        (SimArea(1, (0, 0, 0), 0, ((0, 0, 0),) * 4, None), SimArea(2, (64, 0, 0), 0, ((0, 0, 0),) * 4, None)),
        (SimEdge(1, 2, 64.0, 0.3, "walk"),),
        {1: (2,), 2: ()},
        (SimStage(0, SimObjective("cache", (64, 0, 0), (2,)), SimZone("a", 2, ((0, 0, 0),), (1,)), None),),
    )
    assert sim.graph()[1][2]["time"] == 0.3
    assert sim.sees(1, 2)
    assert not sim.sees(2, 1)
