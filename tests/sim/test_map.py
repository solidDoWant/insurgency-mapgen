"""The simulator map built from the compiled fixture checkpoint map."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.cli import main
from mapgen.model.bsp_entities import merge_script_entities, read_bsp_entities
from mapgen.model.mapscript import read_map_script
from mapgen.model.nav import (
    VISIBLE_AREA_DTYPE,
    Direction,
    HidingSpot,
    HidingSpotFlag,
    NavArea,
    NavMesh,
    load_nav,
    with_light_intensity,
)
from mapgen.model.objectives import ObjectiveGraph, build_objective_graph
from mapgen.sim.map import (
    SimArea,
    SimEdge,
    SimMap,
    SimMapError,
    SimObjective,
    SimStage,
    SimZone,
    build_sim_map,
    read_sim_map,
    resolve_visibility,
    sim_map_document,
    sim_map_from_parts,
    visibility_matrix,
    visibility_path,
    write_sim_map,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"
BSP = FIXTURE / "fixture_checkpoint.bsp"


def test_every_nav_area_is_listed_with_connections_costs_and_visibility() -> None:
    nav = load_nav(FIXTURE / "fixture_checkpoint.nav")
    sim = build_sim_map(BSP)
    assert [a.id for a in sim.areas] == sorted(a.id for a in nav.areas)
    expected_links = {(a.id, other) for a in nav.areas for d in Direction for other in a.connections[d]}
    walked = {(e.source, e.target) for e in sim.edges if not e.inferred}
    assert walked
    # An inferred link joins areas the nav does not.
    assert not {(e.source, e.target) for e in sim.edges if e.inferred} & expected_links
    assert walked <= expected_links
    assert all(e.distance > 0 and e.seconds > 0 for e in sim.edges)
    assert any(sim.visible_from(a.id) for a in nav.areas), "the fixture nav carries visibility"


# The fixture nav's stored lists (area: inherit source, own entries as (id, attribute)):
#   1: from 5, [(1, 2)]            2: from 9, [(2, 2)]       3: from 5, [(1, 1), (3, 2)]
#   5: none, [(1, 3), (2, 1), (3, 1), (9, 2), (5, 2), (10, 2)]
#   9: none, [(1, 1), (2, 1), (3, 1), (5, 2), (10, 2), (9, 2)]    10: from 9, []
# Attribute 2 (completely visible without bit 0) does not count as visible.
FIXTURE_VISIBILITY = {
    1: (2, 3),  # inherits 1, 2, 3 from area 5; its own (1, 2) takes 1 away
    2: (1, 3),  # inherits 1, 2, 3 from area 9; its own (2, 2) takes 2 away
    3: (1, 2),  # inherits 1, 2, 3 from area 5; its own (3, 2) takes 3 away, (1, 1) keeps 1
    5: (1, 2, 3),
    9: (1, 2, 3),
    10: (1, 2, 3),  # no entries of its own: exactly area 9's list
}


def test_fixture_visibility_is_inherited_then_overridden_entry_by_entry() -> None:
    sim = build_sim_map(BSP)
    assert {a.id: sim.visible_from(a.id) for a in sim.areas} == FIXTURE_VISIBILITY
    assert sim.sees(1, 2)
    assert not sim.sees(1, 1)
    assert not sim.sees(5, 9)


def _area(area_id: int, inherit: int, entries: list[tuple[int, int]]) -> NavArea:
    return NavArea(
        id=area_id,
        attributes=0,
        north_west=(0.0, 0.0, 0.0),
        south_east=(64.0, 64.0, 0.0),
        north_east_z=0.0,
        south_west_z=0.0,
        connections=((), (), (), ()),
        hiding_spots=(),
        encounter_paths=(),
        place_index=0,
        ladders_up=(),
        ladders_down=(),
        earliest_occupy_times=(0.0, 0.0),
        light_intensity=(0.0, 0.0, 0.0, 0.0),
        visible_areas=np.array(entries, dtype=VISIBLE_AREA_DTYPE),
        inherit_visibility_from=inherit,
        insurgency_area_data=0,
    )


def _seen(areas: list[NavArea]) -> dict[int, tuple[int, ...]]:
    sim = SimMap("t", None, (), (), resolve_visibility(_nav(areas)), ())
    ids = sorted(a.id for a in areas)
    rows = np.unpackbits(sim.visibility, axis=1, count=len(ids)).astype(bool)
    return {ids[i]: tuple(ids[j] for j in np.flatnonzero(rows[i])) for i in range(len(ids))}


def _nav(areas: list[NavArea]) -> NavMesh:
    return NavMesh(16, 4, 0, True, (), False, tuple(areas), ())


def test_attribute_zero_removes_an_inherited_area() -> None:
    seen = _seen([_area(1, 0, [(2, 1), (3, 1)]), _area(2, 1, [(3, 0)]), _area(3, 0, [])])
    assert seen[2] == (2,)
    assert seen[1] == (2, 3)


def test_only_bit_zero_of_the_attribute_counts_as_visible() -> None:
    seen = _seen([_area(1, 0, [(1, 1), (2, 2), (3, 3)]), _area(2, 0, []), _area(3, 0, [])])
    assert seen[1] == (1, 3)


def test_own_entry_with_bit_zero_adds_an_area_the_source_does_not_list() -> None:
    seen = _seen([_area(1, 0, [(1, 1)]), _area(2, 1, [(3, 1)]), _area(3, 0, [])])
    assert seen[2] == (1, 3)


def test_inherit_chain_follows_one_level_as_the_game_does() -> None:
    # 3 inherits from 2, which inherits from 1: 3 starts from 2's stored list only.
    seen = _seen([_area(1, 0, [(1, 1)]), _area(2, 1, [(2, 1)]), _area(3, 2, [])])
    assert seen[2] == (1, 2)
    assert seen[3] == (2,)


def test_inherit_cycle_resolves_without_looping() -> None:
    seen = _seen([_area(1, 2, [(1, 1)]), _area(2, 1, [(2, 1)])])
    assert seen == {1: (1, 2), 2: (1, 2)}


def test_missing_inherit_source_and_unknown_entries_are_ignored() -> None:
    seen = _seen([_area(1, 99, [(2, 1), (77, 1)]), _area(2, 0, [])])
    assert seen == {1: (2,), 2: ()}


def test_first_of_duplicate_entries_wins_as_the_game_lookup_does() -> None:
    seen = _seen([_area(1, 0, [(2, 1), (2, 0)]), _area(2, 0, [])])
    assert seen[1] == (2,)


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
    assert visibility_path(first).read_bytes() == visibility_path(second).read_bytes()
    document = json.loads(first.read_bytes())
    assert document["schema"] == {"name": "sim_map", "version": 15}
    assert "visibility" not in document
    nav_hash = hashlib.sha256((FIXTURE / "fixture_checkpoint.nav").read_bytes()).hexdigest()
    assert document["nav_sha256"] == nav_hash
    assert np.load(visibility_path(first))["nav_sha256"][0].decode() == nav_hash


def test_written_file_reads_back_to_the_same_document(tmp_path: Path) -> None:
    sim = build_sim_map(BSP)
    again = read_sim_map(write_sim_map(sim, tmp_path), BSP)
    assert dumps(sim_map_document(again)) == dumps(sim_map_document(sim))
    assert np.array_equal(again.visibility, sim.visibility)


@pytest.mark.parametrize("version", [2, 3, 4, 5])
def test_files_of_an_older_version_refuse_to_load(tmp_path: Path, version: int) -> None:
    # They have no ladders or surfaces outside the nav, versions before 5 have no light level per
    # area, and versions 2 and 3 put every eye at the standing height.
    path = write_sim_map(build_sim_map(BSP), tmp_path)
    document = json.loads(path.read_bytes())
    document["schema"]["version"] = version
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(SimMapError, match="unsupported schema"):
        read_sim_map(path, BSP)


def test_files_from_different_navs_refuse_to_load(tmp_path: Path) -> None:
    sim = build_sim_map(BSP)
    first = write_sim_map(sim, tmp_path / "a")
    other = SimMap(sim.map_name, sim.attacking_team, sim.areas, sim.edges, sim.visibility, sim.stages, BSP, "0" * 64)
    second = write_sim_map(other, tmp_path / "b")
    shutil.copyfile(visibility_path(second), visibility_path(first))
    with pytest.raises(SimMapError, match="different \\.nav"):
        read_sim_map(first, BSP)


def test_missing_visibility_file_fails_to_load(tmp_path: Path) -> None:
    first = write_sim_map(build_sim_map(BSP), tmp_path)
    visibility_path(first).unlink()
    with pytest.raises(SimMapError, match="visibility file"):
        read_sim_map(first, BSP)


def test_collision_mesh_is_reachable_from_the_model() -> None:
    assert len(build_sim_map(BSP).collision_mesh().faces) > 0


def test_cli_writes_the_map_file(tmp_path: Path, capsys: object) -> None:
    bsp_dir = tmp_path / "in"
    shutil.copytree(FIXTURE, bsp_dir)
    assert main(["sim", "map", str(bsp_dir / "fixture_checkpoint.bsp"), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "fixture_checkpoint.simmap.json").is_file()
    assert (tmp_path / "out" / "fixture_checkpoint.simvis.npy").is_file()


def test_cli_writes_to_the_sim_cache_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAPGEN_SIM_CACHE", str(tmp_path / "cache"))
    assert main(["sim", "map", str(BSP)]) == 0
    assert (tmp_path / "cache" / "fixture_checkpoint.simmap.json").is_file()


def test_map_can_be_built_in_code() -> None:
    origin = (0, 0, 0)
    corners = (origin, origin, origin, origin)
    sim = SimMap(
        "tiny",
        2,
        (SimArea(1, (0, 0, 0), 0, corners, None), SimArea(2, (64, 0, 0), 0, corners, None)),
        (SimEdge(1, 2, 64.0, 0.3, "walk"),),
        visibility_matrix((1, 2), {1: (2,)}),
        (SimStage(0, SimObjective("cache", (64, 0, 0), (2,)), SimZone("a", 2, ((0, 0, 0),), (1,)), None),),
    )
    assert sim.graph()[1][2]["time"] == 0.3
    assert sim.sees(1, 2)
    assert not sim.sees(2, 1)


def test_a_map_file_keeps_the_hiding_spots_and_the_corner_light_of_the_nav(tmp_path: Path) -> None:
    nav = load_nav(BSP.with_suffix(".nav"))
    lights = {nav.areas[0].id: (0.1, 0.2, 0.3, 0.4)}
    spot = HidingSpot(1, (10.0, 20.0, 5.0), HidingSpotFlag.EXPOSED, None)
    lit = with_light_intensity(nav, lights)
    lit = replace(lit, areas=(replace(lit.areas[0], hiding_spots=(spot,)), *lit.areas[1:]))
    sim = sim_map_from_parts("spots", lit, ObjectiveGraph("spots", None, (), ()))
    back = read_sim_map(write_sim_map(replace(sim, nav_sha256="ab" * 32), tmp_path))
    first = next(a for a in back.areas if a.id == nav.areas[0].id)
    assert first.hiding_spots == ((10.0, 20.0, 5.0),)
    assert first.hiding_spot_flags == (HidingSpotFlag.EXPOSED,)
    assert first.corner_light == pytest.approx((0.1, 0.2, 0.3, 0.4))
    # The other areas keep what the nav holds.
    held = {a.id: a for a in nav.areas}
    for area in (a for a in back.areas if a.id != nav.areas[0].id):
        spots = [s.position for s in held[area.id].hiding_spots]
        assert np.asarray(area.hiding_spots).reshape(-1, 3) == pytest.approx(np.asarray(spots).reshape(-1, 3), abs=1e-5)
        assert area.hiding_spot_flags == tuple(s.flags for s in held[area.id].hiding_spots)
        assert area.corner_light == pytest.approx(held[area.id].light_intensity, abs=1e-5)
