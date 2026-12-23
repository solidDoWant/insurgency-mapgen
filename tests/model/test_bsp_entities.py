"""BSP entity reader: spawn-point assignment and script merge on data built here; corpus BSPs on the VM."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from srctools.bsp import BSP

from mapgen.model.bsp_entities import (
    CHECKPOINT_CLASSES,
    CheckpointEntities,
    CheckpointEntity,
    Volume,
    assign_spawn_points,
    merge_script_entities,
    read_bsp_entities,
)
from mapgen.model.mapscript import parse_map_script, read_map_script


def _box(lo: tuple[float, float, float], hi: tuple[float, float, float]) -> Volume:
    rows = []
    for axis in range(3):
        plus = [0.0, 0.0, 0.0, 0.0]
        plus[axis], plus[3] = 1.0, hi[axis]
        minus = [0.0, 0.0, 0.0, 0.0]
        minus[axis], minus[3] = -1.0, -lo[axis]
        rows += [plus, minus]
    return Volume((np.array(rows),))


def _wedge() -> Volume:
    """A triangular prism: the box (0..10)^2 cut by x + y <= 10."""
    box = _box((0, 0, 0), (10, 10, 10)).brushes[0]
    return Volume((np.vstack([box, [[1.0, 1.0, 0.0, 10.0]]]),))


def _zone(name: str, team: int, volume: Volume) -> CheckpointEntity:
    return CheckpointEntity("ins_spawnzone", name, team, True, (0.0, 0.0, 0.0), None, volume=volume)


def _point(team: int, at: tuple[float, float, float]) -> CheckpointEntity:
    return CheckpointEntity("ins_spawnpoint", None, team, True, at, None)


def test_spawn_point_goes_to_the_zone_of_its_team_that_contains_it() -> None:
    zones = [_zone("a", 2, _box((0, 0, 0), (10, 10, 10))), _zone("b", 3, _box((0, 0, 0), (10, 10, 10)))]
    out = assign_spawn_points([*zones, _point(3, (5, 5, 5))])
    point = out[-1]
    assert (point.spawn_zones, point.orphaned) == (("b",), False)


def test_spawn_point_where_two_zones_overlap_belongs_to_both() -> None:
    zones = [_zone("a", 2, _box((0, 0, 0), (10, 10, 10))), _zone("b", 2, _box((5, 0, 0), (15, 10, 10)))]
    first, both = assign_spawn_points([*zones, _point(2, (2, 5, 5)), _point(2, (7, 5, 5))])[2:]
    assert first.spawn_zones == ("a",)
    assert both.spawn_zones == ("a", "b")


def test_spawn_point_outside_every_zone_or_in_the_wrong_teams_zone_is_orphaned() -> None:
    zones = [_zone("a", 2, _box((0, 0, 0), (10, 10, 10)))]
    outside, wrong_team = assign_spawn_points([*zones, _point(2, (11, 5, 5)), _point(3, (5, 5, 5))])[1:]
    assert (outside.spawn_zones, outside.orphaned) == ((), True)
    assert (wrong_team.spawn_zones, wrong_team.orphaned) == ((), True)


def test_containment_uses_brush_planes_not_the_bounding_box() -> None:
    zones = [_zone("w", 2, _wedge())]
    inside, cut_corner = assign_spawn_points([*zones, _point(2, (2, 2, 5)), _point(2, (9, 9, 5))])[1:]
    assert inside.spawn_zones == ("w",)
    assert cut_corner.orphaned


def test_point_on_the_boundary_is_contained_and_just_past_it_is_not() -> None:
    zones = [_zone("a", 2, _box((0, 0, 0), (10, 10, 10)))]
    on_face, past = assign_spawn_points([*zones, _point(2, (10, 5, 5)), _point(2, (10.5, 5, 5))])[1:]
    assert on_face.spawn_zones == ("a",)
    assert past.orphaned


SCRIPT = """
"x.txt"
{
    "checkpoint"
    {
        "AttackingTeam" "security"
        "controlpoint" "cp1"
        "entities"
        {
            "obj_weapon_cache"
            {
                "origin" "1 2 3"
                "targetname" "cache_a"
                "teamnumber" "3"
            }
            "prop_dynamic"
            {
                "origin" "9 9 9"
            }
        }
    }
}
"""


def test_script_entities_are_merged_marked_as_script_and_other_classes_dropped() -> None:
    bsp_side = CheckpointEntity("point_controlpoint", "cp1", None, True, (0.0, 0.0, 0.0), None)
    merged = merge_script_entities(CheckpointEntities("x", (bsp_side,)), parse_map_script(SCRIPT, "x"))
    assert [(e.classname, e.source) for e in merged.entities] == [
        ("obj_weapon_cache", "script"),
        ("point_controlpoint", "bsp"),
    ]
    cache = merged.entities[0]
    assert (cache.targetname, cache.team, cache.origin) == ("cache_a", 3, (1.0, 2.0, 3.0))


@pytest.mark.corpus
def test_corpus_bsps_list_every_checkpoint_entity_with_world_bounds(corpus_dir: Path, corpus_maps: list[str]) -> None:
    for name in corpus_maps:
        path = corpus_dir / name / f"{name}.bsp"
        bsp = BSP(path)
        bsp.read()
        expected = Counter(e["classname"] for e in bsp.ents.entities if e["classname"] in CHECKPOINT_CLASSES)
        result = read_bsp_entities(path)
        assert Counter(e.classname for e in result.entities) == expected, name
        zones = result.of_class("ins_spawnzone")
        for ent in result.entities:
            if ent.classname in ("ins_spawnzone", "trigger_capture_zone", "ins_blockzone"):
                assert ent.bounds is not None, (name, ent.targetname)
            for held_by in ent.spawn_zones:
                assert any(
                    z.bounds is not None
                    and z.team == ent.team
                    and z.targetname == held_by
                    and all(z.bounds[0][i] - 0.01 <= ent.origin[i] <= z.bounds[1][i] + 0.01 for i in range(3))
                    for z in zones
                ), (name, ent.origin)
            assert ent.orphaned == (ent.classname == "ins_spawnpoint" and not ent.spawn_zones)


@pytest.mark.corpus
def test_corpus_reading_twice_gives_equal_entities(corpus_dir: Path, corpus_maps: list[str]) -> None:
    name = corpus_maps[0]
    path = corpus_dir / name / f"{name}.bsp"
    first, second = read_bsp_entities(path), read_bsp_entities(path)
    assert [(e.classname, e.targetname, e.origin, e.bounds, e.spawn_zones) for e in first.entities] == [
        (e.classname, e.targetname, e.origin, e.bounds, e.spawn_zones) for e in second.entities
    ]


@pytest.mark.corpus
def test_ministry_caches_come_from_the_script(corpus_dir: Path) -> None:
    base = corpus_dir / "ministry_coop"
    merged = merge_script_entities(
        read_bsp_entities(base / "ministry_coop.bsp"), read_map_script(base / "ministry_coop.txt")
    )
    caches = merged.of_class("obj_weapon_cache")
    assert caches
    assert all(c.source == "script" for c in caches)
    assert any(c.origin == (2457.0, -1057.0, 32.0) for c in caches)
