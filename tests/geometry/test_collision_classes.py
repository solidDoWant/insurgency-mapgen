"""Which brush entity classes go into the collision mesh, which are left out, and which the exporter does not know."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from srctools.bsp import BSP

from mapgen.geometry.collision import (
    collision_brushes,
    load_collision_mesh,
    mesh_from_brushes,
    toggle_brushes,
    unknown_brush_classes,
    water_volumes,
)

BOX = Path(__file__).parent.parent / "fixtures" / "fixture_box" / "fixture_box.bsp"


def _as_entity(classname: str, **keys: str) -> Any:
    """The fixture room's world brushes, handed to one brush entity of `classname` instead of the world."""
    bsp = BSP(BOX)
    world_entity, world_model = next((e, m) for e, m in bsp.bmodels.items() if e["classname"] == "worldspawn")
    entity = bsp.ents.create_ent(classname=classname, **keys)
    return SimpleNamespace(
        ents=SimpleNamespace(by_class={"worldspawn": [bsp.ents.create_ent(classname="worldspawn")]}),
        bmodels={entity: world_model},
        brushes=bsp.brushes,
        world=world_entity,
    )


def _faces(classname: str, **keys: str) -> int:
    return len(mesh_from_brushes(collision_brushes(_as_entity(classname, **keys))).faces)


@pytest.mark.parametrize(
    ("classname", "keys"),
    [
        ("func_brush", {}),
        ("func_BRUSH", {}),
        ("FUNC_WALL", {}),
        ("func_lod", {}),
        ("func_lod", {"Solid": "0"}),
    ],
)
def test_solid_brush_entities_are_kept_whatever_the_case_of_their_class(classname: str, keys: dict[str, str]) -> None:
    assert _faces(classname, **keys) > 0


@pytest.mark.parametrize(
    ("classname", "keys"),
    [
        ("func_lod", {"Solid": "1"}),
        ("func_brush", {"Solidity": "1"}),
        ("func_door", {}),
        ("func_illusionary", {}),
    ],
)
def test_brush_entities_a_player_passes_or_that_move_are_left_out(classname: str, keys: dict[str, str]) -> None:
    assert _faces(classname, **keys) == 0


def test_a_brush_class_the_exporter_does_not_know_is_named_with_its_count() -> None:
    bsp = _as_entity("func_mystery_wall")
    bsp.bmodels[bsp.world] = None
    assert unknown_brush_classes(bsp) == {"func_mystery_wall": 1}


@pytest.mark.parametrize("classname", ["func_lod", "FUNC_BRUSH", "func_door", "trigger_hurt", "ins_spawnzone"])
def test_known_brush_classes_are_not_reported(classname: str) -> None:
    assert unknown_brush_classes(_as_entity(classname)) == {}


@pytest.mark.parametrize(
    ("classname", "keys", "solid"),
    [
        ("func_brush", {"Solidity": "0", "StartDisabled": "1"}, False),
        ("func_brush", {"Solidity": "0", "StartDisabled": "0"}, True),
        ("func_brush", {"StartDisabled": "1"}, False),
        ("func_brush", {"Solidity": "2", "StartDisabled": "1"}, True),
        ("func_brush", {"Solidity": "1", "StartDisabled": "0"}, False),
        ("func_wall_toggle", {"spawnflags": "1"}, False),
        ("func_wall_toggle", {"spawnflags": "0"}, True),
        ("func_wall", {"StartDisabled": "1"}, True),
    ],
)
def test_a_brush_entity_follows_its_state_at_the_start_of_the_round(
    classname: str, keys: dict[str, str], solid: bool
) -> None:
    assert (_faces(classname, **keys) > 0) is solid


def test_toggleable_brushes_are_listed_with_their_start_state() -> None:
    bsp = _as_entity("func_wall_toggle", targetname="gate", spawnflags="1")
    found = toggle_brushes(bsp)
    assert found
    assert {(t.classname, t.targetname, t.starts_solid) for t in found} == {("func_wall_toggle", "gate", False)}
    assert [t.brush for t in found] == sorted(t.brush for t in found)


@pytest.mark.parametrize(
    ("classname", "keys"), [("func_brush", {"Solidity": "2"}), ("func_brush", {"Solidity": "1"}), ("func_wall", {})]
)
def test_entities_that_never_toggle_are_not_listed(classname: str, keys: dict[str, str]) -> None:
    assert toggle_brushes(_as_entity(classname, **keys)) == []


def _box_faces(camera: str | None) -> int:
    bsp = BSP(BOX)
    if camera is not None:
        bsp.ents.create_ent(classname="sky_camera", origin=camera)
    return len(mesh_from_brushes(collision_brushes(bsp)).faces)


def test_everything_in_the_area_of_the_sky_camera_is_left_out() -> None:
    assert _box_faces("-128 -128 64") == 0


def test_brushes_outside_the_area_of_the_sky_camera_stay() -> None:
    # A camera in solid space outside the room is in no area.
    assert _box_faces("-5000 -5000 5000") > 0


def test_a_map_without_a_sky_camera_keeps_its_brushes() -> None:
    assert _box_faces(None) > 0


def test_displacements_in_the_area_of_the_sky_camera_are_left_out(tmp_path: Path) -> None:
    slope = BOX.parent.parent / "fixture_slope" / "fixture_slope.bsp"
    bsp = BSP(slope)
    bsp.ents.create_ent(classname="sky_camera", origin="-200 0 64")
    bsp.save(str(tmp_path / "sky.bsp"))
    assert len(load_collision_mesh(tmp_path / "sky.bsp").faces) == 0
    assert len(load_collision_mesh(slope).faces) > 0


RULES_BSP = BOX.parent.parent / "collision_rules" / "collision_rules.bsp"
# Pad centres of the control, no-physics, no-hull and no-ray displacements.
PAD_X = {"control": -768.0, "no_physics": -512.0, "no_hull": -256.0, "no_ray": 0.0}


@pytest.mark.parametrize(
    ("pad", "stands", "stops_bullet"),
    [("control", True, True), ("no_physics", True, True), ("no_hull", False, True), ("no_ray", True, False)],
)
def test_displacement_collision_flags_decide_standing_and_sight(pad: str, stands: bool, stops_bullet: bool) -> None:
    mesh = load_collision_mesh(RULES_BSP)
    x = PAD_X[pad]
    floor = float(mesh.floor_below([(x, -384.0, 40.0)])[0])
    assert (abs(floor) < 1.0) is stands
    assert mesh.visible((x, -384.0, 40.0), (x, -384.0, -8.0)) is (not stops_bullet)


def test_water_is_listed_as_a_volume_and_a_floor_query_reaches_its_bottom() -> None:
    # The pool of the rules fixture: a 256 by 96 box from the ground up to 48 units.
    volumes = water_volumes(BSP(RULES_BSP))
    assert [(v.kind, v.low, v.high) for v in volumes] == [("water", (-128.0, 384.0, 0.0), (128.0, 480.0, 48.0))]
    assert abs(float(load_collision_mesh(RULES_BSP).floor_below([(0.0, 432.0, 60.0)])[0])) < 1.0


def test_a_map_without_water_has_no_water_volumes() -> None:
    assert water_volumes(BSP(BOX)) == []
