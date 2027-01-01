"""Which brush entity classes go into the collision mesh, which are left out, and which the exporter does not know."""

from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from srctools.bsp import BSP, BSP_LUMPS, Brush, BrushSide, Plane, TexData, TexInfo
from srctools.const import BSPContents, SurfFlags
from srctools.math import Vec

from mapgen.geometry.collision import (
    FLOOR_BRUSH_ENTITIES,
    collision_brushes,
    labelled_collision_brushes,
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
        ("func_breakable", {}),
        ("FUNC_BREAKABLE_SURF", {}),
    ],
)
def test_solid_brush_entities_are_kept_whatever_the_case_of_their_class(classname: str, keys: dict[str, str]) -> None:
    assert _faces(classname, **keys) > 0


@pytest.mark.parametrize(
    ("classname", "keys"),
    [
        ("func_lod", {"Solid": "1"}),
        ("func_brush", {"Solidity": "1"}),
        ("func_illusionary", {}),
        ("func_detail_blocker", {}),
        ("func_teamblocker", {"teamNum": "2"}),
        ("func_nav_blocker", {"teamToBlock": "-1"}),
        ("func_nav_avoid", {}),
        ("func_elevator", {}),
        ("FUNC_DETAIL_BLOCKER", {}),
        ("fog_volume", {}),
        ("func_precipitation_blocker", {}),
    ],
)
def test_brush_entities_a_player_passes_or_that_move_are_left_out(classname: str, keys: dict[str, str]) -> None:
    assert _faces(classname, **keys) == 0


def test_a_brush_class_the_exporter_does_not_know_is_named_with_its_count() -> None:
    bsp = _as_entity("func_mystery_wall")
    bsp.bmodels[bsp.world] = None
    assert unknown_brush_classes(bsp) == {"func_mystery_wall": 1}


@pytest.mark.parametrize(
    "classname",
    [
        "func_lod",
        "FUNC_BRUSH",
        "func_breakable",
        "func_breakable_surf",
        "func_door",
        "func_door_rotating",
        "trigger_hurt",
        "ins_spawnzone",
        "func_detail_blocker",
        "func_teamblocker",
        "func_nav_blocker",
        "func_nav_avoid",
        "func_elevator",
        "fog_volume",
        "func_precipitation_blocker",
    ],
)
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


def test_a_bsp_that_was_used_before_gives_the_same_mesh_as_a_fresh_one(tmp_path: Path) -> None:
    bsp = BSP(BOX)
    bsp.ents.create_ent(classname="sky_camera", origin="-128 -128 64")
    bsp.save(str(tmp_path / "sky.bsp"))
    used = BSP(tmp_path / "sky.bsp")
    assert used.bmodels  # parsing them empties the raw lumps that the sky areas are read from

    assert len(mesh_from_brushes(collision_brushes(used)).faces) == 0
    assert len(load_collision_mesh(tmp_path / "sky.bsp", bsp=used).faces) == 0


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


def _bounds(classname: str, **keys: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    mesh = mesh_from_brushes(collision_brushes(_as_entity(classname, **keys)))
    return tuple(mesh.vertices.min(axis=0).tolist()), tuple(mesh.vertices.max(axis=0).tolist())


@pytest.mark.parametrize("classname", ["func_door", "func_door_rotating", "FUNC_DOOR"])
def test_a_closed_door_is_solid_where_it_stands(classname: str) -> None:
    assert _bounds(classname) == _bounds("func_wall")


@pytest.mark.parametrize("open_at_start", ["0", "1"])
@pytest.mark.parametrize("classname", ["func_door", "func_door_rotating"])
def test_a_door_stands_at_its_origin(classname: str, open_at_start: str) -> None:
    # The compiler keeps the brushes of an entity relative to its origin.
    keys = {"spawnflags": open_at_start, "movedir": "0 0 1"}
    at_zero, moved = _bounds(classname, **keys), _bounds(classname, origin="100 -40 8", **keys)
    for before, after in zip(at_zero, moved, strict=True):
        assert after == pytest.approx((before[0] + 100, before[1] - 40, before[2] + 8))


def test_a_door_that_starts_open_stands_one_size_along_movedir_away() -> None:
    (low, high) = _bounds("func_wall")
    (open_low, open_high) = _bounds("func_door", spawnflags="1", movedir="0 0 1")
    size_x = high[0] - low[0]
    assert open_low == pytest.approx((low[0] + size_x, low[1], low[2]))
    assert open_high == pytest.approx((high[0] + size_x, high[1], high[2]))


def test_the_lip_of_a_door_that_starts_open_shortens_its_move() -> None:
    (low, _) = _bounds("func_wall")
    (open_low, _) = _bounds("func_door", spawnflags="1", movedir="0 90 0", lip="10")
    (_, high) = _bounds("func_wall")
    assert open_low == pytest.approx((low[0], low[1] + (high[1] - low[1]) - 10, low[2]))


@pytest.mark.parametrize(("movedir", "sign"), [("0 -1 0", 1), ("0 -2 0", -1)])
def test_a_door_that_opens_up_or_down_moves_along_z(movedir: str, sign: int) -> None:
    (low, high) = _bounds("func_wall")
    (open_low, _) = _bounds("func_door", spawnflags="1", movedir=movedir)
    assert open_low[2] == pytest.approx(low[2] + sign * (high[2] - low[2]))


def test_a_door_without_the_starts_open_flag_does_not_move_whatever_its_movedir() -> None:
    assert _bounds("func_door", spawnflags="0", movedir="0 0 1") == _bounds("func_wall")


@pytest.mark.parametrize("classname", sorted(FLOOR_BRUSH_ENTITIES))
def test_moving_and_pressable_brushes_are_floor_where_they_rest_but_not_solid(classname: str) -> None:
    bsp = _as_entity(classname.upper())
    floor = list(labelled_collision_brushes(bsp, floor_only=True))
    assert [label for label, _ in floor] == [classname] * len(floor)
    assert len(floor) > 0
    assert len(list(collision_brushes(bsp))) == 0


@pytest.mark.parametrize("classname", ["func_brush", "func_door", "func_illusionary", "func_clip_vphysics"])
def test_other_brush_entities_are_not_floor(classname: str) -> None:
    assert list(labelled_collision_brushes(_as_entity(classname), floor_only=True)) == []


def _lift_map(tmp_path: Path) -> Path:
    """The collision-rules map with its always-solid `func_brush` (a box 64 wide, x -32..32, y -256..-128, z 0..128
    on the hall's ground) turned into a moving platform."""
    source = Path(__file__).parent.parent / "fixtures" / "collision_rules" / "collision_rules.bsp"
    bsp = BSP(source)
    entity = next(e for e in bsp.bmodels if e["targetname", ""] == "brush_always_solid")
    entity["classname"] = "func_movelinear"
    out = tmp_path / "lift.bsp"
    bsp.save(str(out))
    return out


def test_a_moving_platform_is_floor_for_a_player_but_sight_passes_through_it(tmp_path: Path) -> None:
    path = _lift_map(tmp_path)
    with_clip = load_collision_mesh(path, player_clip=True)
    without = load_collision_mesh(path, player_clip=False)
    above = [[0.0, -192.0, 300.0]]
    across = ((-100.0, -192.0, 64.0), (100.0, -192.0, 64.0))
    assert with_clip.floor_below(above)[0] == 128.0
    assert without.floor_below(above)[0] != 128.0
    assert with_clip.visible(*across)
    assert without.visible(*across)
    assert not with_clip.walkable(*across)
    assert without.walkable(*across)


def test_a_wall_toggle_stands_as_compiled_whatever_its_angles_say() -> None:
    """The fixture's bar is compiled along x with angles that would turn it along y; the game left it along x."""
    bsp = BSP(Path(__file__).parent.parent / "fixtures" / "collision_rules" / "collision_rules.bsp")
    model = next(m for e, m in bsp.bmodels.items() if e["targetname"] == "brush_angles")
    bars = [planes for source, planes in labelled_collision_brushes(bsp) if source == "func_wall_toggle"]
    points = mesh_from_brushes(bars).vertices
    assert points.min(axis=0) == pytest.approx(tuple(model.mins))
    assert points.max(axis=0) == pytest.approx(tuple(model.maxes))


@pytest.mark.parametrize(("classname", "turned"), [("func_wall", False), ("func_brush", True)])
def test_only_a_func_wall_loses_its_angles(classname: str, turned: bool) -> None:
    def low(**keys: str) -> Any:
        return (
            mesh_from_brushes(collision_brushes(_as_entity(classname, **keys))).vertices.min(axis=0).round(3).tolist()
        )

    assert (low() != low(angles="0 45 0")) == turned


def _a_map_over_its_sky_room() -> Any:
    """A made-up map: the miniature room of the sky (area 1) lies 936 units under a floor. The floor and the walls of
    the room are in one leaf only, the solid one between the two spaces, as in maps where it reaches that far."""
    room = ((-64, -64, -1064), (64, 64, -936))
    texture = TexInfo(
        Vec(), 0.0, Vec(), 0.0, Vec(), 0.0, Vec(), 0.0, SurfFlags.NONE, TexData("tools/test", Vec(), 64, 64)
    )

    def box(low: tuple[int, int, int], high: tuple[int, int, int]) -> Brush:
        sides = []
        for axis in range(3):
            normal = [0.0, 0.0, 0.0]
            normal[axis] = 1.0
            sides += [Plane(Vec(*normal), high[axis]), Plane(-Vec(*normal), -low[axis])]
        return Brush(BSPContents.SOLID, [BrushSide(plane, texture, -1, False) for plane in sides])

    brushes = [
        box((-64, -64, -1080), (64, 64, -1064)),  # the floor of the room
        box((64, -64, -1064), (80, 64, -936)),  # a wall of the room
        box((-512, -512, -16), (512, 512, 0)),  # the floor of the map
    ]

    def leaf(contents: int, area: int, low: tuple[int, ...], high: tuple[int, ...], count: int) -> bytes:
        return struct.pack("<ihH6h4Hhh", contents, 0, area, *low, *high, 0, 0, 0, count, -1, 0)

    def lump(data: bytes) -> Any:
        return SimpleNamespace(data=data, version=1)

    leaves = [
        leaf(1, 0, (-512, -512, -1080), (512, 512, 0), len(brushes)),
        leaf(0, 1, *room, 0),
        leaf(0, 2, (-512, -512, 0), (512, 512, 512), 0),
    ]
    # Above z = 0 the map, below it the room.
    node = struct.pack("<i2i6hHHhh", 0, -1 - 2, -1 - 1, -512, -512, -1080, 512, 512, 512, 0, 0, 0, 0)
    entities = BSP(BOX).ents
    world = entities.create_ent(classname="worldspawn")
    camera = entities.create_ent(classname="sky_camera", origin="0 0 -1000")
    return SimpleNamespace(
        ents=SimpleNamespace(by_class={"worldspawn": [world], "sky_camera": [camera]}),
        lumps={
            BSP_LUMPS.LEAFS: lump(b"".join(leaves)),
            BSP_LUMPS.NODES: lump(node),
            BSP_LUMPS.PLANES: lump(struct.pack("<4fi", 0, 0, 1, 0, 2)),
            BSP_LUMPS.MODELS: lump(bytes(48)),
            BSP_LUMPS.LEAFBRUSHES: lump(struct.pack("<3H", 0, 1, 2)),
        },
        bmodels={world: SimpleNamespace(node=SimpleNamespace(iter_leafs=lambda: [SimpleNamespace(brushes=brushes)]))},
        brushes=brushes,
    )


def test_a_floor_in_a_solid_leaf_that_reaches_the_sky_room_stays_and_the_room_goes() -> None:
    mesh = mesh_from_brushes(collision_brushes(_a_map_over_its_sky_room()))
    assert mesh.vertices[:, 2].min() == -16
    assert mesh.vertices[:, 2].max() == 0
    assert not mesh.visible((0, 0, 64), (0, 0, -64))
