"""The light level of each nav area, from the compiled map's light entities."""

from __future__ import annotations

from pathlib import Path

import pytest
from srctools.bsp import BSP as ReadBsp

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import load_collision_mesh
from mapgen.model.nav import read_nav
from mapgen.model.navgraph import area_center
from mapgen.sim.lighting import brightness
from mapgen.sim.map import SimArea, SimMap, build_sim_map, sim_map_document, visibility_matrix, with_lighting

FIXTURES = Path(__file__).parents[1] / "fixtures"
ROOMS = FIXTURES / "fixture_rooms"
CHECKPOINT = FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.bsp"
# The two rooms of the fixture span x -640..-256 (west) and 256..640 (east); a corridor joins them.
WEST_ROOM_X = (-640.0, -256.0)
EAST_ROOM_X = (256.0, 640.0)


def _rooms_with_light_at(tmp_path: Path, origin: str, **keys: str) -> SimMap:
    """The two-room fixture's nav areas lit by its one light moved to `origin`.

    The fixture has no objective, so its areas go into a map built in code."""
    bsp = ReadBsp(ROOMS / "fixture_rooms.bsp")
    (light,) = bsp.ents.by_class["light"]
    light["origin"] = origin
    for key, value in keys.items():
        light[key] = value
    target = tmp_path / "fixture_rooms.bsp"
    bsp.save(str(target))
    nav = read_nav((ROOMS / "fixture_rooms.nav").read_bytes())
    areas = tuple(
        SimArea(a.id, area_center(a), a.attributes, a.corners, None) for a in sorted(nav.areas, key=lambda a: a.id)
    )
    ids = [a.id for a in areas]
    sim = SimMap("fixture_rooms", None, areas, (), visibility_matrix(ids, {}), ())
    return with_lighting(sim, ReadBsp(target), load_collision_mesh(target))


def _levels(sim: SimMap, x_range: tuple[float, float]) -> list[float]:
    return [a.light for a in sim.areas if x_range[0] < a.center[0] < x_range[1]]


def test_areas_of_the_lit_room_are_brighter_than_those_of_the_dark_room(tmp_path: Path) -> None:
    # The west room holds the light; the east room is reached only through the long corridor.
    sim = _rooms_with_light_at(tmp_path, "-448 0 160")
    lit = _levels(sim, WEST_ROOM_X)
    dark = _levels(sim, EAST_ROOM_X)
    assert lit
    assert dark
    assert min(lit) > max(dark)


def test_moving_the_light_to_the_other_room_swaps_bright_and_dark(tmp_path: Path) -> None:
    sim = _rooms_with_light_at(tmp_path, "448 0 160")
    assert min(_levels(sim, EAST_ROOM_X)) > max(_levels(sim, WEST_ROOM_X))


def test_visible_lights_are_kept_as_glare_sources(tmp_path: Path) -> None:
    sim = _rooms_with_light_at(tmp_path, "-448 0 160")
    lit = [a for a in sim.areas if WEST_ROOM_X[0] < a.center[0] < WEST_ROOM_X[1]]
    for area in lit:
        (source,) = area.glare
        assert source.kind == "light"
        assert source.position == (-448.0, 0.0, 160.0)
        assert source.light == pytest.approx(area.light)


def test_the_light_table_is_byte_identical_on_two_runs() -> None:
    first = build_sim_map(CHECKPOINT)
    second = build_sim_map(CHECKPOINT)
    assert any(a.light > 0 for a in first.areas)
    assert dumps(sim_map_document(first)) == dumps(sim_map_document(second))


@pytest.mark.parametrize(("pitch", "lit"), [("-90", True), ("90", False)])
def test_a_spot_with_a_negative_pitch_points_down_at_the_floor(tmp_path: Path, pitch: str, lit: bool) -> None:
    keys = {"classname": "light_spot", "pitch": pitch, "angles": f"{pitch} 0 0", "_cone": "45", "_inner_cone": "30"}
    sim = _rooms_with_light_at(tmp_path, "-448 0 160", **keys)
    (below,) = (a for a in sim.areas if WEST_ROOM_X[0] < a.center[0] < WEST_ROOM_X[1])
    assert (below.light > 0) is lit


@pytest.mark.parametrize(
    ("value", "expected"),
    [("255 255 255 300", 300.0), ("0 0 0 300", 0.0), ("255 0 0 100", 21.26), ("255 255 255", 0.0), ("x y z w", 0.0)],
)
def test_brightness_is_the_fourth_number_weighted_by_the_colour(value: str, expected: float) -> None:
    assert brightness(value) == pytest.approx(expected)
