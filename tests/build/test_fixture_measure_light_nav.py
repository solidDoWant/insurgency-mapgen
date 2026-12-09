"""The committed nav of fixture_measure puts the dark and medium rooms on the intended sides of the
bot's silhouette light thresholds. The bot reads light only from the nav's corner values, so a
regenerated nav that loses these values would silently change what the light measurement measures."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from mapgen.model.nav import NavArea, NavMesh, load_nav

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
NAV = FIXTURES / "fixture_measure" / "fixture_measure.nav"
# Defaults of bot_silhouette_light_threshold_low and _medium in the server library
# (docs/design/game-mechanics.md, "The silhouette cvars").
THRESHOLD_LOW = 0.40
THRESHOLD_MEDIUM = 0.70


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_fixtures", FIXTURES / "src" / "build_fixtures.py")
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _room_areas(mesh: NavMesh, room: str) -> list[NavArea]:
    gen = _generator()
    i = gen.LIGHT_AREAS.index(room)
    y0 = gen.LIGHT_ROOM_Y0 + (gen.LIGHT_ROOM_LENGTH + gen.THICK) * i
    y1 = y0 + gen.LIGHT_ROOM_LENGTH
    x0, x1 = gen.LIGHT_ROOM_X0, gen.MEASURE_EAST_X1
    return [
        a
        for a in mesh.areas
        if a.north_west[0] >= x0 and a.south_east[0] <= x1 and a.north_west[1] >= y0 and a.south_east[1] <= y1
    ]


def _stations(room: str) -> list[tuple[float, float]]:
    gen = _generator()
    i = gen.LIGHT_AREAS.index(room)
    far_y = gen.LIGHT_ROOM_Y0 + (gen.LIGHT_ROOM_LENGTH + gen.THICK) * i + gen.LIGHT_BOT_GAP
    puppet_y = far_y + gen.LIGHT_FAR_DISTANCE
    return [(gen.LIGHT_STATION_X, y) for y in (far_y, puppet_y - gen.LIGHT_DISTANCE, puppet_y)]


@pytest.mark.parametrize(
    ("room", "low", "high"),
    [("dark", 0.0, THRESHOLD_LOW), ("medium", THRESHOLD_LOW, THRESHOLD_MEDIUM)],
)
def test_light_room_corner_lights_sit_on_their_side_of_the_silhouette_thresholds(
    room: str, low: float, high: float
) -> None:
    areas = _room_areas(load_nav(NAV), room)
    assert areas
    for area in areas:
        assert all(low < v < high for v in area.light_intensity), (area.id, area.light_intensity)
    for x, y in _stations(room):
        assert any(
            a.north_west[0] <= x <= a.south_east[0] and a.north_west[1] <= y <= a.south_east[1] for a in areas
        ), (room, x, y)
