"""Set the corner light of the dark and medium light rooms in the committed `fixture_measure.nav`.

A bot reads light only from the four corner values of the nav area it and its target stand in, and
compares them with `bot_silhouette_light_threshold_low` (0.40) and `_medium` (0.70). The operator's
lit nav put the dark room under both thresholds and the medium room above both, so the medium and
bright rooms measured the same. This script rewrites only those corner values, leaving every other
byte of the operator's nav as it is:

    uv run python tests/fixtures/src/light_room_nav.py

Every area that lies wholly inside a room (between its walls) gets the room's value on all four
corners; the doorway areas, the bright room and the rest of the map keep theirs. Running it again
gives the same bytes.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

from mapgen.model.nav import NavArea, NavMesh, load_nav, with_light_intensity, write_nav

SRC = Path(__file__).resolve().parent
NAV = SRC.parent / "fixture_measure" / "fixture_measure.nav"
# Clear of both thresholds: dark is 0.325 under the low one (the value the operator's lit nav
# already had), medium sits 0.15 from each.
ROOM_LIGHT = {"dark": 0.075, "medium": 0.55}


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_fixtures", SRC / "build_fixtures.py")
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def room_areas(mesh: NavMesh, room: str) -> list[NavArea]:
    """The areas that lie wholly inside the named light room."""
    gen = _generator()
    y0 = gen.LIGHT_ROOM_Y0 + (gen.LIGHT_ROOM_LENGTH + gen.THICK) * gen.LIGHT_AREAS.index(room)
    y1 = y0 + gen.LIGHT_ROOM_LENGTH
    x0, x1 = gen.LIGHT_ROOM_X0, gen.MEASURE_EAST_X1
    return [
        a
        for a in mesh.areas
        if a.north_west[0] >= x0 and a.south_east[0] <= x1 and a.north_west[1] >= y0 and a.south_east[1] <= y1
    ]


def main() -> None:
    mesh = load_nav(NAV)
    lights = {a.id: (value, value, value, value) for room, value in ROOM_LIGHT.items() for a in room_areas(mesh, room)}
    NAV.write_bytes(write_nav(with_light_intensity(mesh, lights)))


if __name__ == "__main__":
    main()
