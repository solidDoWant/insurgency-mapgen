"""The collision mesh of the project's compiled fixture maps: walls, doorways and terrain."""

from pathlib import Path
from typing import Any

import pytest

from mapgen.geometry import load_collision_mesh
from tests.geometry.sight_facts import assert_walls_block_and_doorways_do_not

FIXTURES = Path(__file__).parent.parent / "fixtures"

# Points taken from the fixture generator (tests/fixtures/src/build_fixtures.py):
# fixture_box is a room from -256 to 256 in x and y, 192 high, with 16-unit walls.
# fixture_rooms is a hall from -640 to 640 in x, with two solid blocks from
# x = -256 to 256 leaving a corridor from y = -64 to 64.
# fixture_slope has a ramp displacement from x = 0 (z = 32) to x = 384 (z = 96).
FACTS: dict[str, dict[str, Any]] = {
    "fixture_box": {
        "blocked": [
            {"a": [0, 0, 64], "b": [400, 0, 64], "note": "east outer wall"},
            {"a": [0, 0, 64], "b": [0, 0, 300], "note": "ceiling"},
        ],
        "open": [{"a": [-200, -200, 64], "b": [200, 200, 64], "note": "across the room"}],
    },
    "fixture_rooms": {
        "blocked": [{"a": [-400, 160, 64], "b": [400, 160, 64], "note": "solid block beside the corridor"}],
        "open": [{"a": [-400, 0, 64], "b": [400, 0, 64], "note": "through the corridor"}],
    },
    "fixture_slope": {
        "blocked": [{"a": [100, 0, 64], "b": [380, 0, 64], "note": "into the rising ramp"}],
        "open": [{"a": [10, 0, 110], "b": [380, 0, 110], "note": "over the ramp"}],
    },
}


@pytest.mark.parametrize("map_name", sorted(FACTS))
def test_fixture_walls_block_and_doorways_do_not(map_name: str) -> None:
    mesh = load_collision_mesh(FIXTURES / map_name / f"{map_name}.bsp")
    assert_walls_block_and_doorways_do_not(mesh, map_name, FACTS[map_name])
