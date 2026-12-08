"""Nav area centres sit on the collision mesh the simulator casts its sight rays through."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import load_collision_mesh
from mapgen.model.nav import load_nav

FIXTURES = Path(__file__).parent.parent / "fixtures"
# Distance (map units) the nav surface may sit above or below the mesh floor.
FLOOR_TOLERANCE = 5.0
# How far above the nav surface the downward ray starts.
RAY_LIFT = 40.0


@pytest.mark.parametrize(
    "name", ["fixture_box", "fixture_rooms", "fixture_slope", "fixture_checkpoint", "fixture_ladder"]
)
def test_nav_area_centres_lie_on_a_mesh_surface(name: str) -> None:
    folder = FIXTURES / name
    nav = load_nav(folder / f"{name}.nav")
    mesh = load_collision_mesh(folder / f"{name}.bsp")
    centres = np.array(
        [
            (
                (a.north_west[0] + a.south_east[0]) / 2,
                (a.north_west[1] + a.south_east[1]) / 2,
                (a.north_west[2] + a.south_east[2] + a.north_east_z + a.south_west_z) / 4,
            )
            for a in nav.areas
        ]
    )
    assert len(centres) > 0
    origins = centres + np.array([0.0, 0.0, RAY_LIFT])
    intersector = mesh._intersector
    assert intersector is not None
    _, rays, hits = intersector.intersects_id(
        origins, np.tile([0.0, 0.0, -1.0], (len(origins), 1)), multiple_hits=False, return_locations=True
    )
    assert len(rays) == len(centres), "every area has a surface below it"
    gaps = np.abs(centres[rays, 2] - hits[:, 2])
    assert gaps.max() <= FLOOR_TOLERANCE
