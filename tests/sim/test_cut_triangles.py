"""Triangles cut from a mesh, or added to it, give the field that the same triangles give when gathered anew."""

from __future__ import annotations

import numpy as np

from mapgen.sim import breakage, hullfield, lowcover
from tests.sim.test_hullfield import BOX, _boxes

GROUND = (-200.0, -200.0, -20.0, 200.0, 200.0, 0.0)
SPAN = (-100.0, 300.0)


def _floors(triangles: hullfield.MeshTriangles) -> np.ndarray:
    return hullfield.fields_from_hits([hullfield.field_hits(triangles, BOX, SPAN)])[0].floors


def test_a_cut_of_a_mesh_without_a_breakable_has_the_floors_of_the_rest() -> None:
    crate = (-40.0, -40.0, 0.0, 40.0, 40.0, 50.0)
    pane = (100.0, -40.0, 0.0, 104.0, 40.0, 90.0)
    # The pane is first, so that each index of a later face changes when the pane goes.
    mesh = _boxes(pane, GROUND, crate)
    corners = np.asarray(mesh.vertices)[np.asarray(mesh.faces)[:12]]
    cut = breakage._without(hullfield.mesh_triangles(mesh), corners, BOX)
    np.testing.assert_array_equal(_floors(cut), _floors(hullfield.mesh_triangles(_boxes(GROUND, crate))))


def test_the_top_of_added_cover_is_a_floor() -> None:
    wall = (-40.0, -40.0, 0.0, 40.0, 40.0, 50.0)
    covered = lowcover.with_cover(hullfield.mesh_triangles(_boxes(GROUND)), np.array([wall]))
    np.testing.assert_array_equal(_floors(covered), _floors(hullfield.mesh_triangles(_boxes(GROUND, wall))))
    assert np.isin(50.0, _floors(covered))
