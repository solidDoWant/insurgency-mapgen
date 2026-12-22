"""People and bots see through a pane, and nobody walks through it."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from srctools import VMF

from mapgen.geometry.collision import CollisionMesh, is_glass, is_pane, load_collision_mesh
from mapgen.sim import hullfield, sightfield
from mapgen.sim.level0tables import map_world
from mapgen.sim.regions import read_mesh, write_mesh
from tests.sim import parity_world as world
from tests.sim.test_hull_clip import SIDE, SPACING, _box_mesh

RULES = Path(__file__).parents[1] / "fixtures" / "collision_rules" / "collision_rules.bsp"
MIDDLE, FAR = 1.5 * SPACING, SIDE * SPACING


def _yard(*, glass: bool) -> CollisionMesh:
    """A floor and a wall across it at `MIDDLE`, which is a pane with `glass`."""
    solid = _box_mesh([(-200.0, -200.0, -20.0, FAR, FAR, 0.0), (MIDDLE - 2.0, -200.0, 0.0, MIDDLE + 2.0, FAR, 200.0)])
    pane = glass & (np.arange(len(solid.faces)) >= 12)
    return CollisionMesh(solid.vertices, solid.faces, glass_faces=pane)


@pytest.mark.parametrize("glass", [False, True])
def test_the_eye_line_passes_a_pane_and_the_hull_does_not(glass: bool) -> None:
    mesh = _yard(glass=glass)
    here, there = np.array([MIDDLE - 90.0, 96.0, 0.0]), np.array([MIDDLE + 90.0, 96.0, 0.0])
    eye = np.array([0.0, 0.0, 64.0])
    assert mesh.visible(here + eye, there + eye) is glass
    assert not mesh.walkable(here + eye, there + eye)
    source = world.yard()
    flat = tuple(
        replace(a, center=(*a.center[:2], 0.0), corners=tuple((x, y, 0.0) for x, y, _ in a.corners))
        for a in source.sim.areas
    )
    field = map_world(replace(source.sim, areas=flat), mesh).hull_field
    assert field is not None
    start, goal = jnp.asarray(here, jnp.float32), jnp.asarray(there, jnp.float32)
    clear = sightfield.line_clear(sightfield.grid_of(field), start + jnp.asarray(eye), goal + jnp.asarray(eye))
    assert bool(clear) is glass
    walls = tuple(jnp.asarray(a) for a in (field.floors, field.free, field.origin))
    # Steps as long as those of a tick: a hull is tested where a step ends.
    for _ in range(30):
        start = hullfield.hull_move_substeps(walls, start, start + jnp.array([8.0, 0.0, 0.0]), 72.0)
    assert MIDDLE - 40.0 < float(start[0]) < MIDDLE


def test_the_panes_of_a_map_are_marked_and_kept_in_the_mesh_file(tmp_path: Path) -> None:
    mesh = load_collision_mesh(RULES)
    assert mesh.face_sources is not None
    # The fixture has a func_breakable of glass and a func_breakable_surf.
    panes = np.isin(mesh.face_sources, ["func_breakable", "func_breakable_surf"])
    assert panes.sum() == 24
    assert mesh.glass_faces[panes].all()
    assert (mesh.pane_faces == panes).all()
    write_mesh(tmp_path / "rules.simmesh.npz", mesh)
    assert (read_mesh(tmp_path / "rules.simmesh.npz").glass_faces == mesh.glass_faces).all()
    assert (read_mesh(tmp_path / "rules.simmesh.npz").pane_faces == mesh.pane_faces).all()


@pytest.mark.parametrize(
    ("classname", "keys", "glass", "breaks"),
    [
        ("func_breakable_surf", {}, True, True),
        ("func_breakable", {}, True, True),
        ("func_breakable", {"material": "7"}, True, False),
        ("func_breakable", {"spawnflags": "1"}, True, False),
        ("func_breakable", {"material": "1"}, False, False),
        ("func_brush", {}, False, False),
    ],
)
def test_only_glass_that_a_round_breaks_is_a_pane(
    classname: str, keys: dict[str, str], glass: bool, breaks: bool
) -> None:
    entity = VMF().create_ent(classname=classname, **keys)
    assert (is_glass(entity), is_pane(entity)) == (glass, breaks)
