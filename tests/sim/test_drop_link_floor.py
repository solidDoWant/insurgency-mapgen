"""Over a drop, the ground of the strip between two areas is the mesh floor under it, never a line through the air."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.level0env import on_ground
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.regions import LINK_SAMPLES, RegionSource, region_around

LEDGE_X = 150.0  # the upper floor ends here; past it the next floor is 400 units below
HIGH = 400.0


def _quad(x0: float, x1: float, z: float, base: int) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    vertices = [(x0, -100.0, z), (x1, -100.0, z), (x1, 100.0, z), (x0, 100.0, z)]
    return vertices, [(base, base + 1, base + 2), (base, base + 2, base + 3)]


def _cliff() -> CollisionMesh:
    """A ledge at z 400 for x up to LEDGE_X, and a floor at z 0 from there on."""
    upper_v, upper_f = _quad(-100.0, LEDGE_X, HIGH, 0)
    lower_v, lower_f = _quad(LEDGE_X, 700.0, 0.0, 4)
    return CollisionMesh(upper_v + lower_v, upper_f + lower_f)


def _area(i: int, x: float, z: float) -> SimArea:
    h = 40.0
    corners = ((x - h, -h, z), (x + h, -h, z), (x + h, h, z), (x - h, h, z))
    return SimArea(i, (x, 0.0, z), 0, corners, None)


def _source() -> RegionSource:
    # Two areas on the ledge and two on the floor below, joined by a drop from area 1 to area 2.
    areas = (_area(0, 0.0, HIGH), _area(1, 96.0, HIGH), _area(2, 400.0, 0.0), _area(3, 496.0, 0.0))
    edges = (
        SimEdge(0, 1, 96.0, 1.0, "walk"),
        SimEdge(1, 0, 96.0, 1.0, "walk"),
        SimEdge(1, 2, 304.0, 1.0, "drop"),
        SimEdge(2, 3, 96.0, 1.0, "walk"),
        SimEdge(3, 2, 96.0, 1.0, "walk"),
    )
    everyone = {a.id: [b.id for b in areas] for a in areas}
    sim = SimMap("cliff_coop", None, areas, edges, visibility_matrix([a.id for a in areas], everyone), ())
    return RegionSource(sim, _cliff())


def test_the_floor_along_a_drop_link_is_the_ledge_then_the_floor_below() -> None:
    samples = _source().link_floor(1, 2)
    xs = np.linspace(96.0, 400.0, LINK_SAMPLES)
    assert samples.shape == (LINK_SAMPLES,)
    assert np.array_equal(samples, np.where(xs <= LEDGE_X, HIGH, 0.0))


def test_a_bot_on_the_strip_of_a_drop_stands_on_the_floor_below_not_in_the_air() -> None:
    region = region_around(_source(), 0, radius=1000.0)
    assert region is not None
    assert region.bounds is not None
    assert region.floors is not None
    degree = max(len(n) for n in region.neighbors)
    links = np.full((len(region.area_ids), degree), -1, np.int32)
    for a, near in enumerate(region.neighbors):
        links[a, : len(near)] = near
    # The tables are shared by the maps: a leading map axis, and the episode's map is the only one.
    ground: Any = SimpleNamespace(
        map_id=jnp.int32(0),
        bounds=jnp.asarray(region.bounds)[None],
        floors=jnp.asarray(region.floors)[None],
        centers=jnp.asarray(region.centers)[None],
        area_count=jnp.int32(len(region.area_ids)),
        links=jnp.asarray(links)[None],
        link_floors=jnp.asarray(region.link_floors)[None],
        half_width=jnp.float32(20.0),
        climb_link=None,
    )
    # Between the two areas' rectangles, past the ledge: the straight line between the centres is 200 units up.
    for x in (200.0, 250.0, 300.0):
        out = np.asarray(on_ground(ground, jnp.asarray([x, 0.0, 200.0])))
        assert out[2] == 0.0, (x, out)
    # Still on the ledge, outside the upper area's rectangle.
    out = np.asarray(on_ground(ground, jnp.asarray([140.0, 0.0, 390.0])))
    assert out[2] == HIGH
