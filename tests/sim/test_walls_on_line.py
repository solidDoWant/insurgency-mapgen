"""The walls a line crosses in the hull field: their material, where they start and how thick they are."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import bullet_pierce
from mapgen.sim.hullfield import (
    UNKNOWN_MATERIAL,
    HullField,
    Walls,
    build_field,
    field_over,
    hull_sight,
    mesh_triangles,
    pack_fields,
    sight_triangles,
    tile_hits,
    walls_on_line,
)
from mapgen.sim.lowcover import with_cover
from tests.sim.test_hullfield import BOX, GROUND, _boxes

SPAN = (-100.0, 300.0)
EARTH, WOOD, BRICK = 1, 2, 3
# A line along x at chest height.
FROM, TO = (0.0, 0.0, 64.0), (190.0, 0.0, 64.0)
# Cell borders lie 4 units before each grid point, so these walls fill whole cells: x 99.5 to 107.5, and on.
NEAR = (100.0, -100.0, 0.0, 108.0, 100.0, 128.0)
FAR = (148.0, -100.0, 0.0, 164.0, 100.0, 128.0)


Box = tuple[float, float, float, float, float, float]


def _build(*walls: tuple[Box, int]) -> HullField:
    mesh = _boxes(GROUND, *(box for box, _ in walls))
    codes = np.repeat([EARTH, *(code for _, code in walls)], 12)
    return build_field(mesh_triangles(mesh, materials=codes), BOX, SPAN)


def _walls(field: HullField, shooter: tuple[float, ...] = FROM, target: tuple[float, ...] = TO, **more: int) -> Walls:
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    materials = None if field.materials is None else jnp.asarray(field.materials)
    found: Walls = walls_on_line(grid, materials, jnp.asarray(shooter), jnp.asarray(target), **more)
    return found


def test_a_thin_wall_has_its_material_entry_and_thickness() -> None:
    found = _walls(_build((NEAR, WOOD)))

    assert int(found.held) == 1
    assert found.material.tolist() == [WOOD, 0, 0, 0]
    assert float(found.entry[0]) == pytest.approx(99.5, abs=0.01)
    assert float(found.thickness[0]) == pytest.approx(8.0, abs=0.01)
    assert np.isinf(np.asarray(found.entry[1:])).all()
    assert np.asarray(found.thickness[1:]).tolist() == [0.0, 0.0, 0.0]
    assert np.isinf(float(found.stop_at))


def test_two_walls_come_back_nearest_first() -> None:
    field = _build((FAR, BRICK), (NEAR, WOOD))
    ahead = _walls(field)
    back = _walls(field, TO, FROM)

    assert int(ahead.held) == int(back.held) == 2
    assert ahead.material.tolist()[:2] == [WOOD, BRICK]
    np.testing.assert_allclose(ahead.entry[:2], [99.5, 147.5], atol=0.01)
    np.testing.assert_allclose(ahead.thickness[:2], [8.0, 16.0], atol=0.01)
    assert back.material.tolist()[:2] == [BRICK, WOOD]
    np.testing.assert_allclose(back.entry[:2], [190.0 - 163.5, 190.0 - 107.5], atol=0.01)


def test_a_line_with_no_wall_on_it_gives_none() -> None:
    found = _walls(_build())

    assert int(found.held) == 0
    assert np.isinf(np.asarray(found.entry)).all()
    assert np.isinf(float(found.stop_at))


def test_a_slanted_line_crosses_more_of_a_wall() -> None:
    found = _walls(_build((NEAR, WOOD)), (59.5, -40.0, 64.0), (149.5, 50.0, 64.0))

    assert float(found.thickness[0]) == pytest.approx(8.0 * np.sqrt(2.0), abs=0.01)


def test_a_line_into_the_ground_ends_in_the_ground_material() -> None:
    found = _walls(_build(), (0.0, 0.0, 64.0), (0.0, 0.0, -10.0))

    assert int(found.held) == 1
    assert int(found.material[0]) == EARTH
    assert float(found.entry[0]) == pytest.approx(64.0, abs=0.01)
    assert float(found.thickness[0]) == pytest.approx(10.0, abs=0.01)


def test_a_floor_slab_between_storeys_has_the_same_thickness_from_below_and_above() -> None:
    field = _build(((-100.0, -100.0, 112.0, 100.0, 100.0, 120.0), BRICK))
    up = _walls(field, (0.0, 0.0, 64.0), (0.0, 0.0, 180.0))
    down = _walls(field, (0.0, 0.0, 180.0), (0.0, 0.0, 64.0))

    for found, entry in ((up, 48.0), (down, 60.0)):
        assert int(found.held) == 1
        assert int(found.material[0]) == BRICK
        assert float(found.entry[0]) == pytest.approx(entry, abs=0.01)
        assert float(found.thickness[0]) == pytest.approx(8.0, abs=0.01)


def test_a_falling_line_meets_the_slab_before_the_ground() -> None:
    field = _build(((-100.0, -100.0, 112.0, 100.0, 100.0, 120.0), BRICK))
    found = _walls(field, (0.0, 0.0, 180.0), (0.0, 0.0, -10.0))

    assert found.material.tolist()[:2] == [BRICK, EARTH]
    np.testing.assert_allclose(found.entry[:2], [60.0, 180.0], atol=0.01)
    np.testing.assert_allclose(found.thickness[:2], [8.0, 10.0], atol=0.01)


def test_the_round_stops_at_the_first_wall_of_unknown_material() -> None:
    found = _walls(_build((NEAR, WOOD), (FAR, UNKNOWN_MATERIAL)))

    assert found.material.tolist()[:2] == [WOOD, UNKNOWN_MATERIAL]
    assert float(found.stop_at) == pytest.approx(147.5, abs=0.01)


def test_a_wall_with_an_unknown_part_is_unknown() -> None:
    backing = (108.0, -100.0, 0.0, 116.0, 100.0, 128.0)
    found = _walls(_build((NEAR, WOOD), (backing, UNKNOWN_MATERIAL)))

    assert int(found.held) == 1
    assert int(found.material[0]) == UNKNOWN_MATERIAL
    assert float(found.thickness[0]) == pytest.approx(16.0, abs=0.01)
    assert float(found.stop_at) == pytest.approx(99.5, abs=0.01)


def test_a_field_built_without_codes_stops_the_round_at_its_first_wall() -> None:
    field = build_field(_boxes(GROUND, NEAR), BOX, SPAN)

    assert field.materials is None
    assert float(_walls(field).stop_at) == pytest.approx(99.5, abs=0.01)


def test_more_walls_than_the_maximum_stop_the_round() -> None:
    walls = [((x, -100.0, 0.0, x + 8.0, 100.0, 128.0), WOOD) for x in (36.0, 68.0, 100.0)]
    field = _build(*walls)

    within = _walls(field, max_walls=3)
    over = _walls(field, max_walls=2)

    assert int(within.held) == 3
    assert np.isinf(float(within.stop_at))
    assert int(over.held) == 2
    assert float(over.stop_at) == pytest.approx(99.5, abs=0.01)


def test_a_packed_field_of_several_maps_gives_the_same_walls() -> None:
    fields = [_build(), _build((NEAR, WOOD), (FAR, BRICK))]
    table, corners = pack_fields(
        *(np.stack([getattr(f, name) for f in fields]) for name in ("floors", "free", "origin"))
    )
    materials = np.stack([f.materials for f in fields if f.materials is not None])
    grid = (jnp.asarray(table), None, jnp.asarray(corners[1]), 1)
    packed = walls_on_line(grid, jnp.asarray(materials), jnp.asarray(FROM), jnp.asarray(TO))

    for got, want in zip(packed, _walls(fields[1]), strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-4)


def test_every_line_that_sight_finds_blocked_has_a_wall() -> None:
    field = _build((NEAR, WOOD), (FAR, BRICK), ((-60.0, 40.0, 0.0, 60.0, 52.0, 90.0), WOOD))
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    ends = np.random.default_rng(0).uniform((-190.0, -190.0, 2.0), (190.0, 190.0, 180.0), (200, 2, 3))
    a, b = jnp.asarray(ends[:, 0], jnp.float32), jnp.asarray(ends[:, 1], jnp.float32)

    clear = np.asarray(jax.vmap(lambda x, y: hull_sight(grid, x, y))(a, b))
    count = np.asarray(jax.vmap(lambda x, y: walls_on_line(grid, jnp.asarray(field.materials), x, y))(a, b).held)

    assert (~clear).sum() >= 20
    assert (count[~clear] > 0).all()


def test_a_field_cut_from_tile_hits_keeps_the_materials() -> None:
    mesh = _boxes(GROUND, NEAR)
    triangles = mesh_triangles(mesh, materials=np.repeat([EARTH, WOOD], 12))

    cut = field_over(triangles, tile_hits(triangles, BOX), SPAN)
    built = build_field(triangles, BOX, SPAN)

    assert cut.materials is not None
    assert built.materials is not None
    assert np.array_equal(cut.materials, built.materials)
    assert int(_walls(cut).material[0]) == WOOD


def test_faces_the_hull_falls_through_leave_the_other_faces_their_own_codes() -> None:
    # The box in the middle of the face list has no hull collision, so the faces after it move up when it goes.
    falls_through = (40.0, -100.0, 0.0, 48.0, 100.0, 128.0)
    mesh = _boxes(GROUND, falls_through, NEAR)
    mesh = CollisionMesh(mesh.vertices, mesh.faces, no_floor_faces=np.repeat([False, True, False], 12))
    triangles = mesh_triangles(mesh, materials=np.repeat([EARTH, BRICK, WOOD], 12))

    found = _walls(build_field(triangles, BOX, SPAN))

    assert int(found.held) == 1
    assert int(found.material[0]) == WOOD


def test_a_round_passes_through_player_clip_in_the_field_of_the_sight_faces() -> None:
    mesh = _boxes(GROUND, NEAR, FAR)
    mesh = CollisionMesh(mesh.vertices, mesh.faces, clip_faces=np.repeat([False, True, False], 12))
    triangles = mesh_triangles(mesh, materials=np.repeat([EARTH, BRICK, WOOD], 12))

    assert int(_walls(build_field(triangles, BOX, SPAN)).held) == 2
    found = _walls(build_field(sight_triangles(triangles), BOX, SPAN))
    assert int(found.held) == 1
    assert int(found.material[0]) == WOOD


@pytest.mark.parametrize(("first", "second"), [(WOOD, BRICK), (BRICK, WOOD)])
def test_two_tops_at_one_height_give_the_code_of_the_first_face(first: int, second: int) -> None:
    found = _walls(_build((NEAR, first), (NEAR, second)))

    assert int(found.held) == 1
    assert int(found.material[0]) == first


def test_low_cover_added_to_the_triangles_is_of_unknown_material() -> None:
    triangles = mesh_triangles(_boxes(GROUND, NEAR), materials=np.repeat([EARTH, WOOD], 12))
    covered = with_cover(triangles, np.array([[140.0, -100.0, 0.0, 148.0, 100.0, 128.0]]))

    found = _walls(build_field(covered, BOX, SPAN))

    assert found.material.tolist()[:2] == [WOOD, UNKNOWN_MATERIAL]


def test_materials_need_one_code_per_face() -> None:
    mesh = _boxes(GROUND)
    with pytest.raises(ValueError, match="one code per face"):
        mesh_triangles(mesh, materials=np.zeros(len(mesh.faces) - 1, np.uint8))


def test_the_solid_of_a_line_is_the_sum_of_its_walls() -> None:
    low, beside = (40.0, -60.0, 0.0, 60.0, 30.0, 50.0), (-80.0, 20.0, 0.0, -30.0, 90.0, 90.0)
    field = _build((NEAR, WOOD), (low, BRICK), (beside, WOOD))
    heights, corner = pack_fields(field.floors[None], field.free[None], np.asarray(field.origin, np.float32)[None])
    grid = (jnp.asarray(heights), None, jnp.asarray(corner[0]), jnp.int32(0))
    assert field.materials is not None
    materials = jnp.asarray(field.materials)[None]
    weights = np.zeros(256)
    weights[[WOOD, BRICK]] = 5.0, 40.0
    draw = np.random.default_rng(4)
    ends = jnp.asarray(draw.uniform((-95, -95, 2), (180, 95, 110), (600, 2, 3)), jnp.float32)
    walls = jax.vmap(lambda e: walls_on_line(grid, materials, e[0], e[1]))(ends)
    solid, use = jax.vmap(lambda e: bullet_pierce.solid_on_line(grid, materials, e[0], e[1], weights))(ends)
    known = np.isinf(np.asarray(walls.stop_at))
    assert known.sum() > 500
    thick = np.asarray(walls.thickness)
    assert (thick.sum(axis=1)[known] > 0.0).sum() > 100
    np.testing.assert_allclose(np.asarray(solid)[known], thick.sum(axis=1)[known], atol=0.2)
    weighed = (thick * weights[np.asarray(walls.material)]).sum(axis=1)
    np.testing.assert_allclose(np.asarray(use)[known], weighed[known], atol=8.0)
