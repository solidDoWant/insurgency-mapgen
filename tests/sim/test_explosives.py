"""Explosive facts from the stock theater values, and the blast and throw tables of a map built in code."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, theater_values
from mapgen.sim.map import SimArea, SimMap, visibility_matrix

# Area ids and the x of their centres, along one line: A, B in the open, C behind the wall, D far away.
CENTERS = {1: 0.0, 2: 400.0, 3: 700.0, 4: 3000.0}
WALL_X = 550.0
INDEX = {area: i for i, area in enumerate(sorted(CENTERS))}


def _map() -> SimMap:
    areas = []
    for area_id, x in sorted(CENTERS.items()):
        corners = ((x - 50, -50, 0.0), (x + 50, -50, 0.0), (x + 50, 50, 0.0), (x - 50, 50, 0.0))
        areas.append(SimArea(area_id, (x, 0.0, 0.0), 0, corners, None))
    return SimMap("code_map", 2, tuple(areas), (), visibility_matrix(sorted(CENTERS), {}), ())


def _wall(height: float) -> CollisionMesh:
    """A two-sided wall across the line at `WALL_X`, from the floor to `height`."""
    x, y, z = WALL_X, 3000.0, height
    return CollisionMesh([(x, -y, -10.0), (x, y, -10.0), (x, y, z), (x, -y, z)], [(0, 1, 2), (0, 2, 3)])


NO_WALL = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
TALL = _wall(3000.0)
LOW = _wall(150.0)


def _tables(mesh: CollisionMesh) -> explosives.ExplosiveTables:
    sim = _map().with_ray_visibility(mesh)
    return explosives.build_tables(sim, mesh)


def _reaches(tables: explosives.ExplosiveTables, radius: float, source: int, target: int) -> bool:
    return tables.blast_reaches(radius, INDEX[source], INDEX[target])


def test_a_blast_reaches_areas_in_the_radius_that_it_sees() -> None:
    tables = _tables(NO_WALL)
    assert _reaches(tables, 750.0, 1, 2)
    assert _reaches(tables, 750.0, 1, 3), "700 units away is inside the radius"
    assert _reaches(tables, 750.0, 1, 1), "a blast reaches its own area"


def test_a_blast_does_not_reach_areas_beyond_the_radius_even_in_sight() -> None:
    tables = _tables(NO_WALL)
    assert not _reaches(tables, 750.0, 1, 4)
    assert not _reaches(tables, 600.0, 1, 3), "700 units is outside a radius of 600"
    assert _reaches(tables, 1000.0, 2, 3)


def test_a_wall_keeps_the_blast_from_an_area_inside_the_radius() -> None:
    tables = _tables(TALL)
    assert _reaches(tables, 750.0, 1, 2), "in front of the wall"
    assert not _reaches(tables, 750.0, 1, 3), "behind the wall, 700 units away"
    assert not _reaches(tables, 750.0, 3, 1)


def test_the_blast_radii_are_the_distinct_stock_radii_and_the_full_fire_radii() -> None:
    tables = _tables(NO_WALL)
    assert tables.radii == (160.0, 240.0, 260.0, 300.0, 550.0, 600.0, 700.0, 750.0, 1000.0, 1200.0, 1500.0)


def test_a_throw_reaches_an_area_in_range_with_a_clear_arc() -> None:
    tables = _tables(NO_WALL)
    assert tables.throw_reaches(INDEX[1], INDEX[2])
    assert tables.throw_reaches(INDEX[1], INDEX[3])
    assert tables.throw_reaches(INDEX[1], INDEX[1]), "a throw at the thrower's own feet"


def test_a_throw_does_not_reach_an_area_beyond_the_throw_range() -> None:
    tables = _tables(NO_WALL)
    # At 1000 units a second and 680 of gravity a lob from the eye goes at most about 1560 units.
    assert not tables.throw_reaches(INDEX[1], INDEX[4])


def test_a_tall_wall_stops_a_throw_and_a_low_wall_stops_only_the_flat_arc() -> None:
    assert not _tables(TALL).throw_reaches(INDEX[1], INDEX[3])
    assert _tables(TALL).throw_reaches(INDEX[1], INDEX[2]), "in front of the wall"
    assert _tables(LOW).throw_reaches(INDEX[1], INDEX[3]), "the high arc clears a low wall"


@pytest.mark.parametrize("mesh", [NO_WALL, LOW, TALL], ids=["open", "low", "tall"])
def test_the_throw_matrix_holds_exactly_the_pairs_of_the_landing_table(mesh: CollisionMesh) -> None:
    tables = _tables(mesh)
    for landing, matrix in ((tables.landing, tables.throw), (tables.landing_prone, tables.throw_prone)):
        assert landing is not None
        assert matrix is not None
        reach = np.unpackbits(matrix, axis=1, count=len(CENTERS)).astype(bool)
        # The matrix is that of the five grenades with one throw speed. What is thrown less far, as a charge is, has its
        # own column that says where it lands.
        assert (landing.grenades()[..., :5] == reach[..., None]).all()


def test_the_tables_are_the_same_bytes_twice(tmp_path: Path) -> None:
    sim = _map().with_ray_visibility(LOW)
    first = tmp_path / "a" / "m.simexp.npy"
    second = tmp_path / "b" / "m.simexp.npy"
    for path in (first, second):
        path.parent.mkdir()
        explosives.write_tables(explosives.build_tables(sim, LOW), path)
    assert first.read_bytes() == second.read_bytes()


def test_written_tables_read_back_equal_and_a_different_map_is_refused(tmp_path: Path) -> None:
    sim = _map().with_ray_visibility(TALL)
    tables = explosives.build_tables(sim, TALL)
    path = tmp_path / "m.simexp.npy"
    explosives.write_tables(tables, path)
    again = explosives.read_tables(path, sim)
    assert again.radii == tables.radii
    assert again.throw_speed == tables.throw_speed
    assert np.array_equal(again.throw, tables.throw)
    assert all(np.array_equal(a, b) for a, b in zip(again.blast, tables.blast, strict=True))
    other = SimMap("other", 2, sim.areas[:2], (), visibility_matrix([1, 2], {}), ())
    with pytest.raises(Exception, match="different map"):
        explosives.read_tables(path, other)


# The stock values, as a person reads them in the stock theater.
STOCK = {
    "grenade_m67": {"radius": 750.0, "damage": 160.0, "penetration_radius": 40.0, "fuse": 4.0},
    "grenade_f1": {"radius": 750.0, "damage": 160.0, "penetration_radius": 40.0, "fuse": 4.0},
    "rocket_rpg7": {"radius": 1000.0, "damage": 230.0, "launch_speed": 200.0},
    "grenade_gp25_he": {"radius": 600.0, "damage": 170.0, "fuse": 0.0, "launch_speed": 3000.0},
    "grenade_m18": {"fuse": 3.5},
    "grenade_c4": {"radius": 1200.0, "damage": 380.0, "fuse": 0.5},
}


@pytest.mark.parametrize(("definition", "expected"), sorted(STOCK.items()))
def test_the_facts_hold_the_stock_values(definition: str, expected: dict[str, float]) -> None:
    facts = explosives.explosive_facts()[definition]
    assert {name: fact.value for name, fact in facts.items() if name in expected} == expected


def test_every_fact_names_its_theater_file_and_key() -> None:
    for facts in explosives.explosive_facts().values():
        assert facts
        for fact in facts.values():
            assert fact.file.endswith(".theater")
            assert fact.key.startswith("explosives/")
    radius = explosives.explosive_facts()["grenade_m67"]["radius"]
    assert radius.key == "explosives/grenade_m67/detonatedamageradius"
    assert explosives.throw_speed().value == 1000.0


def test_the_values_file_holds_no_theater_text() -> None:
    rows = theater_values.load()["rows"]
    assert isinstance(rows, list)
    for row in rows:
        for name in theater_values.THEATERS:
            cell = row[name]
            if cell["state"] == "set":
                assert isinstance(cell["value"], int | float | list)
