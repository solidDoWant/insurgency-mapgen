"""The nav reader and writer on nav files built byte by byte in the tests."""

import dataclasses
import math
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mapgen.model.nav import (
    MAX_COORDINATE,
    VISIBLE_AREA_DTYPE,
    Direction,
    EncounterPath,
    EncounterSpot,
    HidingSpot,
    NavArea,
    NavFormatError,
    NavLadder,
    NavMesh,
    load_nav,
    read_nav,
    with_light_intensity,
    write_nav,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def header(sub_version: int, version: int = 16, magic: int = 0xFEEDFACE) -> bytes:
    return struct.pack("<IIIIB", magic, version, sub_version, 123456, 1)


def u32s(*values: int) -> bytes:
    return struct.pack(f"<I{len(values)}I", len(values), *values)


def area_bytes(
    area_id: int, sub_version: int, *, connections: tuple[tuple[int, ...], ...], ladders_up: tuple[int, ...] = ()
) -> bytes:
    spot_tail = struct.pack("<H", 14) if sub_version >= 4 else b""
    return b"".join(
        [
            struct.pack("<II", area_id, 0x0041),  # crouch | walk
            struct.pack("<3f3f2f", 0.0, 0.0, 10.0, 50.0, 25.0, 20.0, 12.5, 17.5),
            *(u32s(*ids) for ids in connections),
            struct.pack("<B", 1) + struct.pack("<I3fB", 7, 5.0, 6.0, 10.0, 0x03) + spot_tail,
            struct.pack("<I", 1)
            + struct.pack("<IBIBB", 2, 1, 2, 3, 2)
            + struct.pack("<IB", 7, 0)
            + struct.pack("<IB", 7, 255),
            struct.pack("<H", 1),
            u32s(*ladders_up),
            u32s(),
            struct.pack("<2f4f", 1.5, 2.5, 0.25, 0.5, 0.75, 1.0),
            struct.pack("<I", 2) + struct.pack("<IB", 2, 1) + struct.pack("<IB", 9, 2),
            struct.pack("<I", 3),  # inherit visibility from
            struct.pack("<I", 128),  # Insurgency's per-area value
        ]
    )


def two_area_nav(sub_version: int) -> bytes:
    """Two connected areas, one ladder between them, one place."""
    place = b"Courtyard\0"
    ladder = struct.pack("<If3f3ffI5I", 5, 32.0, 1.0, 2.0, 200.0, 1.0, 2.0, 10.0, 190.0, 2, 2, 0, 0, 0, 1)
    return b"".join(
        [
            header(sub_version),
            struct.pack("<H", 1) + struct.pack("<H", len(place)) + place,
            struct.pack("<B", 0),
            struct.pack("<I", 2),
            area_bytes(1, sub_version, connections=((2,), (), (), ()), ladders_up=(5,)),
            area_bytes(2, sub_version, connections=((), (), (1,), ())),
            struct.pack("<I", 1) + ladder,
        ]
    )


@pytest.mark.parametrize("sub_version", [3, 4])
def test_reading_and_writing_a_nav_gives_back_the_same_bytes(sub_version: int) -> None:
    data = two_area_nav(sub_version)
    assert write_nav(read_nav(data)) == data


@pytest.mark.parametrize("sub_version", [3, 4])
def test_an_area_exposes_every_field_of_the_file(sub_version: int) -> None:
    mesh = read_nav(two_area_nav(sub_version))
    assert (mesh.version, mesh.sub_version, mesh.bsp_size, mesh.is_analyzed) == (16, sub_version, 123456, True)
    assert mesh.places == ("Courtyard",)
    assert [a.id for a in mesh.areas] == [1, 2]
    area = mesh.areas[0]
    assert area.attributes == 0x0041
    assert area.corners == ((0.0, 0.0, 10.0), (50.0, 0.0, 12.5), (50.0, 25.0, 20.0), (0.0, 25.0, 17.5))
    assert area.connected(Direction.NORTH) == (2,)
    assert area.connected(Direction.SOUTH) == ()
    assert mesh.areas[1].connected(Direction.SOUTH) == (1,)
    assert area.hiding_spots == (HidingSpot(7, (5.0, 6.0, 10.0), 0x03, 14 if sub_version >= 4 else None),)
    assert area.encounter_paths == (EncounterPath(2, 1, 2, 3, (EncounterSpot(7, 0), EncounterSpot(7, 255))),)
    assert mesh.place_name(area) == "Courtyard"
    assert (area.ladders_up, area.ladders_down) == ((5,), ())
    assert area.earliest_occupy_times == (1.5, 2.5)
    assert area.light_intensity == (0.25, 0.5, 0.75, 1.0)
    assert area.visible_areas["area_id"].tolist() == [2, 9]
    assert area.visible_areas["attributes"].tolist() == [1, 2]
    assert area.inherit_visibility_from == 3
    assert area.insurgency_area_data == 128
    assert mesh.ladders == (NavLadder(5, 32.0, (1.0, 2.0, 200.0), (1.0, 2.0, 10.0), 190.0, 2, 2, 0, 0, 0, 1),)


@pytest.mark.parametrize(
    ("data", "offset"),
    [
        (header(4, magic=0x12345678) + bytes(8), 0),
        (header(4, version=15) + bytes(8), 4),
        (header(5) + bytes(8), 8),
        (header(2) + bytes(8), 8),
    ],
)
def test_an_unknown_file_kind_or_version_is_rejected_with_its_offset(data: bytes, offset: int) -> None:
    with pytest.raises(NavFormatError, match=f"at byte {offset}$") as caught:
        read_nav(data)
    assert caught.value.offset == offset


def test_truncated_data_is_rejected_with_the_offset_of_the_missing_field() -> None:
    data = two_area_nav(4)
    visible_list = data.index(struct.pack("<I", 2) + struct.pack("<IB", 2, 1)) + 4
    with pytest.raises(NavFormatError) as caught:
        read_nav(data[: visible_list + 3])
    assert caught.value.offset == visible_list


def test_every_truncation_raises_a_format_error_within_the_data() -> None:
    data = two_area_nav(4)
    for end in range(len(data)):
        with pytest.raises(NavFormatError) as caught:
            read_nav(data[:end])
        offset = caught.value.offset
        assert offset is not None
        assert 0 <= offset <= end


def test_bytes_after_the_ladders_are_rejected() -> None:
    data = two_area_nav(3)
    with pytest.raises(NavFormatError) as caught:
        read_nav(data + b"\0")
    assert caught.value.offset == len(data)


ids = st.integers(0, 2**32 - 1)
floats = st.floats(width=32, allow_nan=False)
vec3 = st.tuples(floats, floats, floats)


@st.composite
def meshes(draw: st.DrawFn) -> NavMesh:
    sub_version = draw(st.sampled_from([3, 4]))
    small = st.lists(ids, max_size=3).map(tuple)
    areas = []
    for _ in range(draw(st.integers(0, 3))):
        visible = draw(st.lists(st.tuples(ids, st.integers(0, 255)), max_size=3))
        areas.append(
            NavArea(
                id=draw(ids),
                attributes=draw(ids),
                north_west=draw(vec3),
                south_east=draw(vec3),
                north_east_z=draw(floats),
                south_west_z=draw(floats),
                connections=(draw(small), draw(small), draw(small), draw(small)),
                hiding_spots=tuple(
                    HidingSpot(
                        draw(ids),
                        draw(vec3),
                        draw(st.integers(0, 255)),
                        draw(st.integers(0, 2**16 - 1)) if sub_version >= 4 else None,
                    )
                    for _ in range(draw(st.integers(0, 2)))
                ),
                encounter_paths=tuple(
                    EncounterPath(
                        draw(ids),
                        draw(st.integers(0, 255)),
                        draw(ids),
                        draw(st.integers(0, 255)),
                        tuple(
                            EncounterSpot(draw(ids), draw(st.integers(0, 255))) for _ in range(draw(st.integers(0, 2)))
                        ),
                    )
                    for _ in range(draw(st.integers(0, 2)))
                ),
                place_index=draw(st.integers(0, 2**16 - 1)),
                ladders_up=draw(small),
                ladders_down=draw(small),
                earliest_occupy_times=(draw(floats), draw(floats)),
                light_intensity=(draw(floats), draw(floats), draw(floats), draw(floats)),
                visible_areas=np.array(visible, dtype=VISIBLE_AREA_DTYPE),
                inherit_visibility_from=draw(ids),
                insurgency_area_data=draw(ids),
            )
        )
    ladders = tuple(
        NavLadder(draw(ids), draw(floats), draw(vec3), draw(vec3), draw(floats), *(draw(ids) for _ in range(6)))
        for _ in range(draw(st.integers(0, 2)))
    )
    return NavMesh(
        version=16,
        sub_version=sub_version,
        bsp_size=draw(ids),
        is_analyzed=draw(st.booleans()),
        places=tuple(
            draw(st.lists(st.text(st.characters(min_codepoint=1, max_codepoint=255), max_size=8), max_size=3))
        ),
        has_unnamed_areas=draw(st.booleans()),
        areas=tuple(areas),
        ladders=ladders,
    )


@settings(max_examples=50)
@given(meshes())
def test_any_written_mesh_reads_back_to_the_same_bytes(mesh: NavMesh) -> None:
    data = write_nav(mesh)
    again = read_nav(data)
    assert write_nav(again) == data
    assert [a.id for a in again.areas] == [a.id for a in mesh.areas]
    assert [a.connections for a in again.areas] == [a.connections for a in mesh.areas]


@pytest.mark.parametrize("path", sorted(FIXTURES.glob("**/*.nav")), ids=lambda p: p.name)
def test_fixture_navs_round_trip_byte_for_byte(path: Path) -> None:
    assert write_nav(load_nav(path)) == path.read_bytes()


def _same_fields(a: object, b: object, skip: frozenset[str] = frozenset()) -> bool:
    assert dataclasses.is_dataclass(a)
    for field in dataclasses.fields(a):
        if field.name in skip:
            continue
        x, y = getattr(a, field.name), getattr(b, field.name)
        if not (np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y):
            return False
    return True


def test_setting_corner_light_changes_only_the_light_bytes_of_those_areas() -> None:
    data = (FIXTURES / "fixture_measure" / "fixture_measure.nav").read_bytes()
    mesh = read_nav(data)
    target = mesh.areas[len(mesh.areas) // 2]
    light = (0.125, 0.25, 0.375, 0.4375)
    assert target.light_intensity != light
    written = write_nav(with_light_intensity(mesh, {target.id: light}))
    again = read_nav(written)

    assert len(written) == len(data)
    start = written.index(struct.pack("<4f", *light))
    changed = [i for i, (x, y) in enumerate(zip(data, written, strict=True)) if x != y]
    assert changed
    assert all(start <= i < start + 16 for i in changed)
    assert _same_fields(again, mesh, frozenset({"areas"}))
    for before, after in zip(mesh.areas, again.areas, strict=True):
        if before.id == target.id:
            assert after.light_intensity == light
            assert _same_fields(after, before, frozenset({"light_intensity"}))
        else:
            assert _same_fields(after, before)


def test_setting_corner_light_of_a_missing_area_is_refused() -> None:
    mesh = read_nav((FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.nav").read_bytes())
    missing = max(a.id for a in mesh.areas) + 1
    with pytest.raises(ValueError, match=str(missing)):
        with_light_intensity(mesh, {missing: (0.5, 0.5, 0.5, 0.5)})


def _loaded_error(tmp_path: Path, mutate: Callable[[NavMesh], NavMesh]) -> str:
    mesh = read_nav((FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.nav").read_bytes())
    path = tmp_path / "crafted.nav"
    path.write_bytes(write_nav(mutate(mesh)))
    with pytest.raises(NavFormatError) as caught:
        load_nav(path)
    return str(caught.value)


def _first_area(mesh: NavMesh, **changes: Any) -> NavMesh:
    return dataclasses.replace(mesh, areas=(dataclasses.replace(mesh.areas[0], **changes), *mesh.areas[1:]))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 3e38])
def test_a_nav_with_non_finite_or_extreme_corners_is_refused_naming_the_area(tmp_path: Path, bad: float) -> None:
    def mutate(mesh: NavMesh) -> NavMesh:
        nw = mesh.areas[0].north_west
        return _first_area(mesh, north_west=(bad, nw[1], nw[2]))

    message = _loaded_error(tmp_path, mutate)
    assert (
        f"area {read_nav((FIXTURES / 'fixture_checkpoint' / 'fixture_checkpoint.nav').read_bytes()).areas[0].id}"
        in message
    )
    assert "crafted.nav" in message


def test_the_largest_allowed_coordinate_is_accepted_and_the_next_float_is_not(tmp_path: Path) -> None:
    path = tmp_path / "edge.nav"
    mesh = read_nav((FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.nav").read_bytes())
    nw = mesh.areas[0].north_west
    path.write_bytes(write_nav(_first_area(mesh, north_west=(MAX_COORDINATE, nw[1], nw[2]))))
    load_nav(path)
    over = float(np.nextafter(np.float32(MAX_COORDINATE), np.float32(np.inf)))
    path.write_bytes(write_nav(_first_area(mesh, north_west=(over, nw[1], nw[2]))))
    with pytest.raises(NavFormatError):
        load_nav(path)


def test_a_connection_to_a_missing_area_is_refused_naming_the_area(tmp_path: Path) -> None:
    message = _loaded_error(tmp_path, lambda mesh: _first_area(mesh, connections=((999999,), (), (), ())))
    assert "connects to missing area 999999" in message


def test_a_ladder_to_a_missing_area_or_an_area_with_a_missing_ladder_is_refused(tmp_path: Path) -> None:
    def ladder_top(mesh: NavMesh) -> NavMesh:
        ladder = NavLadder(5, 32.0, (0.0, 0.0, 100.0), (0.0, 0.0, 0.0), 100.0, 0, 999999, 0, 0, 0, mesh.areas[0].id)
        return dataclasses.replace(mesh, ladders=(ladder,))

    assert "leads to missing area 999999" in _loaded_error(tmp_path, ladder_top)
    assert "missing ladder 888888" in _loaded_error(tmp_path, lambda mesh: _first_area(mesh, ladders_up=(888888,)))
