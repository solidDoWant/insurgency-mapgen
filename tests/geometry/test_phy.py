"""Static props' collision shapes read from .phy physics files, and placed in the collision mesh."""

import contextlib
import struct
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from srctools.bsp import BSP, StaticProp, StaticPropVersion
from srctools.math import Angle, Vec

from mapgen.geometry import PhyError, load_collision_mesh, place_prop, read_phy

BOX = Path(__file__).parent.parent / "fixtures" / "fixture_box" / "fixture_box.bsp"
INCH = 0.0254

# A cube's 8 corners (bit 0: x, bit 1: y, bit 2: z) and 12 triangles, some
# wound inwards on purpose: the reader orients them itself.
CUBE_TRIANGLES = [
    (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
    (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
]  # fmt: skip


def ivp_cube(low: Sequence[float], high: Sequence[float]) -> list[tuple[float, float, float]]:
    """Corners of a model-space box (inches, z up) in IVP coordinates (metres, y down)."""
    corners = []
    for bits in range(8):
        x = high[0] if bits & 1 else low[0]
        y = high[1] if bits & 2 else low[1]
        z = high[2] if bits & 4 else low[2]
        corners.append((x * INCH, -z * INCH, y * INCH))
    return corners


def phy_bytes(
    pieces: Sequence[tuple[Sequence[tuple[float, float, float]], Sequence[tuple[int, int, int]]]],
    hulls: Sequence[int] = (),
) -> bytes:
    """A one-solid .phy file whose compact surface holds the given convex pieces (points, triangles); the pieces
    at the indices in `hulls` are marked as hulls of the others, as the ledge tree marks them."""
    ledges = b""
    point_blocks = []
    ledge_offsets = []
    for number, (_points, triangles) in enumerate(pieces):
        ledge_offsets.append(len(ledges))
        # The flags word also holds the compact flag and the size; only the low two bits mark a hull.
        flags = (1 if number in hulls else 0) | (1 << 2) | (0x40 << 8)
        ledges += struct.pack("<iiIhh", 0, 0, flags, len(triangles), 0)
        for index, triangle in enumerate(triangles):
            # Upper bits of each edge word hold other data the reader must ignore.
            ledges += struct.pack("<I3I", index, *((corner | (0x1234 << 16)) for corner in triangle))
    points_data = b""
    for (points, _triangles), offset in zip(pieces, ledge_offsets, strict=True):
        point_blocks.append(len(ledges) + len(points_data) - offset)
        points_data += b"".join(struct.pack("<4f", *point, 0.0) for point in points)
    patched = bytearray(ledges)
    for offset, point_offset in zip(ledge_offsets, point_blocks, strict=True):
        struct.pack_into("<i", patched, offset, point_offset)
    surface = bytes(48) + bytes(patched) + points_data
    solid = b"VPHY" + struct.pack("<hhi3fi", 256, 0, len(surface), 0.0, 0.0, 0.0, 0) + surface
    return struct.pack("<iiii", 16, 0, 1, 0) + struct.pack("<i", len(solid)) + solid


CUBE = phy_bytes([(ivp_cube((-10, -20, 0), (10, 20, 50)), CUBE_TRIANGLES)])


def test_points_are_converted_from_ivp_metres_to_model_inches() -> None:
    (piece,) = read_phy(phy_bytes([(ivp_cube((-10, -20, 0), (10, 20, 50)), CUBE_TRIANGLES)]))
    assert np.allclose(piece.points.min(axis=0), [-10, -20, 0], atol=1e-3)
    assert np.allclose(piece.points.max(axis=0), [10, 20, 50], atol=1e-3)
    assert len(piece.triangles) == 12


def test_every_convex_piece_is_read() -> None:
    pieces = read_phy(
        phy_bytes([(ivp_cube((0, 0, 0), (1, 1, 1)), CUBE_TRIANGLES), (ivp_cube((5, 5, 5), (7, 7, 7)), CUBE_TRIANGLES)])
    )
    assert [p.points.max(axis=0).round(3).tolist() for p in pieces] == [[1, 1, 1], [7, 7, 7]]


def test_a_hull_of_the_pieces_is_not_read_as_a_piece() -> None:
    # Two posts and, as the ledge tree stores it, their hull: the gap between the posts stays open.
    posts = [(ivp_cube((0, 0, 0), (1, 1, 10)), CUBE_TRIANGLES), (ivp_cube((9, 0, 0), (10, 1, 10)), CUBE_TRIANGLES)]
    hull = (ivp_cube((0, 0, 0), (10, 1, 10)), CUBE_TRIANGLES)
    pieces = read_phy(phy_bytes([*posts, hull], hulls=[2]))
    assert [p.points.max(axis=0).round(3).tolist() for p in pieces] == [[1, 1, 10], [10, 1, 10]]


def test_triangles_face_away_from_the_piece() -> None:
    (piece,) = read_phy(CUBE)
    corners = piece.points[piece.triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    outwards = corners.mean(axis=1) - np.array([0, 0, 25])
    assert np.all(np.einsum("ij,ij->i", normals, outwards) > 0)


def test_a_prop_is_scaled_then_turned_then_moved() -> None:
    # Yaw 90 turns +x to +y; scale 2 doubles the shape from 0..10, 0..20, 0..30.
    prop = StaticProp("models/test.mdl", Vec(100, 200, 300), Angle(0, 90, 0), scaling=Vec(2, 2, 2), solidity=6)
    corners = np.array([[0, 0, 0], [10, 20, 30]], dtype=np.float64)
    placed = place_prop(prop, corners)
    assert np.allclose(placed.min(axis=0), [60, 200, 300])
    assert np.allclose(placed.max(axis=0), [100, 220, 360])


def map_with_props(tmp_path: Path, props: list[StaticProp]) -> Path:
    """The fixture box room (open from x, y -240 to 240, z 0 to 192) with the given static props."""
    bsp = BSP(BOX)
    bsp.props = props
    # The static prop lump layout Insurgency's maps use.
    bsp.static_prop_version = StaticPropVersion.V10
    path = tmp_path / "props.bsp"
    bsp.save(str(path))
    return path


def models_dir(tmp_path: Path) -> Path:
    root = tmp_path / "game"
    (root / "models" / "props").mkdir(parents=True)
    (root / "models" / "props" / "crate.phy").write_bytes(CUBE)
    return root


# A ray across the room at crate height, through the origin.
ACROSS = ([-200, 0, 25], [200, 0, 25])


def test_a_solid_prop_with_a_physics_model_blocks_sight(tmp_path: Path) -> None:
    prop = StaticProp("models/props/crate.mdl", Vec(0, 0, 0), Angle(0, 0, 0), solidity=6)
    mesh = load_collision_mesh(map_with_props(tmp_path, [prop]), models_dir(tmp_path))
    assert not mesh.visible(*ACROSS)
    assert mesh.visible([-200, 30, 25], [200, 30, 25])
    assert mesh.inside_solid([[0, 0, 25]]).tolist() == [True]


def test_a_placed_prop_blocks_where_it_stands(tmp_path: Path) -> None:
    # Turned 90 degrees, the crate's 40-unit side runs along x: from x = 80 to 120 around x = 100.
    prop = StaticProp("models\\Props\\Crate.mdl", Vec(100, 0, 0), Angle(0, 90, 0), solidity=6)
    mesh = load_collision_mesh(map_with_props(tmp_path, [prop]), models_dir(tmp_path))
    assert not mesh.visible([85, -100, 25], [85, 100, 25])
    assert mesh.visible([75, -100, 25], [75, 100, 25])


@pytest.mark.parametrize(
    ("model", "solidity"),
    [
        ("models/props/no_physics.mdl", 6),  # no .phy next to the model
        ("models/props/crate.mdl", 0),  # not solid
        ("models/../models/props/crate.mdl", 6),  # a name leaving the models tree
    ],
)
def test_props_that_do_not_collide_are_left_out(tmp_path: Path, model: str, solidity: int) -> None:
    prop = StaticProp(model, Vec(0, 0, 0), Angle(0, 0, 0), solidity=solidity)
    mesh = load_collision_mesh(map_with_props(tmp_path, [prop]), models_dir(tmp_path))
    assert mesh.visible(*ACROSS)


def test_without_a_models_directory_props_are_left_out(tmp_path: Path) -> None:
    prop = StaticProp("models/props/crate.mdl", Vec(0, 0, 0), Angle(0, 0, 0), solidity=6)
    assert load_collision_mesh(map_with_props(tmp_path, [prop])).visible(*ACROSS)


def test_the_mesh_with_props_is_the_same_on_every_build(tmp_path: Path) -> None:
    props = [StaticProp("models/props/crate.mdl", Vec(x, 0, 0), Angle(0, x, 0), solidity=6) for x in (-100, 0, 100)]
    path, root = map_with_props(tmp_path, props), models_dir(tmp_path)
    first, second = load_collision_mesh(path, root), load_collision_mesh(path, root)
    assert first.vertices.tobytes() == second.vertices.tobytes()
    assert first.faces.tobytes() == second.faces.tobytes()


# Byte offsets in CUBE: the solid count, the first ledge (point offset and
# triangle count) and the first triangle's first edge.
SOLID_COUNT = 8
LEDGE = 16 + 4 + 28 + 48
TRIANGLE_COUNT = LEDGE + 12
FIRST_EDGE = LEDGE + 16 + 4


def patched(offset: int, fmt: str, value: int) -> bytes:
    data = bytearray(CUBE)
    struct.pack_into(fmt, data, offset, value)
    return bytes(data)


@pytest.mark.parametrize(
    ("offset", "fmt", "value"),
    [
        (SOLID_COUNT, "<i", 2),  # a second solid past the end
        (SOLID_COUNT, "<i", -1),
        (0, "<i", 1 << 20),  # header size past the end
        (20, "<i", int.from_bytes(b"XXXX", "little")),  # not VPHY
        (26, "<h", 1),  # not a compact surface
        (16, "<i", 1 << 20),  # solid size past the end
        (TRIANGLE_COUNT, "<h", 13),  # one triangle more than written: runs into the points
        (TRIANGLE_COUNT, "<h", 0x7FFF),  # past the end of the file
        (TRIANGLE_COUNT, "<h", 0),
        (TRIANGLE_COUNT, "<h", -1),
        (LEDGE, "<i", 1 << 20),  # points past the end
        (LEDGE, "<i", -4),
        (FIRST_EDGE, "<I", 8),  # the ninth point of an eight-point piece
    ],
)
def test_out_of_range_counts_and_offsets_are_rejected(offset: int, fmt: str, value: int) -> None:
    with pytest.raises(PhyError):
        read_phy(patched(offset, fmt, value))


def test_an_edge_using_exactly_the_last_point_is_read() -> None:
    (piece,) = read_phy(patched(FIRST_EDGE, "<I", 7))
    assert len(piece.points) == 8


def test_a_truncated_file_is_rejected() -> None:
    for length in range(len(CUBE)):
        with pytest.raises(PhyError):
            read_phy(CUBE[:length])


@settings(max_examples=300)
@given(st.integers(0, len(CUBE) - 1), st.integers(0, 255))
def test_a_damaged_byte_reads_or_raises_phy_error(position: int, value: int) -> None:
    data = bytearray(CUBE)
    data[position] = value
    with contextlib.suppress(PhyError):
        read_phy(bytes(data))


def packed_map(tmp_path: Path, prop: StaticProp, files: dict[str, bytes]) -> Path:
    """The props map with `files` packed into its pakfile."""
    bsp = BSP(BOX)
    bsp.props = [prop]
    bsp.static_prop_version = StaticPropVersion.V10
    for name, data in files.items():
        bsp.pakfile.writestr(name, data)
    path = tmp_path / "packed.bsp"
    bsp.save(str(path))
    return path


def test_a_physics_model_packed_in_the_map_blocks_sight_without_a_models_directory(tmp_path: Path) -> None:
    prop = StaticProp("models/props/crate.mdl", Vec(0, 0, 0), Angle(0, 0, 0), solidity=6)
    mesh = load_collision_mesh(packed_map(tmp_path, prop, {"models/props/crate.phy": CUBE}))
    assert not mesh.visible(*ACROSS)
    assert mesh.visible([-200, 30, 25], [200, 30, 25])


def test_a_loose_physics_model_wins_over_the_packed_one(tmp_path: Path) -> None:
    prop = StaticProp("models/props/crate.mdl", Vec(0, 0, 0), Angle(0, 0, 0), solidity=6)
    path = packed_map(tmp_path, prop, {"models/props/crate.phy": b"not a phy file"})
    assert not load_collision_mesh(path, models_dir(tmp_path)).visible(*ACROSS)


def test_a_packed_physics_model_is_found_whatever_the_case_of_its_name(tmp_path: Path) -> None:
    prop = StaticProp("models\\Props\\Crate.mdl", Vec(0, 0, 0), Angle(0, 0, 0), solidity=6)
    mesh = load_collision_mesh(packed_map(tmp_path, prop, {"Models/PROPS/crate.PHY": CUBE}))
    assert not mesh.visible(*ACROSS)


def map_with_dynamic_prop(tmp_path: Path, classname: str, **keys: str) -> Path:
    bsp = BSP(BOX)
    bsp.ents.create_ent(classname=classname, model="models/props/crate.mdl", origin="0 0 0", **keys)
    path = tmp_path / "dynamic.bsp"
    bsp.save(str(path))
    return path


@pytest.mark.parametrize("classname", ["prop_dynamic", "prop_dynamic_override", "Prop_Dynamic"])
def test_a_dynamic_prop_with_a_solid_type_blocks_sight(tmp_path: Path, classname: str) -> None:
    path = map_with_dynamic_prop(tmp_path, classname, solid="6")
    assert not load_collision_mesh(path, models_dir(tmp_path)).visible(*ACROSS)


@pytest.mark.parametrize("keys", [{"solid": "0"}, {}, {"solid": "x"}])
def test_a_dynamic_prop_that_is_not_solid_is_left_out(tmp_path: Path, keys: dict[str, str]) -> None:
    path = map_with_dynamic_prop(tmp_path, "prop_dynamic", **keys)
    assert load_collision_mesh(path, models_dir(tmp_path)).visible(*ACROSS)


def test_a_physics_prop_is_left_out_whatever_its_solid_type(tmp_path: Path) -> None:
    path = map_with_dynamic_prop(tmp_path, "prop_physics", solid="6")
    assert load_collision_mesh(path, models_dir(tmp_path)).visible(*ACROSS)


def test_a_closed_rotating_prop_door_blocks_sight_without_a_solid_key(tmp_path: Path) -> None:
    path = map_with_dynamic_prop(tmp_path, "prop_door_rotating")
    assert not load_collision_mesh(path, models_dir(tmp_path)).visible(*ACROSS)
