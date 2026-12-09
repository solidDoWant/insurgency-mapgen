"""Reader and writer for the Insurgency (2014) nav mesh (`<map>.nav`).

This is the one file-format parser the project writes itself: no maintained
library reads the Insurgency nav format (SPEC.md, principle 4). Everything
else (BSP, VMF, KeyValues, VPK) goes through srctools.

The layout is the Source SDK 2013 version 16 format (`nav_file.cpp`), with
two additions found by parsing every shipped corpus nav to its last byte:

* every area ends with one extra uint32 after its visibility block
  (`NavArea.insurgency_area_data`; its meaning is unknown, so it is kept raw);
* from sub-version 4 on, every hiding spot ends with one extra uint16
  (`HidingSpot.insurgency_data`; unknown, kept raw).

`docs/dev/nav-format.md` lists every field. All numbers are little-endian.
`read_nav` followed by `write_nav` gives back the input bytes exactly: that
round trip is the proof that no field is skipped.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import IntEnum
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

NAV_MAGIC: Final = 0xFEEDFACE
NAV_VERSION: Final = 16
# Insurgency's own sub-versions that this module knows the layout of.
SUPPORTED_SUB_VERSIONS: Final = (3, 4)
# The first sub-version whose hiding spots carry the extra uint16.
_HIDING_SPOT_DATA_SUB_VERSION: Final = 4

# One entry of an area's potentially-visible list: area id and visibility flags.
VISIBLE_AREA_DTYPE: Final = np.dtype([("area_id", "<u4"), ("attributes", "u1")])

Vec3 = tuple[float, float, float]

# The engine's world limit is 16384 units each way; anything past this is not a real map.
MAX_COORDINATE: Final = 65536.0


class NavFormatError(ValueError):
    """The bytes are not a nav file this module can read. `offset` is where reading stopped."""

    def __init__(self, message: str, offset: int | None = None) -> None:
        super().__init__(message if offset is None else f"{message} at byte {offset}")
        self.message = message
        self.offset = offset

    def __reduce__(self) -> tuple[type[NavFormatError], tuple[str, int | None]]:
        # The two-argument constructor must survive the trip from a worker process.
        return (type(self), (self.message, self.offset))


class Direction(IntEnum):
    """Index of an area's connection lists (Source's NavDirType)."""

    NORTH = 0
    EAST = 1
    SOUTH = 2
    WEST = 3


class AreaAttribute(IntEnum):
    """Area attribute bits from the Source SDK 2013 (NavAttributeType)."""

    CROUCH = 0x0001
    JUMP = 0x0002
    PRECISE = 0x0004
    NO_JUMP = 0x0008
    STOP = 0x0010
    RUN = 0x0020
    WALK = 0x0040
    AVOID = 0x0080
    TRANSIENT = 0x0100
    DONT_HIDE = 0x0200
    STAND = 0x0400
    NO_HOSTAGES = 0x0800
    STAIRS = 0x1000
    NO_MERGE = 0x2000
    OBSTACLE_TOP = 0x4000
    CLIFF = 0x8000


class HidingSpotFlag(IntEnum):
    """Hiding spot flag bits from the Source SDK 2013 (HidingSpot)."""

    IN_COVER = 0x01
    GOOD_SNIPER_SPOT = 0x02
    IDEAL_SNIPER_SPOT = 0x04
    EXPOSED = 0x08


@dataclass(frozen=True, slots=True)
class HidingSpot:
    id: int
    position: Vec3
    flags: int
    # Extra uint16 from sub-version 4 on, None before; meaning unknown.
    insurgency_data: int | None


@dataclass(frozen=True, slots=True)
class EncounterSpot:
    hiding_spot_id: int
    # Position along the path, 0..255 for 0..1.
    parametric_distance: int


@dataclass(frozen=True, slots=True)
class EncounterPath:
    from_area_id: int
    from_direction: int
    to_area_id: int
    to_direction: int
    spots: tuple[EncounterSpot, ...]


@dataclass(frozen=True, slots=True, eq=False)
class NavArea:
    id: int
    # AreaAttribute bits; Insurgency may set bits the SDK doesn't name.
    attributes: int
    north_west: Vec3
    south_east: Vec3
    north_east_z: float
    south_west_z: float
    # Area ids reachable in each Direction, indexed by Direction.
    connections: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    hiding_spots: tuple[HidingSpot, ...]
    encounter_paths: tuple[EncounterPath, ...]
    # 1-based index into NavMesh.places; 0 means no place.
    place_index: int
    ladders_up: tuple[int, ...]
    ladders_down: tuple[int, ...]
    earliest_occupy_times: tuple[float, float]
    # Light intensity at the four corners: north-west, north-east, south-east, south-west.
    light_intensity: tuple[float, float, float, float]
    # VISIBLE_AREA_DTYPE entries.
    visible_areas: npt.NDArray[np.void]
    inherit_visibility_from: int
    # Per-area uint32 Insurgency adds after the visibility block; meaning unknown.
    insurgency_area_data: int

    @property
    def corners(self) -> tuple[Vec3, Vec3, Vec3, Vec3]:
        """The four corners with their heights: north-west, north-east, south-east, south-west."""
        nw, se = self.north_west, self.south_east
        return (
            nw,
            (se[0], nw[1], self.north_east_z),
            se,
            (nw[0], se[1], self.south_west_z),
        )

    def connected(self, direction: Direction) -> tuple[int, ...]:
        return self.connections[direction]


@dataclass(frozen=True, slots=True)
class NavLadder:
    id: int
    width: float
    top: Vec3
    bottom: Vec3
    length: float
    direction: int
    top_forward_area_id: int
    top_left_area_id: int
    top_right_area_id: int
    top_behind_area_id: int
    bottom_area_id: int


@dataclass(frozen=True, slots=True, eq=False)
class NavMesh:
    version: int
    sub_version: int
    bsp_size: int
    is_analyzed: bool
    places: tuple[str, ...]
    has_unnamed_areas: bool
    areas: tuple[NavArea, ...]
    ladders: tuple[NavLadder, ...]

    def place_name(self, area: NavArea) -> str | None:
        """The area's place name, or None when it has none."""
        if area.place_index == 0 or area.place_index > len(self.places):
            return None
        return self.places[area.place_index - 1]


_U8 = struct.Struct("<B")
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_HEADER = struct.Struct("<IIIIB")
_AREA_HEAD = struct.Struct("<II3f3f2f")
_SPOT = struct.Struct("<I3fB")
_SPOT_DATA = struct.Struct("<H")
_PATH_HEAD = struct.Struct("<IBIBB")
_PATH_SPOT = struct.Struct("<IB")
_AREA_TIMES_LIGHT = struct.Struct("<2f4f")
_LADDER = struct.Struct("<If3f3ffI5I")


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = memoryview(data)
        self.offset = 0

    def need(self, size: int, what: str) -> None:
        if self.offset + size > len(self.data):
            raise NavFormatError(
                f"truncated {what}: needs {size} bytes, {len(self.data) - self.offset} left", self.offset
            )

    def unpack(self, fmt: struct.Struct, what: str) -> tuple[Any, ...]:
        self.need(fmt.size, what)
        values = fmt.unpack_from(self.data, self.offset)
        self.offset += fmt.size
        return values

    def u8(self, what: str) -> int:
        return int(self.unpack(_U8, what)[0])

    def u16(self, what: str) -> int:
        return int(self.unpack(_U16, what)[0])

    def u32(self, what: str) -> int:
        return int(self.unpack(_U32, what)[0])

    def u32_list(self, count: int, what: str) -> tuple[int, ...]:
        self.need(4 * count, what)
        values = struct.unpack_from(f"<{count}I", self.data, self.offset)
        self.offset += 4 * count
        return values

    def raw(self, size: int, what: str) -> bytes:
        self.need(size, what)
        value = bytes(self.data[self.offset : self.offset + size])
        self.offset += size
        return value


def read_nav(data: bytes) -> NavMesh:
    """Parse a nav file. Raises NavFormatError, with the byte offset, on anything it can't read."""
    r = _Reader(data)
    r.need(_HEADER.size, "header")
    magic, version, sub_version, bsp_size, is_analyzed = _HEADER.unpack_from(r.data, 0)
    if magic != NAV_MAGIC:
        raise NavFormatError(f"not a nav file (magic {hex(magic)})", 0)
    if version != NAV_VERSION:
        raise NavFormatError(f"unsupported nav version {version} (reads {NAV_VERSION})", 4)
    if sub_version not in SUPPORTED_SUB_VERSIONS:
        raise NavFormatError(f"unsupported Insurgency sub-version {sub_version} (reads {SUPPORTED_SUB_VERSIONS})", 8)
    _check_bool(is_analyzed, "analyzed flag", 16)
    r.offset = _HEADER.size

    places = []
    for _ in range(r.u16("place count")):
        start = r.offset
        raw = r.raw(r.u16("place name length"), "place name")
        if not raw.endswith(b"\0"):
            raise NavFormatError("place name without a terminating NUL", start)
        places.append(raw[:-1].decode("latin-1"))
    flag_offset = r.offset
    has_unnamed_areas = r.u8("unnamed-areas flag")
    _check_bool(has_unnamed_areas, "unnamed-areas flag", flag_offset)

    area_count = r.u32("area count")
    areas = [_read_area(r, sub_version) for _ in range(area_count)]

    ladder_count = r.u32("ladder count")
    ladders = []
    for _ in range(ladder_count):
        v = r.unpack(_LADDER, "ladder")
        ladders.append(
            NavLadder(
                v[0],
                v[1],
                v[2:5],
                v[5:8],
                *v[8:],
            )
        )

    if r.offset != len(r.data):
        raise NavFormatError(f"{len(r.data) - r.offset} unread bytes after the ladders", r.offset)
    return NavMesh(
        version=version,
        sub_version=sub_version,
        bsp_size=bsp_size,
        is_analyzed=bool(is_analyzed),
        places=tuple(places),
        has_unnamed_areas=bool(has_unnamed_areas),
        areas=tuple(areas),
        ladders=tuple(ladders),
    )


def check_mesh(mesh: NavMesh) -> None:
    """Refuse values the analyzers can't handle: non-finite or absurd coordinates and dangling ids."""

    def check_point(point: tuple[float, ...], what: str) -> None:
        for value in point:
            if not math.isfinite(value) or abs(value) > MAX_COORDINATE:
                raise NavFormatError(f"{what} has coordinate {value}: not finite or beyond +-{MAX_COORDINATE:g}")

    area_ids = {area.id for area in mesh.areas}
    ladder_ids = {ladder.id for ladder in mesh.ladders}
    for area in mesh.areas:
        what = f"area {area.id}"
        check_point(area.north_west, what)
        check_point(area.south_east, what)
        check_point((area.north_east_z, area.south_west_z), what)
        for ids in area.connections:
            for other in ids:
                if other not in area_ids:
                    raise NavFormatError(f"{what} connects to missing area {other}")
        for ladder_id in (*area.ladders_up, *area.ladders_down):
            if ladder_id not in ladder_ids:
                raise NavFormatError(f"{what} uses missing ladder {ladder_id}")
    for ladder in mesh.ladders:
        what = f"ladder {ladder.id}"
        check_point(ladder.top, what)
        check_point(ladder.bottom, what)
        check_point((ladder.width, ladder.length), what)
        for other in (
            ladder.top_forward_area_id,
            ladder.top_left_area_id,
            ladder.top_right_area_id,
            ladder.top_behind_area_id,
        ):
            if other and other not in area_ids:
                raise NavFormatError(f"{what} leads to missing area {other}")


def _check_bool(value: int, what: str, offset: int) -> None:
    if value not in (0, 1):
        raise NavFormatError(f"{what} is {value}, not 0 or 1", offset)


def _read_area(r: _Reader, sub_version: int) -> NavArea:
    head = r.unpack(_AREA_HEAD, "area")
    north, east, south, west = (r.u32_list(r.u32("connection count"), "connections") for _ in Direction)

    spots = []
    for _ in range(r.u8("hiding spot count")):
        spot_id, x, y, z, flags = r.unpack(_SPOT, "hiding spot")
        extra = r.u16("hiding spot data") if sub_version >= _HIDING_SPOT_DATA_SUB_VERSION else None
        spots.append(HidingSpot(spot_id, (x, y, z), flags, extra))

    paths = []
    for _ in range(r.u32("encounter path count")):
        from_id, from_dir, to_id, to_dir, spot_count = r.unpack(_PATH_HEAD, "encounter path")
        path_spots = tuple(EncounterSpot(*r.unpack(_PATH_SPOT, "encounter spot")) for _ in range(spot_count))
        paths.append(EncounterPath(from_id, from_dir, to_id, to_dir, path_spots))

    place_index = r.u16("place index")
    ladders_up = r.u32_list(r.u32("ladder count"), "ladder ids")
    ladders_down = r.u32_list(r.u32("ladder count"), "ladder ids")
    times_light = r.unpack(_AREA_TIMES_LIGHT, "occupy times and light")

    visible_count = r.u32("visible area count")
    r.need(VISIBLE_AREA_DTYPE.itemsize * visible_count, "visible areas")
    visible = np.frombuffer(r.data, dtype=VISIBLE_AREA_DTYPE, count=visible_count, offset=r.offset).copy()
    r.offset += VISIBLE_AREA_DTYPE.itemsize * visible_count

    return NavArea(
        id=head[0],
        attributes=head[1],
        north_west=head[2:5],
        south_east=head[5:8],
        north_east_z=head[8],
        south_west_z=head[9],
        connections=(north, east, south, west),
        hiding_spots=tuple(spots),
        encounter_paths=tuple(paths),
        place_index=place_index,
        ladders_up=ladders_up,
        ladders_down=ladders_down,
        earliest_occupy_times=times_light[0:2],
        light_intensity=times_light[2:6],
        visible_areas=visible,
        inherit_visibility_from=r.u32("inherited visibility area"),
        insurgency_area_data=r.u32("Insurgency area data"),
    )


def write_nav(mesh: NavMesh) -> bytes:
    """Serialize a mesh in the layout `read_nav` reads."""
    if mesh.sub_version not in SUPPORTED_SUB_VERSIONS:
        raise ValueError(f"unsupported Insurgency sub-version {mesh.sub_version}")
    with_spot_data = mesh.sub_version >= _HIDING_SPOT_DATA_SUB_VERSION
    out: list[bytes] = [
        _HEADER.pack(NAV_MAGIC, mesh.version, mesh.sub_version, mesh.bsp_size, int(mesh.is_analyzed)),
        _U16.pack(len(mesh.places)),
    ]
    for name in mesh.places:
        raw = name.encode("latin-1") + b"\0"
        out += [_U16.pack(len(raw)), raw]
    out += [_U8.pack(int(mesh.has_unnamed_areas)), _U32.pack(len(mesh.areas))]
    for area in mesh.areas:
        _write_area(out, area, with_spot_data)
    out.append(_U32.pack(len(mesh.ladders)))
    for ladder in mesh.ladders:
        out.append(
            _LADDER.pack(
                ladder.id,
                ladder.width,
                *ladder.top,
                *ladder.bottom,
                ladder.length,
                ladder.direction,
                ladder.top_forward_area_id,
                ladder.top_left_area_id,
                ladder.top_right_area_id,
                ladder.top_behind_area_id,
                ladder.bottom_area_id,
            )
        )
    return b"".join(out)


def with_light_intensity(mesh: NavMesh, lights: Mapping[int, tuple[float, float, float, float]]) -> NavMesh:
    """A copy of the mesh with new corner light for the given area ids; every other value is kept.

    The corner light is the only light a bot reads, so this is how a fixture nav gets a chosen light
    level without regenerating the mesh. Raises ValueError naming any id that is not an area.
    """
    missing = sorted(set(lights) - {area.id for area in mesh.areas})
    if missing:
        raise ValueError(f"no nav area with id {', '.join(map(str, missing))}")
    areas = tuple(replace(area, light_intensity=lights[area.id]) if area.id in lights else area for area in mesh.areas)
    return replace(mesh, areas=areas)


def _u32_list(values: tuple[int, ...]) -> bytes:
    return _U32.pack(len(values)) + struct.pack(f"<{len(values)}I", *values)


def _write_area(out: list[bytes], area: NavArea, with_spot_data: bool) -> None:
    out.append(
        _AREA_HEAD.pack(
            area.id, area.attributes, *area.north_west, *area.south_east, area.north_east_z, area.south_west_z
        )
    )
    out += [_u32_list(ids) for ids in area.connections]
    out.append(_U8.pack(len(area.hiding_spots)))
    for spot in area.hiding_spots:
        out.append(_SPOT.pack(spot.id, *spot.position, spot.flags))
        if with_spot_data:
            if spot.insurgency_data is None:
                raise ValueError(f"hiding spot {spot.id} needs insurgency_data in this sub-version")
            out.append(_SPOT_DATA.pack(spot.insurgency_data))
    out.append(_U32.pack(len(area.encounter_paths)))
    for path in area.encounter_paths:
        out.append(
            _PATH_HEAD.pack(path.from_area_id, path.from_direction, path.to_area_id, path.to_direction, len(path.spots))
        )
        out += [_PATH_SPOT.pack(s.hiding_spot_id, s.parametric_distance) for s in path.spots]
    out += [
        _U16.pack(area.place_index),
        _u32_list(area.ladders_up),
        _u32_list(area.ladders_down),
        _AREA_TIMES_LIGHT.pack(*area.earliest_occupy_times, *area.light_intensity),
        _U32.pack(len(area.visible_areas)),
        np.ascontiguousarray(area.visible_areas, dtype=VISIBLE_AREA_DTYPE).tobytes(),
        _U32.pack(area.inherit_visibility_from),
        _U32.pack(area.insurgency_area_data),
    ]


def load_nav(path: Path) -> NavMesh:
    """Read a nav file from disk and check its values (see check_mesh); the error names the file."""
    try:
        mesh = read_nav(path.read_bytes())
        check_mesh(mesh)
    except NavFormatError as error:
        raise NavFormatError(f"{path}: {error.message}", error.offset) from error
    return mesh
