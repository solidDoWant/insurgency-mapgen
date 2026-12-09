"""Collision shapes of a model, read from its ``.phy`` physics file.

This is a hand-written reader, the third one in the project after the nav
reader and the displacement reader. srctools reads MDL files but not ``.phy``
files, and only a small, fixed part of the format is needed. The file is
untrusted input: every count, size and offset is checked against the file's
length before use, and a bad value raises ``PhyError``.

The layout follows the Source SDK 2013 headers (``phyfile.h``,
``vcollide_parse.h``) and the IVP compact surface it wraps:

- ``phyheader_t`` (16 bytes): header size, id, solid count, checksum. The
  solids start at the header size.
- Per solid: ``int size`` (bytes that follow in this solid), then the
  ``compactsurfaceheader_t`` rest: ``"VPHY"``, version, model type (0 is an
  IVP compact surface, the only type read), surface size, drag axis areas
  (3 floats) and axis map size; 32 bytes with the size.
- The IVP compact surface (48 bytes): mass centre, rotation inertia, radius,
  deviation and byte size, the offset of the ledge tree root, three ints.
- Ledges (convex pieces) follow it, each 16 bytes: point offset (from the
  ledge's start), client data, flags, triangle count, padding. Its triangles
  follow it, 16 bytes each: one int of triangle data, then three edges whose
  low 16 bits are the index of the edge's start point. The next ledge starts
  after the last triangle.
- Points are 16 bytes each (x, y, z, unused floats). The ledges end where the
  first ledge's points begin.
- The low two bits of a ledge's flags word (``has_chilren_flag`` in IVP) are
  set on the convex hull that the ledge tree keeps of a group of pieces, for a
  quick test before the pieces. A hull is not part of the shape (it would fill
  an arch or the space under a stair), so it is skipped.

IVP coordinates are metres with y pointing down; model space is inches with z
up: ``(x, y, z) -> (x, z, -y) / 0.0254``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_PHY_HEADER = struct.Struct("<iiii")
_SOLID_HEADER = struct.Struct("<i4shhi3fi")
_SURFACE_SIZE = 48
_LEDGE = struct.Struct("<iiIhh")
_TRIANGLE_SIZE = 16
_POINT_SIZE = 16
_VPHY = b"VPHY"
_COMPACT_SURFACE = 0
_METRES_TO_INCHES = 1 / 0.0254
# The bits of a ledge's flags that mark a hull of other ledges.
_HULL_FLAGS = 0b11
# A sane ceiling on solids per model; real props have one or a few.
_MAX_SOLIDS = 1024


class PhyError(ValueError):
    """A ``.phy`` file is malformed."""


@dataclass(frozen=True)
class ConvexPiece:
    """One convex piece of a collision model: its points (model space, inches)
    and its triangles as indices into them, wound counter-clockwise seen from
    outside."""

    points: NDArray[np.float64]
    triangles: NDArray[np.int64]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise PhyError(message)


def read_phy(data: bytes) -> list[ConvexPiece]:
    """The convex pieces of every solid in a ``.phy`` file's bytes, in file order."""
    _check(len(data) >= _PHY_HEADER.size, f"file of {len(data)} bytes is shorter than its header")
    header_size, _ident, solid_count, _checksum = _PHY_HEADER.unpack_from(data, 0)
    _check(_PHY_HEADER.size <= header_size <= len(data), f"header size {header_size} is out of range")
    _check(0 <= solid_count <= _MAX_SOLIDS, f"solid count {solid_count} is out of range")
    pieces: list[ConvexPiece] = []
    offset = header_size
    for solid in range(solid_count):
        _check(offset + _SOLID_HEADER.size <= len(data), f"solid {solid}: header runs past the end of the file")
        size, ident, _version, model_type, _surface, *_rest = _SOLID_HEADER.unpack_from(data, offset)
        end = offset + 4 + size
        _check(ident == _VPHY, f"solid {solid}: id {ident!r} is not {_VPHY!r}")
        _check(model_type == _COMPACT_SURFACE, f"solid {solid}: model type {model_type} is not a compact surface")
        _check(_SOLID_HEADER.size - 4 + _SURFACE_SIZE <= size and end <= len(data), f"solid {solid}: size {size}")
        pieces += _read_ledges(data, offset + _SOLID_HEADER.size + _SURFACE_SIZE, end, solid)
        offset = end
    return pieces


def _read_ledges(data: bytes, start: int, end: int, solid: int) -> list[ConvexPiece]:
    """The ledges of one compact surface, from ``start`` up to the first ledge's points (before ``end``)."""
    pieces: list[ConvexPiece] = []
    ledge = start
    points_start = end
    while ledge < points_start:
        where = f"solid {solid}, ledge at {ledge}"
        _check(ledge + _LEDGE.size <= end, f"{where}: header runs past the solid")
        point_offset, _client, flags, triangle_count, _pad = _LEDGE.unpack_from(data, ledge)
        triangles_end = ledge + _LEDGE.size + triangle_count * _TRIANGLE_SIZE
        _check(triangle_count > 0, f"{where}: triangle count {triangle_count}")
        _check(triangles_end <= min(end, points_start), f"{where}: {triangle_count} triangles run past its data")
        points = ledge + point_offset
        _check(start < points <= end and (points - start) % 4 == 0, f"{where}: point offset {point_offset}")
        points_start = min(points_start, points)
        if flags & _HULL_FLAGS:
            ledge = triangles_end
            continue
        edges = np.frombuffer(data, dtype="<u4", count=triangle_count * 4, offset=ledge + _LEDGE.size)
        indices = (edges.reshape(triangle_count, 4)[:, 1:] & 0xFFFF).astype(np.int64)
        used = int(indices.max()) + 1
        _check(points + used * _POINT_SIZE <= end, f"{where}: point {used - 1} runs past the solid")
        raw = np.frombuffer(data, dtype="<f4", count=used * 4, offset=points).reshape(used, 4).astype(np.float64)
        _check(bool(np.isfinite(raw[:, :3]).all()), f"{where}: a point is not a finite number")
        model = np.stack([raw[:, 0], raw[:, 2], -raw[:, 1]], axis=1) * _METRES_TO_INCHES
        pieces.append(ConvexPiece(model, _outward(model, indices)))
        ledge = triangles_end
    return pieces


def _outward(points: NDArray[np.float64], triangles: NDArray[np.int64]) -> NDArray[np.int64]:
    """The triangles of a convex piece, each flipped where needed to face away from the piece's centre."""
    corners = points[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    inward = np.einsum("ij,ij->i", normals, corners.mean(axis=1) - points[np.unique(triangles)].mean(axis=0)) < 0
    result = triangles.copy()
    result[inward] = result[inward][:, ::-1]
    return result


def read_phy_file(path: Path) -> list[ConvexPiece]:
    """The convex pieces of a ``.phy`` file; ``PhyError`` names the file when it is malformed."""
    try:
        return read_phy(path.read_bytes())
    except PhyError as error:
        raise PhyError(f"{path}: {error}") from error
