"""Displacement surfaces (terrain) read from a compiled map, as triangles.

This is a hand-written reader, the second one in the project after the nav
reader. srctools reads the BSP faces but not the displacement lumps, and the
structs are small and fixed-size (``ddispinfo_t`` and ``CDispVert`` in the
Source SDK 2013 ``bspfile.h``), so a library for this one lump pair is not
worth its weight. The lumps are untrusted input: every count, index and offset
is checked against the lump sizes before use, and a bad value raises
``DisplacementError``.

A displacement turns one four-sided face into a grid of ``(2**power + 1)``
squared vertices. The grid spans the face between its corners, starting at the
corner nearest the displacement's start position and following the face's
winding; each grid point then moves along its offset direction by its offset
distance. Each grid cell becomes two triangles, cut along the diagonal that the
engine takes: the two directions alternate from cell to cell.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from srctools.bsp import BSP, BSP_LUMPS

# ddispinfo_t is 176 bytes; only its leading fields are read:
# startPosition (3 floats), DispVertStart, DispTriStart, power, minTess (the collision flags),
# smoothingAngle, contents, MapFace.
# vbsp stores the Hammer collision flags in the ``minTess`` field; the engine's other bits are not flags.
NO_PHYSICS_COLLISION = 2
NO_HULL_COLLISION = 4
NO_RAY_COLLISION = 8
_DISPINFO_SIZE = 176
_DISPINFO_HEAD = struct.Struct("<3fiiiifiH")
# CDispVert: offset direction (3 floats), offset distance, alpha.
_DISP_VERT_SIZE = 20
# The engine allows powers 2 to 4; 1 is accepted for hand-built maps.
_MIN_POWER = 1
_MAX_POWER = 4


class DisplacementError(ValueError):
    """The displacement lumps of a map are malformed."""


@dataclass(frozen=True)
class Displacement:
    """One displacement: its face's index, the face's corners from the start
    corner on, the displaced grid (row-major, ``size`` by ``size``) and the
    largest distance any grid point moved. ``flags`` holds the ``NO_*_COLLISION`` bits Hammer set."""

    face: int
    corners: NDArray[np.float64]
    vertices: NDArray[np.float64]
    size: int
    max_offset: float
    flags: int = 0

    def triangles(self) -> NDArray[np.int64]:
        """Vertex indices of the grid's triangles, two per cell: the first of every cell, then the second.

        The engine cuts cell ``row * size + column`` by whether that number is even or odd (static read of the
        collision tree's builder in ``engine.dll``), so neighbours are cut in opposite directions."""
        n = self.size
        rows, cols = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
        a = (rows * n + cols).ravel()
        b, c, d = a + n, a + n + 1, a + 1
        even = (a % 2 == 0)[:, None]
        first = np.where(even, np.stack([a, b, c], axis=1), np.stack([a, b, d], axis=1))
        second = np.where(even, np.stack([a, c, d], axis=1), np.stack([d, b, c], axis=1))
        return np.concatenate([first, second]).astype(np.int64)


def read_displacements(bsp: BSP) -> list[Displacement]:
    """Every displacement of a map, in the order of the DISPINFO lump."""
    info = bsp.lumps[BSP_LUMPS.DISPINFO].data
    verts = bsp.lumps[BSP_LUMPS.DISP_VERTS].data
    if len(info) % _DISPINFO_SIZE:
        raise DisplacementError(f"DISPINFO lump size {len(info)} is not a multiple of {_DISPINFO_SIZE}")
    if len(verts) % _DISP_VERT_SIZE:
        raise DisplacementError(f"DISP_VERTS lump size {len(verts)} is not a multiple of {_DISP_VERT_SIZE}")
    vert_count = len(verts) // _DISP_VERT_SIZE
    offsets = np.frombuffer(verts, dtype="<f4").reshape(vert_count, 5).astype(np.float64)
    result = []
    for index in range(len(info) // _DISPINFO_SIZE):
        sx, sy, sz, vert_start, _tri_start, power, min_tess, _smoothing, _contents, face_index = (
            _DISPINFO_HEAD.unpack_from(info, index * _DISPINFO_SIZE)
        )
        if not _MIN_POWER <= power <= _MAX_POWER:
            raise DisplacementError(f"displacement {index}: power {power} is outside {_MIN_POWER}..{_MAX_POWER}")
        size = 2**power + 1
        if vert_start < 0 or vert_start + size * size > vert_count:
            raise DisplacementError(f"displacement {index}: vertices {vert_start}+{size * size} exceed {vert_count}")
        if face_index >= len(bsp.faces):
            raise DisplacementError(f"displacement {index}: face {face_index} exceeds {len(bsp.faces)} faces")
        face = bsp.faces[face_index]
        if len(face.edges) != 4:
            raise DisplacementError(f"displacement {index}: face {face_index} has {len(face.edges)} sides, not 4")
        corners = np.array([tuple(edge.a) for edge in face.edges], dtype=np.float64)
        start = np.array([sx, sy, sz], dtype=np.float64)
        first = int(np.argmin(np.linalg.norm(corners - start, axis=1)))
        corners = np.roll(corners, -first, axis=0)
        grid = offsets[vert_start : vert_start + size * size]
        vertices = displaced_grid(corners, grid, size)
        max_offset = float(np.max(np.abs(grid[:, 3]) * np.linalg.norm(grid[:, :3], axis=1)))
        result.append(
            Displacement(
                face_index,
                corners,
                vertices,
                size,
                max_offset,
                min_tess & (NO_PHYSICS_COLLISION | NO_HULL_COLLISION | NO_RAY_COLLISION),
            )
        )
    return result


def displaced_grid(corners: NDArray[np.float64], offsets: NDArray[np.float64], size: int) -> NDArray[np.float64]:
    """The grid points of a displacement: ``corners`` are the face's four corners
    from the start corner on, ``offsets`` holds a row per point (direction x, y,
    z, distance, alpha), row-major."""
    steps = np.linspace(0.0, 1.0, size)
    left = corners[0] + np.outer(steps, corners[1] - corners[0])
    right = corners[3] + np.outer(steps, corners[2] - corners[3])
    base = left[:, None, :] + steps[None, :, None] * (right - left)[:, None, :]
    displaced: NDArray[np.float64] = base.reshape(-1, 3) + offsets[:, :3] * offsets[:, 3:4]
    return displaced
