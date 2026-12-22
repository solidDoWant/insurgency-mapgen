"""Writes a spec's layout as a VMF with srctools.

Every brush sits in the visgroup named after the spec ID that produced it. The ID map lists
each solid's spec ID and each element's bounding box, so a coordinate in the compiled map
traces back to its spec element.
"""

import json
import math
import re
from dataclasses import dataclass, field
from itertools import pairwise, product

from srctools import Vec
from srctools.vmf import VMF, Side, Solid, UVAxis

from mapgen.build.entities import add_entities
from mapgen.build.layout import HULL_ID, HULL_KIND, SKY_KIND, Layout, Point, Wedge, grounded, make_layout
from mapgen.build.overview import overview_files
from mapgen.build.script import build_script
from mapgen.build.sky import DEFAULT_SKY
from mapgen.spec.model import Spec

SURFACE_TEXTURE = "dev/dev_measuregeneric01"
HIDDEN_TEXTURE = "tools/toolsnodraw"
SKY_TEXTURE = "tools/toolsskybox"
TRIGGER_TEXTURE = "tools/toolstrigger"
TRIGGER_KIND = "trigger"
IDS_SCHEMA_VERSION = 1
Face = list[tuple[float, float, float]]


@dataclass(frozen=True)
class BuiltMap:
    """The files `mapgen build` writes for a spec."""

    name: str
    vmf: str
    ids: str
    script: str
    # What the files were written from; `prepare_build` checks them against it.
    spec: Spec | None = field(default=None, compare=False, repr=False)
    # Overview files (path under the game folder, bytes), shipped beside the BSP.
    overview: tuple[tuple[str, bytes], ...] = field(default=(), compare=False, repr=False)


def _sub(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _outward(face: Face, center: tuple[float, ...]) -> tuple[Face, tuple[float, float, float]]:
    """The face wound so its plane normal points away from the brush's center."""
    normal = _cross(_sub(face[1], face[0]), _sub(face[2], face[0]))
    if sum(n * (face[0][i] - center[i]) for i, n in enumerate(normal)) < 0:
        face = face[::-1]
        normal = (-normal[0], -normal[1], -normal[2])
    return face, normal


def _box_faces(lo: Point, hi: Point) -> list[Face]:
    corners = {
        key: tuple(float((hi if bit else lo)[axis]) for axis, bit in enumerate(key))
        for key in product((0, 1), repeat=3)
    }
    faces: list[Face] = []
    for axis in range(3):
        u, v = [i for i in range(3) if i != axis]
        for bit in (0, 1):
            ring = [(0, 0), (1, 0), (1, 1), (0, 1)]
            keys = []
            for a, b in ring:
                key = [0, 0, 0]
                key[axis], key[u], key[v] = bit, a, b
                keys.append(tuple(key))
            faces.append([corners[key] for key in keys])  # ty: ignore[invalid-argument-type]
    return faces


def _wedge_faces(wedge: Wedge) -> list[Face]:
    n, a = wedge.axis, 1 - wedge.axis
    near = wedge.hi[n] if wedge.high_side > 0 else wedge.lo[n]
    far = wedge.lo[n] if wedge.high_side > 0 else wedge.hi[n]

    def point(along: int, side: int, z: int) -> tuple[float, float, float]:
        coords = [0.0, 0.0, float(z)]
        coords[n], coords[a] = float(side), float(along)
        return (coords[0], coords[1], coords[2])

    ends = (wedge.lo[a], wedge.hi[a])
    low, high = wedge.lo[2], wedge.hi[2]
    return [
        [point(ends[0], far, low), point(ends[1], far, low), point(ends[1], near, low), point(ends[0], near, low)],
        [point(ends[0], near, low), point(ends[1], near, low), point(ends[1], near, high), point(ends[0], near, high)],
        [point(ends[0], far, low), point(ends[1], far, low), point(ends[1], near, high), point(ends[0], near, high)],
        [point(ends[0], far, low), point(ends[0], near, low), point(ends[0], near, high)],
        [point(ends[1], far, low), point(ends[1], near, low), point(ends[1], near, high)],
    ]


def _axes(normal: tuple[float, float, float]) -> tuple[UVAxis, UVAxis]:
    """Texture axes aligned to the world, from the face's dominant axis."""
    dominant = max(range(3), key=lambda i: abs(normal[i]))
    if dominant == 2:
        return UVAxis(1, 0, 0), UVAxis(0, -1, 0)
    if dominant == 0:
        return UVAxis(0, 1, 0), UVAxis(0, 0, -1)
    return UVAxis(1, 0, 0), UVAxis(0, 0, -1)


class _Air:
    """Which points are open space a player can see, to pick visible or hidden textures."""

    def __init__(self, layout: Layout) -> None:
        self.boxes = [(area.min, area.box.max) for area in layout.areas]
        self.boxes += [(hole.lo, hole.hi) for hole in layout.holes]
        self.solids = [(s.lo, s.hi) for s in layout.slabs if s.kind == "solid" and s.spec_id != HULL_ID]

    def near(self, axis: int, value: float) -> list[tuple[Point, Point]]:
        """The boxes, air and solid, that a plane at `value` on `axis` passes through."""
        return [box for box in self.boxes + self.solids if box[0][axis] <= value < box[1][axis]]

    def __contains__(self, point: tuple[float, float, float]) -> bool:
        def inside(box: tuple[Point, Point]) -> bool:
            return all(box[0][i] <= point[i] < box[1][i] for i in range(3))

        return any(inside(box) for box in self.boxes) and not any(inside(box) for box in self.solids)


def _cell_centers(breaks: set[float] | set[int], lo: float, hi: float) -> list[float]:
    """The middle of every interval between the breakpoints inside `lo..hi`."""
    cuts = sorted({lo, hi} | {b for b in breaks if lo < b < hi})
    return [(a + b) / 2 for a, b in pairwise(cuts)]


def _samples(face: Face, normal: tuple[float, float, float], air: _Air) -> list[tuple[float, float, float]]:
    """Points on the face that between them touch every region the air can differ over."""
    dominant = max(range(3), key=lambda i: abs(normal[i]))
    if sum(abs(normal[i]) > 1e-9 for i in range(3)) == 1:
        u, v = [i for i in range(3) if i != dominant]
        plane = face[0][dominant]
        nearby = air.near(dominant, plane + math.copysign(0.5, normal[dominant]))
        breaks = ({box[k][u] for box in nearby for k in (0, 1)}, {box[k][v] for box in nearby for k in (0, 1)})
        spans = [(min(p[i] for p in face), max(p[i] for p in face)) for i in (u, v)]
        points = []
        for cu in _cell_centers(breaks[0], *spans[0]):
            for cv in _cell_centers(breaks[1], *spans[1]):
                point = [0.0, 0.0, 0.0]
                point[dominant], point[u], point[v] = plane, cu, cv
                points.append((point[0], point[1], point[2]))
        return points
    steps = [(i + 0.5) / 8 for i in range(8)]
    return [  # ty: ignore[invalid-explicit-return]
        tuple(face[0][k] + s * (face[1][k] - face[0][k]) + t * (face[2][k] - face[0][k]) for k in range(3))
        for s in steps
        for t in steps
        if len(face) == 4 or s + t < 1
    ]


def _texture(kind: str, face: Face, normal: tuple[float, float, float], air: _Air) -> str:
    if kind == SKY_KIND:
        return SKY_TEXTURE
    if kind == HULL_KIND:
        return HIDDEN_TEXTURE
    if kind == TRIGGER_KIND:
        return TRIGGER_TEXTURE
    size = sum(abs(x) for x in normal) or 1.0
    for p in _samples(face, normal, air):
        probe = (p[0] + 0.5 * normal[0] / size, p[1] + 0.5 * normal[1] / size, p[2] + 0.5 * normal[2] / size)
        if probe in air:
            return SURFACE_TEXTURE
    return HIDDEN_TEXTURE


def _solid(vmf: VMF, faces: list[Face], kind: str, air: _Air) -> Solid:
    points = [p for face in faces for p in face]
    center = tuple(sum(p[i] for p in points) / len(points) for i in range(3))
    solid = Solid(vmf)
    for face in faces:
        wound, normal = _outward(face, center)
        u, v = _axes(normal)
        # vbsp reads a side's three points clockwise as seen from outside the brush, the
        # reverse of the counter-clockwise winding that gives `normal`. Written the other
        # way round, every plane faces into its brush and vbsp hangs on the inside-out solids.
        plane = [Vec(*p) for p in reversed(wound[:3])]
        side = Side(vmf, plane, mat=_texture(kind, wound, normal, air), uaxis=u, vaxis=v)
        solid.sides.append(side)
    return solid


def _bounds(lo: Point, hi: Point) -> dict[str, list[int]]:
    return {"maxs": list(hi), "mins": list(lo)}


def _element_boxes(spec: Spec, layout: Layout) -> dict[str, dict[str, list[int]]]:
    boxes = {area.id: _bounds(area.min, area.box.max) for area in layout.areas}
    boxes.update({hole.opening_id: _bounds(hole.lo, hole.hi) for hole in layout.holes})
    boxes.update({wedge.spec_id: _bounds(wedge.lo, wedge.hi) for wedge in layout.wedges})
    boxes.update({cover.id: _bounds(cover.min, cover.box.max) for cover in spec.cover})
    boxes[HULL_ID] = _bounds(*layout.hull)
    return boxes


_WORLD_SOLID = re.compile(
    r'(?m)^\tsolid\n\t\{\n\t\t"id" "(\d+)"\n(?:.*\n)*?\t\teditor\n\t\t\{\n\t\t\t"color" "[^"]*"\n'
)


def _add_visgroups(text: str, groups: dict[int, int]) -> str:
    """Writes each world brush's visgroup, which srctools leaves out of world brushes."""

    def add(match: re.Match[str]) -> str:
        if int(match.group(1)) not in groups:
            return match.group(0)
        return f'{match.group(0)}\t\t\t"visgroupid" "{groups[int(match.group(1))]}"\n'

    return _WORLD_SOLID.sub(add, text)


def build_map(spec: Spec, layout: Layout | None = None) -> BuiltMap:
    """The VMF text and the spec-ID map for a spec that passed the linter.

    `layout` replaces the spec's own layout; tests use it to write maps with planted faults.
    """
    source = spec
    spec = grounded(spec)
    layout = layout or make_layout(spec)
    air = _Air(layout)
    vmf = VMF()
    vmf.spawn["skyname"] = DEFAULT_SKY
    elements = _element_boxes(spec, layout)
    groups = {spec_id: vmf.create_visgroup(spec_id).id for spec_id in sorted(elements)}
    solids: list[tuple[int, str]] = []
    for slab in layout.slabs:
        solid = _solid(vmf, _box_faces(slab.lo, slab.hi), slab.kind, air)
        vmf.add_brush(solid)
        solids.append((solid.id, slab.spec_id))
    for wedge in layout.wedges:
        solid = _solid(vmf, _wedge_faces(wedge), "solid", air)
        vmf.add_brush(solid)
        solids.append((solid.id, wedge.spec_id))
    add_entities(vmf, spec, lambda lo, hi: _solid(vmf, _box_faces(lo, hi), TRIGGER_KIND, air))
    entities = [{"id": ent.id, "spec_id": ent["mapgen_id"]} for ent in vmf.entities]
    document = {
        "elements": elements,
        "entities": sorted(entities, key=lambda entry: int(str(entry["id"]))),
        "map": f"mg_{spec.map.name}_coop",
        "schema": {"name": "spec-ids", "version": IDS_SCHEMA_VERSION},
        "schema_version": IDS_SCHEMA_VERSION,
        "solids": [{"id": ident, "spec_id": spec_id} for ident, spec_id in sorted(solids)],
    }
    text = vmf.export(inc_version=False)
    assert text is not None
    text = _add_visgroups(text, {ident: groups[spec_id] for ident, spec_id in solids})
    return BuiltMap(
        f"mg_{spec.map.name}_coop",
        text,
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        build_script(spec),
        source,
        overview_files(layout, f"mg_{spec.map.name}_coop"),
    )
