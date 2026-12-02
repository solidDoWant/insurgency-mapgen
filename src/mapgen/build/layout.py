"""Turns a spec into solid pieces: axis-aligned slabs and ramp wedges, each tagged with a spec ID.

Areas are inner boxes. Walls, floors and ceilings are 16-unit slabs outside them. Slabs are
cut around openings, and a slab that two areas share is kept once, under the area whose ID
sorts first. Pieces never overlap, so the brush list is the same however the areas touch.
"""

from dataclasses import dataclass

from mapgen.spec.lint import WALL, shared_wall
from mapgen.spec.model import Area, Opening, Ramp, Spec

Point = tuple[int, int, int]
HULL_MARGIN = 64
SKY_KIND = "sky"
HULL_KIND = "hull"
HULL_ID = "map"


@dataclass(frozen=True)
class Slab:
    """An axis-aligned solid box from `lo` to `hi`."""

    lo: Point
    hi: Point
    spec_id: str
    kind: str = "solid"

    def cut(self, lo: Point, hi: Point, axes: tuple[int, ...], opening_id: str | None) -> list["Slab"]:
        """The pieces left after removing the box lo..hi. Pieces cut along z belong to the opening."""
        if not all(self.lo[i] < hi[i] and lo[i] < self.hi[i] for i in range(3)):
            return [self]
        pieces: list[Slab] = []
        rest_lo, rest_hi = list(self.lo), list(self.hi)
        for axis in axes:
            owner = opening_id if axis == 2 and opening_id is not None else self.spec_id
            if rest_lo[axis] < lo[axis]:
                pieces.append(self._piece(rest_lo, rest_hi, axis, (rest_lo[axis], lo[axis]), owner))
            if hi[axis] < rest_hi[axis]:
                pieces.append(self._piece(rest_lo, rest_hi, axis, (hi[axis], rest_hi[axis]), owner))
            rest_lo[axis] = max(rest_lo[axis], lo[axis])
            rest_hi[axis] = min(rest_hi[axis], hi[axis])
        return pieces

    def _piece(self, rest_lo: list[int], rest_hi: list[int], axis: int, span: tuple[int, int], owner: str) -> "Slab":
        new_lo, new_hi = list(rest_lo), list(rest_hi)
        new_lo[axis], new_hi[axis] = span
        return Slab((new_lo[0], new_lo[1], new_lo[2]), (new_hi[0], new_hi[1], new_hi[2]), owner, self.kind)


@dataclass(frozen=True)
class Wedge:
    """A ramp: a prism whose cross section is a right triangle, rising toward `high_side` on `axis`."""

    lo: Point
    hi: Point
    axis: int
    high_side: int
    spec_id: str


@dataclass(frozen=True)
class Hole:
    """The space an opening leaves in its wall."""

    opening_id: str
    lo: Point
    hi: Point
    along: int


@dataclass(frozen=True)
class Layout:
    slabs: tuple[Slab, ...]
    wedges: tuple[Wedge, ...]
    holes: tuple[Hole, ...]
    areas: tuple[Area, ...]
    hull: tuple[Point, Point]


def _wall_slabs(area: Area, sky_height: int) -> list[Slab]:
    lo, hi = area.min, (area.min[0] + area.size[0], area.min[1] + area.size[1], area.min[2] + area.size[2])
    room = area.kind == "room"
    top = hi[2] if room else sky_height
    i = area.id
    slabs = [
        Slab((lo[0] - WALL, lo[1] - WALL, lo[2] - WALL), (hi[0] + WALL, hi[1] + WALL, lo[2]), i),
        Slab((lo[0] - WALL, lo[1] - WALL, lo[2]), (hi[0] + WALL, lo[1], top), i),
        Slab((lo[0] - WALL, hi[1], lo[2]), (hi[0] + WALL, hi[1] + WALL, top), i),
        Slab((lo[0] - WALL, lo[1], lo[2]), (lo[0], hi[1], top), i),
        Slab((hi[0], lo[1], lo[2]), (hi[0] + WALL, hi[1], top), i),
    ]
    if room:
        slabs.append(Slab((lo[0] - WALL, lo[1] - WALL, hi[2]), (hi[0] + WALL, hi[1] + WALL, hi[2] + WALL), i))
    else:
        slabs.append(
            Slab((lo[0] - WALL, lo[1] - WALL, sky_height), (hi[0] + WALL, hi[1] + WALL, sky_height + WALL), i, SKY_KIND)
        )
    return slabs


def _hole(opening: Opening, first: Area, second: Area) -> Hole:
    wall = shared_wall(first.box, second.box)
    if wall is None:
        raise ValueError(f"the areas of opening {opening.id} share no wall")
    low, high = [0, 0, 0], [0, 0, 0]
    n = wall.normal
    ends = sorted((first.min[n], first.box.max[n], second.min[n], second.box.max[n]))
    low[n], high[n] = ends[1], ends[2]
    low[wall.along] = wall.start + opening.offset
    high[wall.along] = low[wall.along] + opening.width
    bottom = max(first.min[2], second.min[2]) + (opening.sill or 0)
    low[2], high[2] = bottom, bottom + opening.height
    return Hole(opening.id, (low[0], low[1], low[2]), (high[0], high[1], high[2]), wall.along)


def _wedge(ramp: Ramp, hole: Hole, first: Area, second: Area) -> Wedge:
    lower, upper = sorted((first, second), key=lambda area: area.min[2])
    n = 1 - hole.along
    toward_high = upper.min[n] > lower.box.max[n]
    low, high = list(hole.lo), list(hole.hi)
    low[2], high[2] = lower.min[2], upper.min[2]
    if toward_high:
        low[n], high[n] = lower.box.max[n] - ramp.run, lower.box.max[n]
    else:
        low[n], high[n] = lower.min[n], lower.min[n] + ramp.run
    return Wedge((low[0], low[1], low[2]), (high[0], high[1], high[2]), n, 1 if toward_high else -1, ramp.id)


def _carve(slab: Slab, holes: tuple[Hole, ...]) -> list[Slab]:
    pieces = [slab]
    for hole in holes:
        axes = (hole.along, 2, 1 - hole.along)
        pieces = [rest for piece in pieces for rest in piece.cut(hole.lo, hole.hi, axes, hole.opening_id)]
    return pieces


def _hull(slabs: list[Slab]) -> tuple[Point, Point, list[Slab]]:
    lo = [min(s.lo[i] for s in slabs) - HULL_MARGIN for i in range(3)]
    hi = [max(s.hi[i] for s in slabs) + HULL_MARGIN for i in range(3)]
    t = WALL
    o_lo = [lo[i] - t for i in range(3)]
    o_hi = [hi[i] + t for i in range(3)]
    parts = [
        (o_lo, [o_hi[0], o_hi[1], lo[2]]),
        ([o_lo[0], o_lo[1], hi[2]], o_hi),
        ([o_lo[0], o_lo[1], lo[2]], [o_hi[0], lo[1], hi[2]]),
        ([o_lo[0], hi[1], lo[2]], [o_hi[0], o_hi[1], hi[2]]),
        ([o_lo[0], lo[1], lo[2]], [lo[0], hi[1], hi[2]]),
        ([hi[0], lo[1], lo[2]], [o_hi[0], hi[1], hi[2]]),
    ]
    hull = [Slab((a[0], a[1], a[2]), (b[0], b[1], b[2]), HULL_ID, HULL_KIND) for a, b in parts]
    return (o_lo[0], o_lo[1], o_lo[2]), (o_hi[0], o_hi[1], o_hi[2]), hull


def floor_under(spec: Spec, x: float, y: float, z: float) -> int | None:
    """The floor z of the area that holds the point's column, or `None` outside every area."""
    for area in sorted(spec.areas, key=lambda area: area.id):
        top = area.min[2] + area.size[2]
        if all(area.min[i] <= v < area.min[i] + area.size[i] for i, v in ((0, x), (1, y))) and area.min[2] <= z <= top:
            return area.min[2]
    return None


def grounded(spec: Spec) -> Spec:
    """The spec with every cover block and cache set down on the floor of its area.

    The solvers give cover and cache heights that need not match the floor, and a block or
    cache above the floor hangs in the air. Sizes and horizontal positions stay as they are.
    """
    areas = {area.id: area for area in spec.areas}
    cover = tuple(
        c.model_copy(update={"min": (c.min[0], c.min[1], areas[c.area].min[2])}) if c.area in areas else c
        for c in spec.cover
    )
    stages = []
    for stage in spec.stages:
        goal = stage.objective
        floor = None
        if goal is not None and goal.kind == "cache" and goal.position is not None:
            floor = floor_under(spec, *goal.position)
        if goal is not None and goal.position is not None and floor is not None:
            goal = goal.model_copy(update={"position": (goal.position[0], goal.position[1], floor)})
            stages.append(stage.model_copy(update={"objective": goal}))
        else:
            stages.append(stage)
    return spec.model_copy(update={"cover": cover, "stages": tuple(stages)})


def make_layout(spec: Spec) -> Layout:
    """Every solid piece of the map, in a fixed order."""
    spec = grounded(spec)
    areas = tuple(sorted(spec.areas, key=lambda area: area.id))
    by_id = {area.id: area for area in areas}
    holes = tuple(
        _hole(opening, by_id[opening.between[0]], by_id[opening.between[1]])
        for opening in sorted(spec.openings, key=lambda opening: opening.id)
    )
    candidates = [
        piece for area in areas for slab in _wall_slabs(area, spec.map.sky_height) for piece in _carve(slab, holes)
    ]
    placed: list[Slab] = []
    for candidate in candidates:
        pieces = [candidate]
        for earlier in placed:
            pieces = [rest for piece in pieces for rest in piece.cut(earlier.lo, earlier.hi, (0, 1, 2), None)]
        placed.extend(pieces)
    hull_lo, hull_hi, hull = _hull(placed)
    cover = [Slab(c.min, c.box.max, c.id) for c in sorted(spec.cover, key=lambda c: c.id)]
    hole_by_id = {hole.opening_id: hole for hole in holes}
    opening_by_id = {opening.id: opening for opening in spec.openings}
    wedges = []
    for ramp in sorted(spec.ramps, key=lambda ramp: ramp.id):
        between = opening_by_id[ramp.opening].between
        wedges.append(_wedge(ramp, hole_by_id[ramp.opening], by_id[between[0]], by_id[between[1]]))
    return Layout(tuple(placed + hull + cover), tuple(wedges), holes, areas, (hull_lo, hull_hi))
