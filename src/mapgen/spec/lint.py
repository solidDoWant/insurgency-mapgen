"""The spec linter: checks a spec before any geometry exists.

Areas are inner boxes. Walls, floors and ceilings are 16-unit slabs outside them, so two
areas share a wall when their inner boxes are exactly one wall apart on x or y and overlap
on the other two axes.
"""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from mapgen.spec.model import GRID, Area, Box, Finding, Opening, Spec, Stage, Vec, parse_spec

WALL = 16
MIN_DOOR_WIDTH = 48
MIN_DOOR_HEIGHT = 96
MIN_WINDOW_HEIGHT = 48
MIN_ROOM_HEIGHT = 96
MIN_CAPTURE_SIZE = 128
# Longest half-side of a written capture zone. The official maps' capture zones measure 280 to 1140
# units on a side, most of them 500 to 800, so a written zone is at most 768 across.
MAX_CAPTURE_HALF = 384
# Height above the floor of the point the objective check tests against a capture zone's brush.
CAPTURE_REACH = 36
# A capture zone's edge sits this far inside the wall it faces.
CAPTURE_INSET = 8
# In a yard an edge may sit this far from the wall or cover face that bounds the zone.
YARD_FLUSH_LIMIT = 64
# Spawn points sit 64 units apart: the player hull (32 wide) plus a margin. Closer points let bots
# that spawn on taken points overlap and stay stuck.
SPAWN_SPACING = 64
# A point keeps one hull width from walls, ceiling, cover and the zone's edge: the nav generator
# makes no area closer to a wall than that, and a point on no area fails the build.
SPAWN_CLEARANCE = 16
SPAWN_ANCHOR = 2 * 16
# Limits from the official maps' spawn points: the lowest longest side of the box around a team's
# points was 164 (attackers) and 424 (defenders); the lowest count of ways out of a spawn was 1,
# the tenth percentile 3.
MIN_SPAWN_SPREAD = {"attackers": 160, "defenders": 420}
MIN_SPAWN_EXITS = 2
HULL_HALF_WIDTH = 16
HULL_HEIGHT = 72
HULL_LIFT = 1
# A gap beside cover must be shut (0) or at least the hull's width plus a margin; anything between is a near miss.
GAP_MARGIN = 8
MIN_WALKABLE_GAP = 2 * HULL_HALF_WIDTH + GAP_MARGIN
APPROACH_DEPTH = 64
SKY_MARGIN = 16
# The engine's map coordinates run from -16384 to 16384, so no element reaches further than that.
# Checking this first keeps every per-cell loop below bounded whatever a spec says.
MAX_COORD = 16384


@dataclass(frozen=True)
class Wall:
    """The shared section of the wall between two areas."""

    normal: int
    along: int
    start: int
    length: int
    z_low: int
    z_high: int


def _gap(a: Box, b: Box, axis: int) -> int:
    """Distance between two boxes on one axis; negative when they overlap on it."""
    return max(b.min[axis] - a.max[axis], a.min[axis] - b.max[axis])


def _intersects(a: Box, b: Box) -> bool:
    return all(_gap(a, b, axis) < 0 for axis in range(3))


def _inside(inner: Box, outer: Box) -> bool:
    return all(outer.min[i] <= inner.min[i] and inner.max[i] <= outer.max[i] for i in range(3))


def _point_inside(point: Vec, box: Box) -> bool:
    return all(box.min[i] <= point[i] <= box.max[i] for i in range(3))


def _box(low: tuple[int, int, int], high: tuple[int, int, int]) -> Box:
    return Box(min=low, size=(high[0] - low[0], high[1] - low[1], high[2] - low[2]))


def shared_wall(a: Box, b: Box) -> Wall | None:
    """The wall two areas share, or None when they share none."""
    for normal, along in ((0, 1), (1, 0)):
        if _gap(a, b, normal) == WALL and _gap(a, b, along) < 0 and _gap(a, b, 2) < 0:
            start = max(a.min[along], b.min[along])
            end = min(a.max[along], b.max[along])
            return Wall(normal, along, start, end - start, max(a.min[2], b.min[2]), min(a.max[2], b.max[2]))
    return None


def _find(findings: list[Finding], code: str, ids: tuple[str, ...], message: str) -> None:
    findings.append(Finding(code, ids, message))


def _grid_values(spec: Spec) -> Iterator[tuple[tuple[str, ...], str, int]]:
    yield ("map",), "sky_height", spec.map.sky_height
    for area in spec.areas:
        yield from (((area.id,), "min", n) for n in area.min)
        yield from (((area.id,), "size", n) for n in area.size)
    for opening in spec.openings:
        for label in ("offset", "width", "height", "sill"):
            value = getattr(opening, label)
            if value is not None:
                yield (opening.id,), label, value
    for ramp in spec.ramps:
        yield (ramp.id,), "run", ramp.run
    for cover in spec.cover:
        yield from (((cover.id,), "min", n) for n in cover.min)
        yield from (((cover.id,), "size", n) for n in cover.size)
    for stage in spec.stages:
        for label, box in _stage_boxes(stage):
            values: tuple[int, ...] = (*box.min, *box.size)
            if label == "objective zone":
                # A capture zone sits `CAPTURE_INSET` inside its walls, so only its height is on the grid.
                values = (box.min[2], box.size[2])
            yield from (((stage.id,), label, n) for n in values)
        if stage.objective is not None and stage.objective.position is not None:
            yield from (((stage.id,), "position", n) for n in stage.objective.position)


def _stage_boxes(stage: Stage) -> Iterator[tuple[str, Box]]:
    if stage.objective is not None and stage.objective.zone is not None:
        yield "objective zone", stage.objective.zone
    for label, spawn in (("attackers zone", stage.attackers), ("defenders zone", stage.defenders)):
        if spawn is not None:
            yield label, spawn.zone
    for block in stage.block_zones:
        yield "block zone", block


def _check_extent(spec: Spec, findings: list[Finding]) -> None:
    """Flag every element whose box or value lies outside the engine's coordinate range."""
    boxes: list[tuple[tuple[str, ...], str, Box]] = []
    boxes.extend(((a.id,), "area", a.box) for a in spec.areas)
    boxes.extend(((c.id,), "cover", c.box) for c in spec.cover)
    boxes.extend(((stage.id,), label, box) for stage in spec.stages for label, box in _stage_boxes(stage))
    for ids, label, box in boxes:
        if any(abs(n) > MAX_COORD for n in (*box.min, *box.max)):
            _find(findings, "out-of-range", ids, f"{ids[0]}: {label} reaches beyond {MAX_COORD} units from the origin")
    for ids, label, value in _grid_values(spec):
        if abs(value) > MAX_COORD:
            _find(findings, "out-of-range", ids, f"{ids[0]}: {label} value {value} is beyond {MAX_COORD}")


def _check_grid(spec: Spec, findings: list[Finding]) -> None:
    for ids, label, value in _grid_values(spec):
        if value % GRID:
            _find(findings, "off-grid", ids, f"{ids[0]}: {label} value {value} is not a multiple of {GRID}")
    sized = [((a.id,), a.box) for a in spec.areas] + [((c.id,), c.box) for c in spec.cover]
    sized += [((stage.id,), box) for stage in spec.stages for _, box in _stage_boxes(stage)]
    for ids, box in sized:
        if any(n <= 0 for n in box.size):
            _find(findings, "bad-size", ids, f"{ids[0]}: every size must be positive")


def _check_areas(spec: Spec, findings: list[Finding]) -> None:
    ordered = sorted(spec.areas, key=lambda area: area.id)
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            gaps = [_gap(first.box, second.box, axis) for axis in range(3)]
            ids = (first.id, second.id)
            if all(gap < 0 for gap in gaps):
                _find(findings, "overlapping-areas", ids, f"areas {first.id} and {second.id} overlap")
            elif all(gap < WALL for gap in gaps):
                _find(findings, "areas-too-close", ids, f"areas {first.id} and {second.id} are closer than {WALL}")
    if spec.areas:
        top = max(area.box.max[2] for area in spec.areas)
        if spec.map.sky_height < top + SKY_MARGIN:
            _find(findings, "sky-too-low", ("map",), f"sky_height {spec.map.sky_height} is under {top + SKY_MARGIN}")
    for area in spec.areas:
        if area.kind == "room" and area.size[2] < MIN_ROOM_HEIGHT:
            _find(
                findings, "room-too-low", (area.id,), f"room {area.id} is {area.size[2]} high, under {MIN_ROOM_HEIGHT}"
            )


@dataclass(frozen=True)
class _Placed:
    """An opening whose two areas exist and share a wall."""

    opening: Opening
    areas: tuple[Area, Area]
    wall: Wall
    bottom: int
    rise: int

    @property
    def top(self) -> int:
        return self.bottom + (self.opening.sill or 0) + self.opening.height


def _place_openings(spec: Spec, findings: list[Finding]) -> dict[str, _Placed]:
    areas = {area.id: area for area in spec.areas}
    placed = {}
    for opening in spec.openings:
        missing = [name for name in opening.between if name not in areas]
        ids = (opening.id, *opening.between)
        if missing:
            _find(
                findings, "unknown-reference", (opening.id, *missing), f"{opening.id} names unknown area {missing[0]}"
            )
            continue
        first, second = (areas[name] for name in opening.between)
        wall = shared_wall(first.box, second.box)
        if wall is None:
            _find(findings, "opening-not-on-shared-wall", ids, f"the areas of opening {opening.id} share no wall")
            continue
        bottom = max(first.min[2], second.min[2])
        placed[opening.id] = _Placed(opening, (first, second), wall, bottom, abs(first.min[2] - second.min[2]))
    return placed


def _check_opening_sizes(spec: Spec, findings: list[Finding]) -> None:
    for opening in spec.openings:
        if opening.kind == "door" and (opening.width < MIN_DOOR_WIDTH or opening.height < MIN_DOOR_HEIGHT):
            _find(
                findings,
                "door-too-small",
                (opening.id,),
                f"door {opening.id} ({opening.width} x {opening.height}) is too small",
            )
        if opening.kind == "window" and opening.height < MIN_WINDOW_HEIGHT:
            _find(findings, "window-too-small", (opening.id,), f"window {opening.id} is under {MIN_WINDOW_HEIGHT} high")
        if opening.kind == "window" and opening.sill is None:
            _find(findings, "window-without-sill", (opening.id,), f"window {opening.id} has no sill")


def _check_openings(spec: Spec, placed: dict[str, _Placed], findings: list[Finding]) -> None:
    ramped = {ramp.opening for ramp in spec.ramps}
    _check_opening_sizes(spec, findings)
    for item in placed.values():
        opening, wall = item.opening, item.wall
        ids = (opening.id, *opening.between)
        if opening.offset < 0 or opening.width <= 0 or opening.offset + opening.width > wall.length:
            _find(
                findings,
                "opening-outside-shared-section",
                ids,
                f"opening {opening.id} leaves the {wall.length}-wide shared wall",
            )
        if item.top > wall.z_high:
            _find(
                findings,
                "opening-too-tall",
                ids,
                f"opening {opening.id} reaches {item.top}, above the wall top {wall.z_high}",
            )
        if item.rise and opening.id not in ramped:
            _find(
                findings,
                "opening-needs-ramp",
                ids,
                f"opening {opening.id} joins different floor heights without a ramp",
            )
    by_wall: dict[tuple[str, ...], list[_Placed]] = defaultdict(list)
    for item in placed.values():
        by_wall[tuple(sorted(item.opening.between))].append(item)
    for items in by_wall.values():
        items.sort(key=lambda item: item.opening.id)
        for index, first in enumerate(items):
            for second in items[index + 1 :]:
                a, b = first.opening, second.opening
                across = a.offset < b.offset + b.width and b.offset < a.offset + a.width
                if across and first.top > second.bottom + (b.sill or 0) and second.top > first.bottom + (a.sill or 0):
                    _find(findings, "openings-overlap", (a.id, b.id), f"openings {a.id} and {b.id} overlap on one wall")


def _faces_up(placed: _Placed, area: Area) -> bool:
    """Whether the shared wall is on the high side of the area on the wall's normal axis."""
    other = next(item for item in placed.areas if item.id != area.id)
    return other.min[placed.wall.normal] - area.box.max[placed.wall.normal] == WALL


def _against_wall(placed: _Placed, area: Area, depth: int, z: tuple[int, int]) -> Box:
    """The box in an area in front of an opening: as wide as the opening, `depth` deep from the wall."""
    wall, opening = placed.wall, placed.opening
    low = [area.min[0], area.min[1], z[0]]
    high = [area.box.max[0], area.box.max[1], z[1]]
    low[wall.along] = wall.start + opening.offset
    high[wall.along] = wall.start + opening.offset + opening.width
    if _faces_up(placed, area):
        low[wall.normal] = area.box.max[wall.normal] - depth
    else:
        high[wall.normal] = area.min[wall.normal] + depth
    return _box((low[0], low[1], low[2]), (high[0], high[1], high[2]))


def _check_ramps(spec: Spec, placed: dict[str, _Placed], findings: list[Finding]) -> list[tuple[str, Box]]:
    """Ramp findings; returns each valid ramp's wedge bounding box."""
    areas = {area.id: area for area in spec.areas}
    wedges = []
    for ramp in spec.ramps:
        item = placed.get(ramp.opening)
        if item is None:
            if ramp.opening not in {opening.id for opening in spec.openings}:
                _find(
                    findings,
                    "unknown-reference",
                    (ramp.id, ramp.opening),
                    f"ramp {ramp.id} names unknown opening {ramp.opening}",
                )
            continue
        ids = (ramp.id, *item.opening.between)
        lower = min((areas[name] for name in item.opening.between), key=lambda area: area.min[2])
        depth = lower.size[item.wall.normal]
        if item.rise == 0:
            _find(findings, "ramp-without-height-change", ids, f"ramp {ramp.id} joins areas with the same floor height")
        elif ramp.run < item.rise:
            _find(findings, "ramp-too-steep", ids, f"ramp {ramp.id} rises {item.rise} over a run of {ramp.run}")
        elif ramp.run > depth:
            _find(
                findings, "ramp-too-long", ids, f"ramp {ramp.id} runs {ramp.run}, deeper than area {lower.id} ({depth})"
            )
        else:
            wedges.append((ramp.id, _against_wall(item, lower, ramp.run, (lower.min[2], lower.min[2] + item.rise))))
    return wedges


def _approaches(placed: dict[str, _Placed]) -> list[tuple[str, Box]]:
    """The 64-unit approach in front of each opening, on both sides."""
    return [
        (item.opening.id, _against_wall(item, area, APPROACH_DEPTH, (area.min[2], area.box.max[2])))
        for item in placed.values()
        for area in item.areas
    ]


def near_miss_axis(a: Box, b: Box) -> int | None:
    """The horizontal axis along which two boxes face each other across a near-miss gap, else None.

    The boxes face each other when they overlap on the other horizontal axis and on height, and the
    space between them is open but narrower than `MIN_WALKABLE_GAP`.
    """
    if _gap(a, b, 2) >= 0:
        return None
    for axis in (0, 1):
        if 0 < _gap(a, b, axis) < MIN_WALKABLE_GAP and _gap(a, b, 1 - axis) < 0:
            return axis
    return None


def _wall_near_miss(cover: Box, area: Box) -> bool:
    """Whether cover sits an open but too narrow distance from the inside of an area's wall."""
    return any(
        0 < gap < MIN_WALKABLE_GAP
        for axis in (0, 1)
        for gap in (cover.min[axis] - area.min[axis], area.max[axis] - cover.max[axis])
    )


def _clearing_move(cover: Box, blocked: Box, area: Box | None) -> str:
    """The shortest horizontal move that frees the cover from the blocked box, as text.

    Moves that keep the cover inside its area win over shorter ones that leave it; ties go to the
    x axis and then the negative direction, so the text is stable.
    """
    options = []
    for axis, name in ((0, "x"), (1, "y")):
        for sign in (-1, 1):
            distance = cover.max[axis] - blocked.min[axis] if sign < 0 else blocked.max[axis] - cover.min[axis]
            shift = sign * distance
            x, y, z = cover.min
            origin = (x + shift, y, z) if axis == 0 else (x, y + shift, z)
            inside = area is None or _inside(Box(min=origin, size=cover.size), area)
            options.append((not inside, distance, axis, sign, name))
    _, distance, _, sign, name = min(options)
    return f"move it {distance} units toward {'-' if sign < 0 else '+'}{name}"


def _check_cover(spec: Spec, keep_clear: list[tuple[str, Box]], findings: list[Finding]) -> None:
    areas = {area.id: area for area in spec.areas}
    ramp_ids = {ramp.id for ramp in spec.ramps}
    ordered = sorted(spec.cover, key=lambda cover: cover.id)
    for index, cover in enumerate(ordered):
        area = areas.get(cover.area)
        if area is None:
            _find(
                findings,
                "unknown-reference",
                (cover.id, cover.area),
                f"cover {cover.id} names unknown area {cover.area}",
            )
        elif not _inside(cover.box, area.box):
            _find(
                findings,
                "cover-outside-area",
                (cover.id, cover.area),
                f"cover {cover.id} is not inside area {cover.area}",
            )
        if area is not None and _inside(cover.box, area.box) and _wall_near_miss(cover.box, area.box):
            _find(
                findings,
                "cover-near-miss-gap",
                (cover.id, cover.area),
                f"cover {cover.id} leaves an open gap to the wall of {cover.area} narrower than {MIN_WALKABLE_GAP}",
            )
        for other in ordered[index + 1 :]:
            if near_miss_axis(cover.box, other.box) is not None:
                _find(
                    findings,
                    "cover-near-miss-gap",
                    (cover.id, other.id),
                    f"cover {cover.id} and {other.id} leave a gap that is open but narrower than {MIN_WALKABLE_GAP}",
                )
            if _intersects(cover.box, other.box):
                _find(
                    findings,
                    "cover-overlaps-cover",
                    (cover.id, other.id),
                    f"cover {cover.id} overlaps cover {other.id}",
                )
        for ident, box in keep_clear:
            if _intersects(cover.box, box):
                kind = "ramp" if ident in ramp_ids else "opening"
                move = _clearing_move(cover.box, box, area.box if area is not None else None)
                _find(
                    findings,
                    "cover-blocks-path",
                    (cover.id, ident),
                    f"cover {cover.id} blocks {kind} {ident}; {move} to clear it",
                )


def _check_targets(spec: Spec, findings: list[Finding]) -> None:
    for target in spec.targets:
        if target.stage is not None and not 0 <= target.stage < len(spec.stages):
            _find(findings, "unknown-reference", (target.metric,), f"target {target.metric} names stage {target.stage}")
        if target.min > target.max:
            _find(findings, "bad-target-range", (target.metric,), f"target {target.metric} has min above max")


def clear_spawn_cells(zone: Box, area: Area, cover: list[Box]) -> list[tuple[int, int]]:
    """The grid cells, in fill order, that keep the player hull clear of the area's walls, ceiling, cover and ramps."""
    floor = area.min[2] + HULL_LIFT
    clear = SPAWN_CLEARANCE
    if floor + HULL_HEIGHT + clear > area.box.max[2]:
        return []
    xs = np.arange(zone.min[0] + SPAWN_ANCHOR, zone.max[0] - SPAWN_ANCHOR + 1, SPAWN_SPACING, dtype=np.int64)
    ys = np.arange(zone.min[1] + SPAWN_ANCHOR, zone.max[1] - SPAWN_ANCHOR + 1, SPAWN_SPACING, dtype=np.int64)
    if len(xs) == 0 or len(ys) == 0:
        return []
    # Fill order: x first, then y.
    xy = np.stack([np.tile(xs, len(ys)), np.repeat(ys, len(xs))], axis=1)
    cells = len(xy)
    margin = HULL_HALF_WIDTH + clear
    keep = np.ones(cells, dtype=bool)
    for axis in range(2):
        keep &= (xy[:, axis] - margin >= area.min[axis]) & (xy[:, axis] + margin <= area.box.max[axis])
    z_low, z_high = floor, floor + HULL_HEIGHT + clear
    for box in cover:
        if box.min[2] < z_high and z_low < box.max[2]:
            hit = np.ones(cells, dtype=bool)
            for axis in range(2):
                hit &= (xy[:, axis] - margin < box.max[axis]) & (box.min[axis] < xy[:, axis] + margin)
            keep &= ~hit
    return list(zip(xy[keep, 0].tolist(), xy[keep, 1].tolist(), strict=True))


def ramp_boxes(spec: Spec) -> dict[str, list[Box]]:
    """The bounding box of each ramp wedge, by the ID of the area it stands in (the lower of the two it joins)."""
    areas = {area.id: area for area in spec.areas}
    openings = {opening.id: opening for opening in spec.openings}
    found: dict[str, list[Box]] = defaultdict(list)
    for ramp in sorted(spec.ramps, key=lambda ramp: ramp.id):
        opening = openings.get(ramp.opening)
        if opening is None or any(name not in areas for name in opening.between):
            continue
        first, second = (areas[name] for name in opening.between)
        wall = shared_wall(first.box, second.box)
        if wall is None:
            continue
        lower, upper = sorted((first, second), key=lambda area: area.min[2])
        n = wall.normal
        low, high = [0, 0, lower.min[2]], [0, 0, upper.min[2]]
        low[wall.along] = wall.start + opening.offset
        high[wall.along] = low[wall.along] + opening.width
        if upper.min[n] > lower.box.max[n]:
            low[n], high[n] = lower.box.max[n] - ramp.run, lower.box.max[n]
        else:
            low[n], high[n] = lower.min[n], lower.min[n] + ramp.run
        size = (high[0] - low[0], high[1] - low[1], high[2] - low[2])
        found[lower.id].append(Box(min=(low[0], low[1], low[2]), size=size))
    return dict(found)


def spawn_cells(zone: Box, area: Area, cover: list[Box], count: int) -> list[tuple[int, int]]:
    """The cells a spawn's `count` points stand on: spaced evenly through the clear cells, first to last.

    Taking the first cells in fill order would pack every point into one corner of the zone.
    """
    clear = clear_spawn_cells(zone, area, cover)
    if count >= len(clear):
        return clear
    if count <= 1:
        return clear[:count]
    return [clear[round(i * (len(clear) - 1) / (count - 1))] for i in range(count)]


def written_spawn_zone(zone: Box, area: Area, cells: list[tuple[int, int]]) -> Box:
    """The spawn zone as written to the map: the spec's zone grown to hold every spawn point.

    Points stand on the area's floor, so a zone that starts above the floor would miss them. The
    zone also takes a margin around the outermost points; it never shrinks.
    """
    if not cells:
        return zone
    low = [
        min(zone.min[0], min(c[0] for c in cells) - SPAWN_ANCHOR),
        min(zone.min[1], min(c[1] for c in cells) - SPAWN_ANCHOR),
    ]
    high = [
        max(zone.max[0], max(c[0] for c in cells) + SPAWN_ANCHOR),
        max(zone.max[1], max(c[1] for c in cells) + SPAWN_ANCHOR),
    ]
    floor = area.min[2]
    low.append(min(zone.min[2], floor))
    high.append(max(zone.max[2], floor + 1))
    return Box(min=(low[0], low[1], low[2]), size=(high[0] - low[0], high[1] - low[1], high[2] - low[2]))


def spawn_spread(cells: list[tuple[int, int]]) -> int:
    """The longest side of the box around the spawn points."""
    if not cells:
        return 0
    xs, ys = [c[0] for c in cells], [c[1] for c in cells]
    return max(max(xs) - min(xs), max(ys) - min(ys))


def spawn_capacity(zone: Box, area: Area, cover: list[Box]) -> int:
    """How many grid cells keep the player hull clear of the area's walls, ceiling and cover."""
    return len(clear_spawn_cells(zone, area, cover))


def capture_zone_reaches_floor(zone: Box, area: Area) -> bool:
    """Whether the zone's brush spans the height 36 above the area's floor, where the nav is checked."""
    return zone.min[2] <= area.min[2] + CAPTURE_REACH <= zone.max[2]


def _capture_limits(zone: Box, area: Area, cover: list[Box], axis: int, inset: int) -> tuple[int, int]:
    """Where a capture zone stops growing along one axis: the nearest wall (inset) or cover face past each edge.

    Cover counts only when it overlaps the zone on the other horizontal axis and in height, and lies
    wholly past the zone's edge, so cover standing inside the zone does not stop it.
    """
    other = 1 - axis
    low, high = area.min[axis] + inset, area.box.max[axis] - inset
    for box in cover:
        if not (box.min[other] < zone.max[other] and zone.min[other] < box.max[other]):
            continue
        if not (box.min[2] < zone.max[2] and zone.min[2] < box.max[2]):
            continue
        if box.max[axis] <= zone.min[axis]:
            low = max(low, box.max[axis])
        if box.min[axis] >= zone.max[axis]:
            high = min(high, box.min[axis])
    return low, high


def capture_zone_fit(zone: Box, area: Area, cover: list[Box]) -> Box:
    """The capture zone as it is written: the spec's zone grown to the walls, inset, or to the cover around it.

    A room is filled to its walls. In a yard each edge grows until it meets a wall or a cover face,
    but no longer than twice `MAX_CAPTURE_HALF`; a longer free run is cut to that length, as near the zone's
    centre as the run allows. The zone never crosses a wall.
    If the walls and cover leave no room around the spec's centre, the spec's zone is kept. Height is the spec's.
    """
    low = list(zone.min)
    size = list(zone.size)
    for axis in (0, 1):
        # Only a yard stops at cover; a room fills to its walls, as the lint asks.
        stop_low, stop_high = _capture_limits(zone, area, cover if area.kind == "yard" else [], axis, CAPTURE_INSET)
        centre = zone.min[axis] + zone.size[axis] // 2
        if area.kind == "yard" and stop_high - stop_low > 2 * MAX_CAPTURE_HALF and stop_low < centre < stop_high:
            # Too long to fill: keep the longest allowed span, slid along the free run so
            # that a wall or cover face on one side does not shorten it.
            span = 2 * MAX_CAPTURE_HALF
            start = min(max(centre - MAX_CAPTURE_HALF, stop_low), stop_high - span)
            stop_low, stop_high = start, start + span
        if stop_low < centre < stop_high:
            low[axis], size[axis] = stop_low, stop_high - stop_low
    return Box(min=(low[0], low[1], low[2]), size=(size[0], size[1], size[2]))


def written_capture_zone(zone: Box, area: Area, cover: list[Box] | None = None) -> Box:
    """The capture zone as written to the map (see `capture_zone_fit`)."""
    return capture_zone_fit(zone, area, cover or [])


def _not_flush(zone: Box, area: Area, cover: list[Box]) -> list[str]:
    """The zone's edges that sit too far from the wall (a room) or the wall or cover face (a yard)."""
    names = (("west", "east"), ("south", "north"))
    found = []
    for axis in (0, 1):
        if area.kind == "room":
            gaps = (zone.min[axis] - area.min[axis], area.box.max[axis] - zone.max[axis])
            limit = CAPTURE_INSET + GRID
        else:
            if zone.size[axis] >= 2 * MAX_CAPTURE_HALF:
                continue
            low, high = _capture_limits(zone, area, cover, axis, 0)
            gaps = (zone.min[axis] - low, high - zone.max[axis])
            limit = YARD_FLUSH_LIMIT
        wall_gaps = (zone.min[axis] - area.min[axis], area.box.max[axis] - zone.max[axis])
        for side, gap in enumerate(gaps):
            if wall_gaps[side] < CAPTURE_INSET:
                found.append(
                    f"{names[axis][side]} edge is {wall_gaps[side]} units from its wall, under {CAPTURE_INSET}"
                )
            elif gap > limit:
                found.append(f"{names[axis][side]} edge is {gap} units from its wall")
    return found


def _objective_area(spec: Spec, stage: Stage, findings: list[Finding]) -> Area | None:
    """The area holding a stage's objective, with the size and placement findings."""
    objective = stage.objective
    ids = (stage.id,)
    if objective is None:
        _find(findings, "missing-objective", ids, f"stage {stage.id} has no objective")
        return None
    ordered = sorted(spec.areas, key=lambda area: area.id)
    if objective.kind == "capture" and objective.zone is not None:
        zone = objective.zone
        if zone.size[0] < MIN_CAPTURE_SIZE or zone.size[1] < MIN_CAPTURE_SIZE:
            _find(
                findings,
                "capture-zone-too-small",
                ids,
                f"capture zone of stage {stage.id} is {zone.size[0]} x {zone.size[1]}",
            )
        found = next((area for area in ordered if _inside(zone, area.box)), None)
        if found is None and any(_intersects(zone, area.box) for area in ordered):
            _find(
                findings,
                "capture-zone-crosses-wall",
                ids,
                f"capture zone of stage {stage.id} is not inside one area, so it crosses the wall of "
                + ", ".join(a.id for a in ordered if _intersects(zone, a.box)),
            )
        if found is not None:
            cover = [c.box for c in spec.cover if c.area == found.id]
            for edge in _not_flush(zone, found, cover):
                _find(
                    findings, "capture-zone-not-flush", ids, f"capture zone of stage {stage.id}: {edge} of {found.id}"
                )
        if found is not None and not capture_zone_reaches_floor(zone, found):
            _find(
                findings,
                "capture-zone-off-floor",
                ids,
                f"capture zone of stage {stage.id} does not cover {CAPTURE_REACH} units above the floor of {found.id}",
            )
    elif objective.kind == "cache" and objective.position is not None:
        position = objective.position
        found = next((area for area in ordered if _point_inside(position, area.box)), None)
    else:
        _find(findings, "missing-value", ids, f"stage {stage.id}: a capture needs a zone and a cache a position")
        return None
    if found is None:
        _find(findings, "objective-outside-area", ids, f"the objective of stage {stage.id} is not inside any area")
    return found


def objective_area(spec: Spec, stage: Stage) -> Area | None:
    """The area that holds a stage's objective, or `None` when it has none or sits outside every area."""
    return _objective_area(spec, stage, [])


def _exits(area: Area, placed: dict[str, _Placed], ramped: set[str]) -> int:
    """How many openings a player walks out of an area through: no windows, a ramp wherever floors differ."""
    return sum(
        1
        for item in placed.values()
        if area.id in item.opening.between
        and item.opening.kind != "window"
        and (item.rise == 0 or item.opening.id in ramped)
    )


def _few_exits_message(
    spec: Spec, area: Area, label: str, stage: str, *, graph: "nx.Graph[str]", exits: dict[str, int]
) -> str:
    """The few-exits finding as an action: the neighbours that share a wall with the area but are not joined to it."""
    options = sorted(
        other.id
        for other in spec.areas
        if other.id != area.id
        and not graph.has_edge(area.id, other.id)
        and shared_wall(area.box, other.box) is not None
    )
    text = (
        f"area {area.id}, where the {label} of stage {stage} spawn, has {exits[area.id]} ways out, "
        f"needs {MIN_SPAWN_EXITS}"
    )
    if not options:
        return f"{text}; no unconnected area shares a wall with it, so move the spawn to another area"
    if len(options) == 1:
        return f"{text}: give area {area.id} a second exit to {options[0]}"
    return f"{text}: give area {area.id} a second exit to {', '.join(options[:-1])} or {options[-1]}"


def _check_spawn(
    spec: Spec,
    stage: Stage,
    *,
    attackers: bool,
    goal: Area | None,
    graph: "nx.Graph[str]",
    exits: dict[str, int],
    findings: list[Finding],
) -> None:
    spawn = stage.attackers if attackers else stage.defenders
    label = "attackers" if attackers else "defenders"
    minimum = spec.map.min_spawn_points
    if spawn is None:
        _find(findings, "missing-spawn", (stage.id,), f"stage {stage.id} has no {label} spawn")
        return
    area = next((item for item in spec.areas if item.id == spawn.area), None)
    if area is None:
        _find(
            findings,
            "unknown-reference",
            (stage.id, spawn.area),
            f"stage {stage.id} {label} names unknown area {spawn.area}",
        )
        return
    ids = (stage.id, spawn.area)
    if not _inside(spawn.zone, area.box):
        _find(
            findings,
            "spawn-zone-outside-area",
            ids,
            f"{label} zone of stage {stage.id} is not inside area {spawn.area}",
        )
    cover = [cover.box for cover in spec.cover] + ramp_boxes(spec).get(area.id, [])
    written = written_spawn_zone(spawn.zone, area, spawn_cells(spawn.zone, area, cover, spawn.points))
    touched = sorted(
        item.id
        for item in spec.areas
        if all(item.min[i] < written.max[i] and written.min[i] < item.box.max[i] for i in range(3))
    )
    if len(touched) > 1 or (touched and touched[0] != spawn.area) or not _inside(written, area.box):
        _find(
            findings,
            "spawn-zone-crosses-areas",
            ids,
            f"{label} zone of stage {stage.id}, as written to the map, covers areas {', '.join(touched) or '-'}; "
            f"it must stay in area {spawn.area}",
        )
    if spawn.points < minimum:
        _find(
            findings,
            "too-few-spawn-points",
            (stage.id,),
            f"stage {stage.id} has {spawn.points} {label} points, needs {minimum}",
        )
    capacity = spawn_capacity(spawn.zone, area, cover)
    if spawn.points > capacity:
        _find(
            findings,
            "spawn-zone-too-small",
            ids,
            f"{label} zone of stage {stage.id} holds {capacity} points, needs {spawn.points}",
        )
    if spawn.points >= 2 and capacity >= spawn.points:
        spread = spawn_spread(spawn_cells(spawn.zone, area, cover, spawn.points))
        if spread < MIN_SPAWN_SPREAD[label]:
            _find(
                findings,
                "spawn-points-bunched",
                ids,
                f"{label} points of stage {stage.id} span {spread} units, the official maps span at least "
                f"{MIN_SPAWN_SPREAD[label]}",
            )
    if exits[area.id] < MIN_SPAWN_EXITS:
        _find(
            findings,
            "spawn-area-few-exits",
            ids,
            _few_exits_message(spec, area, label, stage.id, graph=graph, exits=exits),
        )
    if goal is not None and not nx.has_path(graph, area.id, goal.id):
        _find(
            findings,
            "unreachable-objective",
            (stage.id, spawn.area, goal.id),
            f"{label} of stage {stage.id} cannot reach area {goal.id}",
        )


# Most areas a walk from the objective's area to the defenders' area may cross. Defenders spawned
# further out never meet the attackers: a plan with defenders 4 to 7 areas from every objective
# played with no kill in any round.
MAX_DEFENDER_HOPS = 3


def attacker_route(stage: Stage, goal: Area, graph: "nx.Graph[str]") -> set[str]:
    """Every area on a shortest walk from the attackers' spawn area to the objective area."""
    if stage.attackers is None:
        return set()
    start = stage.attackers.area
    if start not in graph or goal.id not in graph or not nx.has_path(graph, start, goal.id):
        return set()
    return {node for path in nx.all_shortest_paths(graph, start, goal.id) for node in path}


def _distance_from(graph: "nx.Graph[str]", source: str) -> dict[str, int]:
    return dict(nx.single_source_shortest_path_length(graph, source)) if source in graph else {}


def is_beyond_objective(from_attackers: dict[str, int], from_goal: dict[str, int], goal: str, area: str) -> bool:
    """Whether the objective lies on a shortest walk from the attackers' spawn area to the area.

    An area further away by distance alone can still be reached around the objective, on the
    approach to a later one; defenders there are not beyond this objective.
    """
    if area not in from_attackers or goal not in from_attackers or area not in from_goal:
        return True
    return from_attackers[area] == from_attackers[goal] + from_goal[area] and area != goal


def taken_areas(spec: Spec, stage_index: int, graph: "nx.Graph[str]") -> set[str]:
    """The areas reached from the map start without passing through the objective area of this stage or a later one."""
    first = spec.stages[0].attackers
    if first is None or first.area not in graph:
        return set()
    barred: set[str] = set()
    for later in spec.stages[stage_index:]:
        area = objective_area(spec, later)
        if area is not None:
            barred.add(area.id)
    if first.area in barred:
        return set()
    return set(nx.node_connected_component(graph.subgraph(set(graph) - barred), first.area))


def held_areas(spec: Spec, stage_index: int, graph: "nx.Graph[str]") -> set[str]:
    """The areas the attackers hold before a stage: where they spawned, captured or walked in earlier stages.

    A defender spawn belongs in ground not yet taken, so it never sits in one of these.
    """
    held: set[str] = set()
    for earlier in spec.stages[:stage_index]:
        if earlier.attackers is not None:
            held.add(earlier.attackers.area)
        goal = objective_area(spec, earlier)
        if goal is not None:
            held.add(goal.id)
            held |= attacker_route(earlier, goal, graph)
    return held


def defender_area_candidates(
    spec: Spec, stage: Stage, goal: Area, graph: "nx.Graph[str]"
) -> list[tuple[Area, str | None]]:
    """Every area a defender spawn could move to, nearest the objective first, with why it fails (None: it fits).

    An area fits when it is not the objective's, is off every attacker route, joins the objective
    by walking and holds the spawn's points with the player hull clear of walls and cover.
    """
    if stage.defenders is None:
        return []
    route = attacker_route(stage, goal, graph)
    held = held_areas(spec, spec.stages.index(stage), graph)
    attacker_distance = _distance_from(graph, stage.attackers.area) if stage.attackers is not None else {}
    distance = _distance_from(graph, goal.id)
    cover = [c.box for c in spec.cover]
    ramps = ramp_boxes(spec)
    ordered = sorted(spec.areas, key=lambda a: (distance.get(a.id, len(spec.areas) + 1), a.id))
    found: list[tuple[Area, str | None]] = []
    for area in ordered:
        reason = None
        if area.id == goal.id:
            reason = "it holds the objective"
        elif area.id in route:
            reason = "it is on an attacker route"
        elif area.id in held:
            reason = "the attackers hold it from an earlier stage"
        elif attacker_distance and not is_beyond_objective(attacker_distance, distance, goal.id, area.id):
            reason = "it is not beyond the objective: no shortest walk from the attackers to it crosses the objective"
        elif area.id not in distance:
            reason = "it does not join the objective by walking"
        elif distance[area.id] > MAX_DEFENDER_HOPS:
            reason = f"it is more than {MAX_DEFENDER_HOPS} areas from the objective"
        else:
            capacity = spawn_capacity(area.box, area, cover + ramps.get(area.id, []))
            if capacity < stage.defenders.points:
                reason = f"it holds {capacity} points, needs {stage.defenders.points}"
        found.append((area, reason))
    return found


def _check_defender_placement(
    spec: Spec, stage: Stage, goal: Area | None, graph: "nx.Graph[str]", findings: list[Finding]
) -> None:
    """A defender spawn sits in another area than its objective and off the attackers' shortest route to it."""
    if goal is None or stage.defenders is None:
        return
    area = stage.defenders.area
    if area == goal.id:
        _find(
            findings,
            "defender-spawn-in-objective-area",
            (stage.id, area),
            f"defenders of stage {stage.id} spawn in area {area}, which holds the objective",
        )
        return
    if stage.attackers is None:
        return
    from_attackers = _distance_from(graph, stage.attackers.area)
    if not is_beyond_objective(from_attackers, _distance_from(graph, goal.id), goal.id, area):
        _find(
            findings,
            "defender-spawn-behind-objective",
            (stage.id, area),
            f"defenders of stage {stage.id} spawn in area {area}, which no shortest walk from the"
            f" attackers crosses the objective in area {goal.id} to reach; they must spawn beyond the objective",
        )
    index = spec.stages.index(stage)
    if area in held_areas(spec, index, graph):
        _find(
            findings,
            "defender-spawn-in-held-territory",
            (stage.id, area),
            f"defenders of stage {stage.id} spawn in area {area}, which the attackers spawned in, captured or walked"
            f" through in an earlier stage; they must spawn in ground not yet taken, beyond the objective",
        )
    hops = nx.single_source_shortest_path_length(graph, goal.id).get(area) if goal.id in graph else None
    if hops is not None and hops > MAX_DEFENDER_HOPS:
        options = defender_area_candidates(spec, stage, goal, graph)
        fits = [other.id for other, reason in options if reason is None]
        advice = f"move them to area {fits[0]}" if fits else "no area within reach fits"
        _find(
            findings,
            "defender-spawn-too-far",
            (stage.id, area),
            f"defenders of stage {stage.id} spawn in area {area}, {hops} areas from the objective in area {goal.id};"
            f" they must be within {MAX_DEFENDER_HOPS} or the two teams never meet; {advice}",
        )
    if area in attacker_route(stage, goal, graph):
        options = defender_area_candidates(spec, stage, goal, graph)
        fits = [other.id for other, reason in options if reason is None]
        tried = "; ".join(f"{other.id}: {reason}" for other, reason in options if reason)
        advice = f"move them to area {fits[0]}" if fits else f"no area fits (candidates tried, {tried})"
        _find(
            findings,
            "defender-spawn-on-attacker-route",
            (stage.id, area),
            f"defenders of stage {stage.id} spawn in area {area}, on the attackers' shortest route to the objective;"
            f" {advice}",
        )


def _check_attacker_taken(
    spec: Spec, stage: Stage, index: int, graph: "nx.Graph[str]", findings: list[Finding]
) -> None:
    """An attacker spawn is in ground already taken: reached from the map start before this stage's objective."""
    if stage.attackers is None or index == 0 or stage.attackers.area not in graph:
        return
    if stage.attackers.area not in taken_areas(spec, index, graph):
        _find(
            findings,
            "attacker-spawn-not-taken",
            (stage.id, stage.attackers.area),
            f"attackers of stage {stage.id} spawn in area {stage.attackers.area}, which is reached from the map"
            f" start only through the objective of stage {stage.id} or a later one",
        )


def _graph(spec: Spec, placed: dict[str, _Placed]) -> "nx.Graph[str]":
    """Areas joined by openings a player walks through: no windows, and a ramp wherever floors differ."""
    ramped = {ramp.opening for ramp in spec.ramps}
    graph: nx.Graph[str] = nx.Graph()
    graph.add_nodes_from(sorted(area.id for area in spec.areas))
    for item in placed.values():
        if item.opening.kind != "window" and (item.rise == 0 or item.opening.id in ramped):
            graph.add_edge(*item.opening.between)
    return graph


def _check_stages(spec: Spec, placed: dict[str, _Placed], findings: list[Finding]) -> None:
    if len(spec.stages) < 2:
        _find(
            findings,
            "too-few-stages",
            tuple(stage.id for stage in spec.stages),
            f"a map needs at least 2 stages, found {len(spec.stages)}",
        )
    graph = _graph(spec, placed)
    ramped = {ramp.opening for ramp in spec.ramps}
    exits = {area.id: _exits(area, placed, ramped) for area in spec.areas}
    for index, stage in enumerate(spec.stages):
        goal = _objective_area(spec, stage, findings)
        _check_spawn(spec, stage, attackers=True, goal=goal, graph=graph, exits=exits, findings=findings)
        _check_spawn(spec, stage, attackers=False, goal=goal, graph=graph, exits=exits, findings=findings)
        _check_defender_placement(spec, stage, goal, graph, findings)
        _check_attacker_taken(spec, stage, index, graph, findings)


def cover_keep_clear(spec: Spec) -> list[tuple[str, Box]]:
    """The boxes cover must stay out of: ramp wedges and the approach to each opening, by ID."""
    placed = _place_openings(spec, [])
    return _check_ramps(spec, placed, []) + _approaches(placed)


def lint_spec(spec: Spec) -> list[Finding]:
    """Findings for a valid spec model, sorted."""
    findings: list[Finding] = []
    _check_extent(spec, findings)
    if findings:
        return sorted(set(findings))
    _check_grid(spec, findings)
    _check_areas(spec, findings)
    placed = _place_openings(spec, findings)
    _check_openings(spec, placed, findings)
    wedges = _check_ramps(spec, placed, findings)
    _check_cover(spec, wedges + _approaches(placed), findings)
    _check_targets(spec, findings)
    _check_stages(spec, placed, findings)
    from mapgen.spec.sightline import sightline_findings  # noqa: PLC0415  (it builds on this module)

    findings.extend(sightline_findings(spec))
    return sorted(set(findings))


def lint_data(data: object) -> list[Finding]:
    spec, findings = parse_spec(data)
    if spec is not None:
        findings.extend(lint_spec(spec))
    return sorted(set(findings))


def load_yaml(text: str) -> Any:
    """Parse YAML in safe mode; duplicate keys are errors."""
    return YAML(typ="safe", pure=True).load(text)


def lint_text(text: str) -> list[Finding]:
    """Lint a spec held as YAML text."""
    try:
        data = load_yaml(text)
    except (YAMLError, RecursionError) as error:
        return [Finding("bad-yaml", (), " ".join(str(error).split()))]
    return lint_data(data)


def lint_file(path: Path) -> list[Finding]:
    return lint_text(path.read_text(encoding="utf-8"))


SCHEMA_VERSION = 1


def findings_document(findings: list[Finding]) -> dict[str, Any]:
    """The machine-readable result of a lint: the same findings always give the same document."""
    ordered = sorted(findings, key=lambda f: (f.code, f.ids, f.message))
    return {
        "schema_version": SCHEMA_VERSION,
        "finding_count": len(ordered),
        "findings": [{"code": f.code, "ids": list(f.ids), "message": f.message} for f in ordered],
    }


def render_findings(document: dict[str, Any]) -> list[str]:
    """Human lines drawn only from a findings document."""
    return [f"{item['code']} [{', '.join(item['ids']) or '-'}]: {item['message']}" for item in document["findings"]]
