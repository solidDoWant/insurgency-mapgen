"""Solvers: deterministic fixes for the mechanical problems a spec lint finds.

Each solver runs on the spec the one before it left, reads fresh lint findings, and acts only
on the elements named by findings of its own codes. It changes numeric fields only and never
adds, deletes or renames an element. Every change goes in a log of `{solver, id, field, before,
after}` entries, sorted by solver order and then ID. A finding a solver cannot fix stays in the
lint output.
"""

import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import networkx as nx

from mapgen.spec.lint import (
    CAPTURE_REACH,
    MIN_CAPTURE_SIZE,
    MIN_DOOR_WIDTH,
    MIN_WALKABLE_GAP,
    WALL,
    _graph,
    _inside,
    _intersects,
    _place_openings,
    attacker_route,
    capture_zone_fit,
    cover_keep_clear,
    defender_area_candidates,
    lint_spec,
    near_miss_axis,
    objective_area,
    ramp_boxes,
    spawn_capacity,
    taken_areas,
)
from mapgen.spec.model import GRID, Box, Cover, Finding, Opening, Spec, Stage
from mapgen.spec.sightline import Scene, Sight, Zone, openings_on_ray, see_each_other, sightlines, zone_points

SOLVER_ORDER = (
    "grid",
    "openings",
    "ramps",
    "capture zones",
    "attacker areas",
    "defender areas",
    "cover blocks",
    "cover gaps",
    "spawns",
    "spacing",
    "sightlines",
    "map name",
)
MIN_OPENING_WIDTH = GRID
SPAWN_SEARCH_LIMIT = 2000
# Zone positions tried inside each candidate area when moving a spawn out of sight, after the whole area.
SIGHT_SPOT_STEP = 4 * GRID
SIGHT_SPOT_LIMIT = 24
# Fractions of a spawn zone's size tried when no whole-size place ends a sight line.
SIGHT_SHRINK_DIVISORS = (2, 3, 4)
# Lengths tried for the wall stub of an L-entry, shortest first.
STUB_LENGTHS = tuple(range(2 * GRID, 13 * GRID, 2 * GRID))


@dataclass(frozen=True)
class Change:
    """One edit a solver made."""

    solver: str
    id: str
    field: str
    before: object
    after: object

    def as_dict(self) -> dict[str, object]:
        return {"solver": self.solver, "id": self.id, "field": self.field, "before": self.before, "after": self.after}


class _Edit:
    """A mutable copy of a spec, with a log of the changes made to it."""

    def __init__(self, spec: Spec) -> None:
        self.data: dict[str, Any] = spec.model_dump(mode="json")
        self.log: list[Change] = []
        self.solver = ""

    def element(self, ident: str) -> dict[str, Any] | None:
        for key in ("areas", "openings", "ramps", "cover", "stages"):
            for item in self.data[key]:
                if item["id"] == ident:
                    return item  # type: ignore[no-any-return]
        return None

    def set(self, ident: str, container: Any, key: str | int, path: str, value: Any) -> None:
        before = container[key]
        if before != value:
            container[key] = value
            self.log.append(Change(self.solver, ident, path, before, value))

    def spec(self) -> Spec:
        return Spec.model_validate(self.data)


def _names(findings: list[Finding], *codes: str) -> list[tuple[str, ...]]:
    return sorted({f.ids for f in findings if f.code in codes})


def round_to_grid(value: int) -> int:
    """The nearest multiple of the grid; ties go away from zero."""
    steps, rest = divmod(abs(value), GRID)
    steps += rest * 2 >= GRID
    return steps * GRID * (1 if value >= 0 else -1)


def _grid_fields(node: Any, path: str) -> Iterator[tuple[Any, str | int, str]]:
    if isinstance(node, dict):
        for key, child in node.items():
            if key in ("id", "points"):
                continue
            yield from _grid_fields_child(node, key, child, f"{path}.{key}" if path else key)
    elif isinstance(node, list):
        for index, child in enumerate(node):
            yield from _grid_fields_child(node, index, child, f"{path}[{index}]")


def _grid_fields_child(parent: Any, key: str | int, child: Any, path: str) -> Iterator[tuple[Any, str | int, str]]:
    if isinstance(child, int) and not isinstance(child, bool):
        yield parent, key, path
    else:
        yield from _grid_fields(child, path)


def _solve_grid(edit: _Edit, spec: Spec) -> None:
    for ids in _names(lint_spec(spec), "off-grid"):
        ident = ids[0]
        if ident == "map":
            container = edit.data["map"]
            edit.set("map", container, "sky_height", "sky_height", round_to_grid(container["sky_height"]))
            continue
        element = edit.element(ident)
        if element is not None:
            for container, key, path in list(_grid_fields(element, "")):
                edit.set(ident, container, key, path, round_to_grid(container[key]))


def _solve_openings(edit: _Edit, spec: Spec) -> None:
    placed = _place_openings(spec, [])
    for ids in _names(lint_spec(spec), "opening-outside-shared-section"):
        item = placed.get(ids[0])
        element = edit.element(ids[0])
        if item is None or element is None:
            continue
        length = item.wall.length
        minimum = MIN_DOOR_WIDTH if item.opening.kind == "door" else MIN_OPENING_WIDTH
        width = item.opening.width
        if width > length:
            width = length // GRID * GRID
        if width < minimum or width <= 0:
            continue
        offset = min(max(item.opening.offset, 0), length - width)
        edit.set(ids[0], element, "offset", "offset", offset)
        edit.set(ids[0], element, "width", "width", width)


def _solve_ramps(edit: _Edit, spec: Spec) -> None:
    placed = _place_openings(spec, [])
    ramps = {ramp.id: ramp for ramp in spec.ramps}
    for ids in _names(lint_spec(spec), "ramp-too-steep"):
        ramp = ramps.get(ids[0])
        element = edit.element(ids[0])
        item = placed.get(ramp.opening) if ramp else None
        if element is not None and item is not None:
            run = -(-item.rise // GRID) * GRID
            edit.set(ids[0], element, "run", "run", run)


def _area_of_centre(spec: Spec, zone: Box) -> Box | None:
    centre = tuple(zone.min[i] + zone.size[i] // 2 for i in range(3))
    for area in sorted(spec.areas, key=lambda a: a.id):
        if all(area.min[i] <= centre[i] <= area.box.max[i] for i in range(3)):
            return area.box
    return None


def _clamp(low: int, size: int, area_low: int, area_size: int) -> int:
    return min(max(low, area_low), area_low + area_size - size)


def _drop_zones_to_the_floor(edit: _Edit, spec: Spec, stages: dict[str, Stage]) -> None:
    """Move a capture zone's bottom to its area's floor and make it tall enough to reach the nav check height."""
    for ids in _names(lint_spec(spec), "capture-zone-off-floor"):
        stage = stages.get(ids[0])
        element = edit.element(ids[0])
        if stage is None or element is None or stage.objective is None or stage.objective.zone is None:
            continue
        zone, node = stage.objective.zone, element["objective"]["zone"]
        area = next((a for a in sorted(spec.areas, key=lambda a: a.id) if _contains(a.box, zone)), None)
        if area is None:
            continue
        height = min(max(zone.size[2], -(-(CAPTURE_REACH + 1) // GRID) * GRID), area.size[2])
        edit.set(ids[0], node["min"], 2, "objective.zone.min[2]", area.min[2])
        edit.set(ids[0], node["size"], 2, "objective.zone.size[2]", height)


def _contains(outer: Box, inner: Box) -> bool:
    return all(outer.min[i] <= inner.min[i] and inner.max[i] <= outer.max[i] for i in range(3))


def _solve_capture_zones(edit: _Edit, spec: Spec) -> None:
    stages = {stage.id: stage for stage in spec.stages}
    _drop_zones_to_the_floor(edit, spec, stages)
    for ids in _names(lint_spec(spec), "capture-zone-too-small"):
        stage = stages.get(ids[0])
        element = edit.element(ids[0])
        if stage is None or element is None or stage.objective is None or stage.objective.zone is None:
            continue
        zone, node = stage.objective.zone, element["objective"]["zone"]
        area = _area_of_centre(spec, zone)
        if area is None:
            continue
        new_min, new_size = list(zone.min), list(zone.size)
        for axis in range(2):
            if new_size[axis] < MIN_CAPTURE_SIZE:
                new_min[axis] -= (MIN_CAPTURE_SIZE - new_size[axis]) // 2 // GRID * GRID
                new_size[axis] = MIN_CAPTURE_SIZE
            if new_size[axis] > area.size[axis]:
                break
            new_min[axis] = _clamp(new_min[axis], new_size[axis], area.min[axis], area.size[axis])
        else:
            for axis in range(2):
                edit.set(ids[0], node["min"], axis, f"objective.zone.min[{axis}]", new_min[axis])
                edit.set(ids[0], node["size"], axis, f"objective.zone.size[{axis}]", new_size[axis])
    _fit_zones_to_their_area(edit, edit.spec())


def _fit_zones_to_their_area(edit: _Edit, spec: Spec) -> None:
    """Grow each capture zone to the walls (room) or to the walls and cover around it (yard)."""
    stages = {stage.id: stage for stage in spec.stages}
    for ids in _names(lint_spec(spec), "capture-zone-not-flush"):
        stage = stages.get(ids[0])
        element = edit.element(ids[0])
        if stage is None or element is None or stage.objective is None or stage.objective.zone is None:
            continue
        area = objective_area(spec, stage)
        if area is None:
            continue
        node = element["objective"]["zone"]
        fitted = capture_zone_fit(stage.objective.zone, area, [c.box for c in spec.cover if c.area == area.id])
        for axis in range(2):
            edit.set(ids[0], node["min"], axis, f"objective.zone.min[{axis}]", fitted.min[axis])
            edit.set(ids[0], node["size"], axis, f"objective.zone.size[{axis}]", fitted.size[axis])


def _spawn_sides(spec: Spec, ident: str) -> Iterator[str]:
    stage = next((s for s in spec.stages if s.id == ident), None)
    for side in ("attackers", "defenders"):
        if stage is not None and getattr(stage, side) is not None:
            yield side


def _moved(edit: _Edit, ident: str, side: str, low: tuple[int, int]) -> None:
    node = edit.element(ident)
    assert node is not None
    for axis in range(2):
        edit.set(ident, node[side]["zone"]["min"], axis, f"{side}.zone.min[{axis}]", low[axis])


def _top_up_points(edit: _Edit, spec: Spec) -> Spec:
    """Raise each spawn's points to the lint minimum for its team; more points are kept."""
    for stage in spec.stages:
        for side, minimum in (("attackers", spec.map.min_spawn_points), ("defenders", spec.map.min_spawn_points)):
            spawn = getattr(stage, side)
            node = edit.element(stage.id)
            if spawn is not None and node is not None and spawn.points < minimum:
                edit.set(stage.id, node[side], "points", f"{side}.points", minimum)
    return edit.spec()


def _grow_zone(edit: _Edit, ident: str, side: str, area: Box) -> None:
    """Stretch a spawn zone over its whole area, the most room the area can give."""
    node = edit.element(ident)
    assert node is not None
    zone = node[side]["zone"]
    for axis in range(3):
        edit.set(ident, zone["min"], axis, f"{side}.zone.min[{axis}]", area.min[axis])
        edit.set(ident, zone["size"], axis, f"{side}.zone.size[{axis}]", area.size[axis])


def _stretch(edit: _Edit, ident: str, axis: int, towards_low: bool, amount: int) -> None:
    """Grow a cover block by `amount` on one side of one horizontal axis."""
    node = edit.element(ident)
    assert node is not None
    if towards_low:
        edit.set(ident, node["min"], axis, f"min[{axis}]", node["min"][axis] - amount)
    edit.set(ident, node["size"], axis, f"size[{axis}]", node["size"][axis] + amount)


COVER_CODES = ("cover-blocks-path", "cover-overlaps-cover", "cover-outside-area")


def _cover_offenders(spec: Spec) -> list[str]:
    """IDs of the cover to move: cover that blocks, sticks out of its area, or is the later of an overlapping pair."""
    found = []
    for finding in lint_spec(spec):
        if finding.code in ("cover-blocks-path", "cover-outside-area"):
            found.append(finding.ids[0])
        elif finding.code == "cover-overlaps-cover":
            found.append(finding.ids[1])
    return sorted(set(found))


def _fit_fixes(box: Box, area: Box) -> Iterator[Box]:
    """Candidate boxes for a cover that sticks out: fewest grid-step shrinks first, then the nearest grid position."""
    z_size = min(box.size[2], area.size[2])
    z_min = min(max(box.min[2], area.min[2]), area.max[2] - z_size)
    steps = [range(0, (box.size[a] - 1) // GRID + 1) for a in (0, 1)]
    cuts = sorted(((cx, cy) for cx in steps[0] for cy in steps[1]), key=lambda c: (c[0] + c[1], c))
    for cx, cy in cuts:
        size = (box.size[0] - cx * GRID, box.size[1] - cy * GRID)
        if size[0] > area.size[0] or size[1] > area.size[1]:
            continue
        reach = [
            range(-(-(area.min[a] - box.min[a]) // GRID), (area.max[a] - size[a] - box.min[a]) // GRID + 1)
            for a in (0, 1)
        ]
        shifts = sorted(((dx, dy) for dx in reach[0] for dy in reach[1]), key=lambda d: (d[0] ** 2 + d[1] ** 2, d))
        for dx, dy in shifts:
            yield Box(min=(box.min[0] + dx * GRID, box.min[1] + dy * GRID, z_min), size=(size[0], size[1], z_size))


def _cover_fixes(box: Box, area: Box) -> Iterator[Box]:
    """Candidate boxes for one cover: nudges on the grid nearest first, then shrinks, all inside the area."""
    if not _inside(box, area):
        yield from _fit_fixes(box, area)
        return
    reach = [range(-(-(area.min[a] - box.min[a]) // GRID), (area.max[a] - box.max[a]) // GRID + 1) for a in (0, 1)]
    shifts = sorted(((dx, dy) for dx in reach[0] for dy in reach[1]), key=lambda d: (d[0] ** 2 + d[1] ** 2, d))
    for dx, dy in shifts:
        if (dx, dy) != (0, 0):
            yield Box(min=(box.min[0] + dx * GRID, box.min[1] + dy * GRID, box.min[2]), size=box.size)
    for cut in range(1, max(box.size[0], box.size[1]) // GRID):
        for axis in (0, 1):
            size = box.size[axis] - cut * GRID
            if size < GRID:
                continue
            for low in (True, False):
                lo = list(box.min)
                if low:
                    lo[axis] += cut * GRID
                dims = list(box.size)
                dims[axis] = size
                yield Box(min=(lo[0], lo[1], lo[2]), size=(dims[0], dims[1], dims[2]))


def _solve_cover_blocks(edit: _Edit, spec: Spec) -> None:
    """Nudge, or else shrink, each cover that blocks a path, overlaps other cover or sticks out of its area.

    A fix must clear every cover and path box, so it adds no finding. Cover that cannot be fixed
    inside its area stays where it is, and `lint_solved` reports it as its own finding. The pass
    moves only cover, so it cannot undo another solver's work.
    """
    for _ in range(len(spec.cover) * 2 + 1):
        keep = [box for _, box in cover_keep_clear(spec)]
        areas = {a.id: a.box for a in spec.areas}
        covers = {c.id: c for c in spec.cover}
        fixed = False
        for ident in _cover_offenders(spec):
            cover = covers[ident]
            area = areas.get(cover.area)
            if area is None:
                continue
            others = keep + [c.box for c in spec.cover if c.id != ident]
            new = next(
                (b for b in _cover_fixes(cover.box, area) if not any(_intersects(b, o) for o in others)),
                None,
            )
            if new is None:
                continue
            node = edit.element(ident)
            assert node is not None
            for axis in range(3):
                edit.set(ident, node["min"], axis, f"min[{axis}]", new.min[axis])
                edit.set(ident, node["size"], axis, f"size[{axis}]", new.size[axis])
            fixed = True
            break
        if not fixed:
            return
        spec = edit.spec()


def cover_findings(spec: Spec) -> list[Finding]:
    """The solver's own finding for each cover it could not fix inside its area."""
    areas = {c.id: c.area for c in spec.cover}
    return [
        Finding(
            "cover-unsolved",
            (ident, areas[ident]),
            f"the cover solver could not clear cover {ident} of area {areas[ident]} without leaving the area: "
            f"shrink it, move it, or enlarge area {areas[ident]}",
        )
        for ident in _cover_offenders(spec)
    ]


def _solve_cover_gaps(edit: _Edit, spec: Spec) -> None:
    """Close each near-miss gap beside cover by stretching a block until it touches its neighbour.

    The block with the later ID stretches towards the other one, or a block stretches to the wall of
    its area. A stretch that would overlap other cover or block a path is not made, so the lint
    keeps reporting that gap.
    """
    for _ in range(len(spec.cover) * 2 + 1):
        findings = [f for f in lint_spec(spec) if f.code == "cover-near-miss-gap"]
        if not findings:
            return
        before = len(edit.log)
        for ids in sorted(f.ids for f in findings):
            if _close_gap(edit, spec, ids):
                break
        if len(edit.log) == before:
            return
        spec = edit.spec()


def _close_gap(edit: _Edit, spec: Spec, ids: tuple[str, ...]) -> bool:
    """Close one gap if the stretched block stays clear of the rest; True when it was closed."""
    covers = {c.id: c for c in spec.cover}
    areas = {a.id: a for a in spec.areas}
    if ids[1] in areas:
        moved, wall = covers[ids[0]], areas[ids[1]].box
        options = [
            (axis, low, gap)
            for axis in (0, 1)
            for low, gap in ((True, moved.min[axis] - wall.min[axis]), (False, wall.max[axis] - moved.box.max[axis]))
            if 0 < gap < MIN_WALKABLE_GAP
        ]
        axis, low, gap = options[0]
    else:
        fixed, moved = covers[ids[0]], covers[ids[1]]
        found = near_miss_axis(fixed.box, moved.box)
        if found is None:
            return False
        axis = found
        low = fixed.box.max[axis] <= moved.min[axis]
        gap = moved.min[axis] - fixed.box.max[axis] if low else fixed.min[axis] - moved.box.max[axis]
    before = len(edit.log)
    _stretch(edit, moved.id, axis, low, gap)
    after = edit.spec()
    keep = [f.ids for f in lint_spec(spec) if f.code in ("cover-overlaps-cover", "cover-blocks-path")]
    if sorted(f.ids for f in lint_spec(after) if f.code in ("cover-overlaps-cover", "cover-blocks-path")) != sorted(
        keep
    ):
        # undo: restore the stretched block and drop its log entries
        node = edit.element(moved.id)
        assert node is not None
        for entry in edit.log[before:]:
            container, key = (node["min"], axis) if entry.field.startswith("min") else (node["size"], axis)
            container[key] = entry.before
        del edit.log[before:]
        return False
    return True


def _solve_spawns(edit: _Edit, spec: Spec) -> None:
    spec = _top_up_points(edit, spec)
    stages = {stage.id: stage for stage in spec.stages}
    areas = {area.id: area for area in spec.areas}
    for ids in _names(lint_spec(spec), "spawn-zone-outside-area"):
        stage = stages.get(ids[0])
        for side in _spawn_sides(spec, ids[0]):
            spawn = getattr(stage, side)
            area = areas.get(spawn.area)
            if area is None or any(spawn.zone.size[i] > area.size[i] for i in range(2)):
                continue
            low = tuple(_clamp(spawn.zone.min[i], spawn.zone.size[i], area.min[i], area.size[i]) for i in range(2))
            if spawn.area == ids[1]:
                _moved(edit, ids[0], side, (low[0], low[1]))
    spec = edit.spec()
    stages = {stage.id: stage for stage in spec.stages}
    for ids in _names(lint_spec(spec), "spawn-zone-too-small"):
        stage = stages[ids[0]]
        for side in _spawn_sides(spec, ids[0]):
            spawn = getattr(stage, side)
            area = areas.get(spawn.area)
            if area is None or spawn.area != ids[1]:
                continue
            blockers = [c.box for c in spec.cover] + ramp_boxes(spec).get(area.id, [])
            spots = _spawn_spots(spawn.zone, area.box)
            for x, y in spots[:SPAWN_SEARCH_LIMIT]:
                moved = Box(min=(x, y, spawn.zone.min[2]), size=spawn.zone.size)
                if spawn_capacity(moved, area, blockers) >= spawn.points:
                    _moved(edit, ids[0], side, (x, y))
                    break
            else:
                _grow_zone(edit, ids[0], side, area.box)


HARD_SPAWN_CODES = (
    "spawn-zone-too-small",
    "spawn-points-bunched",
    "spawn-zone-outside-area",
    "defender-spawn-in-objective-area",
    "defender-spawn-on-attacker-route",
    "defender-spawn-behind-objective",
    "defender-spawn-in-held-territory",
    "defender-spawn-too-far",
    "attacker-spawn-not-taken",
    "spawn-zone-crosses-areas",
    "unreachable-objective",
)


ROUTE_CODES = (
    "defender-spawn-in-objective-area",
    "defender-spawn-on-attacker-route",
    "defender-spawn-behind-objective",
    "defender-spawn-in-held-territory",
    "defender-spawn-too-far",
    "attacker-spawn-not-taken",
    "unreachable-objective",
)


def _new_route_findings(findings: list[Finding], before: set[tuple[str, tuple[str, ...]]], ident: str) -> bool:
    return any(f.code in ROUTE_CODES and f.ids[0] == ident and (f.code, f.ids) not in before for f in findings)


def _relocate_cramped_spawns(edit: _Edit) -> None:
    """Move a spawn whose whole area is still too small or too tight to a bigger area that passes.

    The candidates are the areas the spawn's area connects to, nearest first (the spawn's own area
    first of all). A candidate is taken when, with its whole floor as the zone, the spawn raises none
    of the spawn lints; one that also has enough exits wins over one that has not. The spec has one
    area per spawn, so "split across areas" is a move to a bigger area.
    """
    spec = edit.spec()
    cramped = _names(lint_spec(spec), "spawn-zone-too-small", "spawn-points-bunched")
    if not cramped:
        return
    graph = _graph(spec, _place_openings(spec, []))
    areas = {area.id: area for area in spec.areas}
    for ident, current in cramped:
        for side in _spawn_sides(spec, ident):
            # Read the spec again: an earlier move (the other side of this stage) changes the route.
            spec = edit.spec()
            stage = next(s for s in spec.stages if s.id == ident)
            spawn = getattr(stage, side)
            if spawn.area != current or current not in graph:
                continue
            distance = nx.single_source_shortest_path_length(graph, current)
            barred: set[str] = set()
            goal = objective_area(spec, stage)
            if side == "defenders" and goal is not None:
                barred = attacker_route(stage, goal, graph) | {goal.id}
            before_route = {(f.code, f.ids) for f in lint_spec(spec) if f.code in ROUTE_CODES and f.ids[0] == ident}
            candidates = sorted((a for a in areas if a in distance and a not in barred), key=lambda a: (distance[a], a))
            best = None
            for name in candidates:
                trial_spawn = spawn.model_copy(update={"area": name, "zone": areas[name].box})
                trial_stage = stage.model_copy(update={side: trial_spawn})
                trial = spec.model_copy(
                    update={"stages": tuple(trial_stage if s.id == ident else s for s in spec.stages)}
                )
                trial_findings = lint_spec(trial)
                found = [f for f in trial_findings if f.ids[:2] == (ident, name)]
                if any(f.code in HARD_SPAWN_CODES for f in found):
                    continue
                # A move must not put the stage's other spawn on, or in front of, the new route.
                if _new_route_findings(trial_findings, before_route, ident):
                    continue
                if best is None:
                    best = name
                if not any(f.code == "spawn-area-few-exits" for f in found):
                    best = name
                    break
            if best is None:
                continue
            node = edit.element(ident)
            assert node is not None
            if best != current:
                edit.set(ident, node[side], "area", f"{side}.area", best)
            _grow_zone(edit, ident, side, areas[best].box)


def spacing_findings(spec: Spec) -> list[Finding]:
    """The solver's own finding for every spawn whose points are still bunched after solving.

    The message names the areas the solver tried (the spawn's own, then the ones it connects to,
    nearest first) so the Builder can act on it, instead of the plain lint finding.
    """
    bunched = _names(lint_spec(spec), "spawn-points-bunched")
    if not bunched:
        return []
    graph = _graph(spec, _place_openings(spec, []))
    found = []
    for ident, current in bunched:
        stage = next(s for s in spec.stages if s.id == ident)
        for side in _spawn_sides(spec, ident):
            spawn = getattr(stage, side)
            if spawn.area != current:
                continue
            distance = nx.single_source_shortest_path_length(graph, current) if current in graph else {current: 0}
            tried = sorted(distance, key=lambda a: (distance[a], a))
            found.append(
                Finding(
                    "spawn-spacing-unmet",
                    (ident, current),
                    f"the spawn solver could not space the {spawn.points} {side} points of stage {ident}; it tried "
                    f"areas {', '.join(tried)} and none clears the spacing rule: join a bigger area to area "
                    f"{current}, or enlarge it",
                )
            )
    return found


def lint_solved(spec: Spec) -> list[Finding]:
    """The lint findings of a solved spec; a spawn the solver could not space is its own finding, never the lint's."""
    own = ("spawn-points-bunched", *COVER_CODES)
    return [*(f for f in lint_spec(spec) if f.code not in own), *cover_findings(spec), *spacing_findings(spec)]


def _spread_bunched_spawns(edit: _Edit) -> None:
    """Stretch the zone of every spawn whose points sit too close together over its whole area."""
    spec = edit.spec()
    areas = {area.id: area for area in spec.areas}
    stages = {stage.id: stage for stage in spec.stages}
    for ids in _names(lint_spec(spec), "spawn-points-bunched"):
        for side in _spawn_sides(spec, ids[0]):
            spawn = getattr(stages[ids[0]], side)
            area = areas.get(spawn.area)
            if area is not None and spawn.area == ids[1]:
                _grow_zone(edit, ids[0], side, area.box)


def _solve_defender_areas(edit: _Edit, spec: Spec) -> None:
    """Move a defender spawn out of its objective's area and off the attackers' shortest route.

    The new area is the nearest one (by walking distance from the objective) that the lint accepts;
    the zone is cut down to fit it and the spawn solver then finds room for the points.
    """
    graph = _graph(spec, _place_openings(spec, []))
    stages = {stage.id: stage for stage in spec.stages}
    codes = (
        "defender-spawn-in-objective-area",
        "defender-spawn-on-attacker-route",
        "defender-spawn-behind-objective",
        "defender-spawn-in-held-territory",
        "defender-spawn-too-far",
    )
    for ids in _names(lint_spec(spec), *codes):
        stage = stages[ids[0]]
        goal = objective_area(spec, stage)
        if goal is None or stage.defenders is None or stage.attackers is None or goal.id not in graph:
            continue
        spawn = stage.defenders
        fits = [a for a, reason in defender_area_candidates(spec, stage, goal, graph) if reason is None]
        if not fits:
            continue
        target = fits[0]
        node = edit.element(stage.id)
        assert node is not None
        edit.set(stage.id, node["defenders"], "area", "defenders.area", target.id)
        for axis in range(3):
            size = min(spawn.zone.size[axis], target.size[axis])
            edit.set(stage.id, node["defenders"]["zone"]["size"], axis, f"defenders.zone.size[{axis}]", size)
            edit.set(stage.id, node["defenders"]["zone"]["min"], axis, f"defenders.zone.min[{axis}]", target.min[axis])


def _solve_attacker_areas(edit: _Edit, spec: Spec) -> None:
    """Move an attacker spawn into ground already taken: the nearest such area to the objective that holds the points.

    A stage with no such area keeps its finding.
    """
    graph = _graph(spec, _place_openings(spec, []))
    cover = [c.box for c in spec.cover]
    ramps = ramp_boxes(spec)
    for ids in _names(lint_spec(spec), "attacker-spawn-not-taken"):
        index = next(i for i, s in enumerate(spec.stages) if s.id == ids[0])
        stage = spec.stages[index]
        goal = objective_area(spec, stage)
        if goal is None or stage.attackers is None or goal.id not in graph:
            continue
        taken = taken_areas(spec, index, graph)
        distance = nx.single_source_shortest_path_length(graph, goal.id)
        fits = sorted(
            (a for a in spec.areas if a.id in taken and a.id in distance),
            key=lambda a: (distance[a.id], a.id),
        )
        fits = [a for a in fits if spawn_capacity(a.box, a, cover + ramps.get(a.id, [])) >= stage.attackers.points]
        if not fits:
            continue
        target = fits[0]
        node = edit.element(stage.id)
        assert node is not None
        edit.set(stage.id, node["attackers"], "area", "attackers.area", target.id)
        for axis in range(3):
            size = min(stage.attackers.zone.size[axis], target.size[axis])
            edit.set(stage.id, node["attackers"]["zone"]["size"], axis, f"attackers.zone.size[{axis}]", size)
            edit.set(stage.id, node["attackers"]["zone"]["min"], axis, f"attackers.zone.min[{axis}]", target.min[axis])


def _spawn_spots(zone: Box, area: Box) -> list[tuple[int, int]]:
    """Grid positions for the zone's corner inside the area, nearest to where it is now first."""
    axes = []
    for axis in range(2):
        high = area.max[axis] - zone.size[axis]
        first = -(-area.min[axis] // GRID) * GRID
        axes.append(range(first, high + 1, GRID))
    spots = [(x, y) for x in axes[0] for y in axes[1]]
    spots.sort(key=lambda s: ((s[0] - zone.min[0]) ** 2 + (s[1] - zone.min[1]) ** 2, s))
    return spots


def _sight_key(sight: Sight) -> tuple[str, bool, Zone, Zone]:
    return sight.stage, sight.counterattack, sight.first, sight.second


def _with_zone(spec: Spec, zone: Zone, area: str, box: Box) -> Spec:
    stages = []
    for item in spec.stages:
        if item.id == zone.stage:
            spawn = getattr(item, zone.role).model_copy(update={"area": area, "zone": box})
            item = item.model_copy(update={zone.role: spawn})  # noqa: PLW2901
        stages.append(item)
    return spec.model_copy(update={"stages": tuple(stages)})


def _sight_candidates(spec: Spec, zone: Zone, graph: "nx.Graph[str]") -> Iterator[tuple[str, Box]]:
    """Places for a spawn zone: each area it walks to, nearest first; the whole floor, then smaller positions."""
    stage = next(s for s in spec.stages if s.id == zone.stage)
    spawn = getattr(stage, zone.role)
    areas = {a.id: a for a in spec.areas}
    if spawn.area not in graph:
        return
    distance = nx.single_source_shortest_path_length(graph, spawn.area)
    for name in sorted(distance, key=lambda a: (distance[a], a)):
        area = areas[name]
        yield name, area.box
        size = tuple(min(spawn.zone.size[i], area.size[i]) for i in range(3))
        fitted = Box(min=area.min, size=size)
        spots = _spawn_spots(fitted, area.box)
        for x, y in [s for s in spots if s[0] % SIGHT_SPOT_STEP == 0 and s[1] % SIGHT_SPOT_STEP == 0][
            :SIGHT_SPOT_LIMIT
        ]:
            yield name, Box(min=(x, y, area.min[2]), size=size)
    # Last resort: a smaller zone, so a spawn point can stand clear of a doorway the capture zone reaches.
    for name in sorted(distance, key=lambda a: (distance[a], a)):
        area = areas[name]
        for divisors in sorted(
            itertools.product((1, *SIGHT_SHRINK_DIVISORS), repeat=2), key=lambda d: (d[0] * d[1], d)
        ):
            if divisors == (1, 1):
                continue
            size = tuple(
                max(GRID, min(spawn.zone.size[i], area.size[i]) // divisors[i] // GRID * GRID)
                if i < 2
                else min(spawn.zone.size[2], area.size[2])
                for i in range(3)
            )
            fitted = Box(min=area.min, size=size)
            spots = _spawn_spots(fitted, area.box)
            blockers = [c.box for c in spec.cover if c.area == name] + ramp_boxes(spec).get(name, [])
            for x, y in [s for s in spots if s[0] % SIGHT_SPOT_STEP == 0 and s[1] % SIGHT_SPOT_STEP == 0][
                :SIGHT_SPOT_LIMIT
            ]:
                smaller = Box(min=(x, y, area.min[2]), size=size)
                # A zone too small for the stage's spawn points would be grown back by the spawn step.
                if spawn_capacity(smaller, area, blockers) >= spawn.points:
                    yield name, smaller


def _pair_blind(spec: Spec, sight: Sight) -> bool:
    """Whether the two zones of a sight no longer see each other (a cheap check of that one pair)."""
    first, second = zone_points(spec, sight.first), zone_points(spec, sight.second)
    return see_each_other(Scene(spec), first, second) is None


def _sight_fix_holds(trial: Spec, sight: Sight, before: set[Any], base: set[tuple[str, tuple[str, ...]]]) -> bool:
    """Whether a changed spec ends the sight without a new sight line and without any new lint finding."""
    if not _pair_blind(trial, sight):
        return False
    after = {_sight_key(s) for s in sightlines(trial)}
    if after - before or _sight_key(sight) in after:
        return False
    return all((f.code, f.ids) in base for f in lint_spec(trial) if f.code != "spawn-sightline")


def _opening_variants(item: Opening, length: int) -> Iterator[tuple[int, int]]:
    """Other (offset, width) pairs for an opening on a wall `length` wide: the least narrowing and moving first."""
    narrowest = MIN_OPENING_WIDTH if item.kind == "window" else MIN_DOOR_WIDTH
    options = []
    for width in range(narrowest, item.width + 1, GRID):
        for offset in range(0, length - width + 1, GRID):
            if (offset, width) != (item.offset, item.width):
                options.append((item.width - width, abs(offset - item.offset), offset, width))
    options.sort()
    for _, _, offset, width in options:
        yield offset, width


def _narrow_opening(edit: _Edit, spec: Spec, sight: Sight, before: set[Any], base: set[Any]) -> bool:
    """Narrow or move an opening on the sight's ray until the pair is blind. Returns whether one worked."""
    placed = _place_openings(spec, [])
    for ident in openings_on_ray(spec, sight.ray):
        item = placed.get(ident)
        if item is None:
            continue
        for offset, width in _opening_variants(item.opening, item.wall.length):
            moved = item.opening.model_copy(update={"offset": offset, "width": width})
            trial = spec.model_copy(update={"openings": tuple(moved if o.id == ident else o for o in spec.openings)})
            if not _sight_fix_holds(trial, sight, before, base):
                continue
            element = edit.element(ident)
            assert element is not None
            edit.set(ident, element, "offset", "offset", offset)
            edit.set(ident, element, "width", "width", width)
            return True
    return False


def _stub_boxes(spec: Spec, ident: str) -> Iterator[tuple[str, Box]]:
    """Wall stubs beside a door: ceiling-high, one wall thick, standing out from the wall at either edge of the door."""
    item = _place_openings(spec, []).get(ident)
    if item is None:
        return
    wall = item.wall
    door = item.opening
    for length in STUB_LENGTHS:
        for area in sorted(item.areas, key=lambda a: a.id):
            high_side = area.min[wall.normal] > min(a.min[wall.normal] for a in item.areas)
            face = area.min[wall.normal] if high_side else area.box.max[wall.normal]
            for start in (wall.start + door.offset - WALL, wall.start + door.offset + door.width):
                low, size, high = [0, 0, area.min[2]], [0, 0, area.size[2]], area.box
                low[wall.normal] = face if high_side else face - length
                size[wall.normal] = length
                low[wall.along], size[wall.along] = start, WALL
                box = Box(min=(low[0], low[1], low[2]), size=(size[0], size[1], size[2]))
                if all(high.min[i] <= box.min[i] and box.max[i] <= high.max[i] for i in range(3)):
                    yield area.id, box


def _add_l_entry(edit: _Edit, spec: Spec, sight: Sight, before: set[Any], base: set[Any]) -> bool:
    """Add a wall stub beside a door on the ray (an L-entry) until the pair is blind. Returns whether one worked."""
    taken = {c.id for c in spec.cover}
    for ident in openings_on_ray(spec, sight.ray):
        for area, box in _stub_boxes(spec, ident):
            number = 1
            while f"stub_{ident}_{number}" in taken:
                number += 1
            stub = Cover(id=f"stub_{ident}_{number}", area=area, min=box.min, size=box.size)
            trial = spec.model_copy(update={"cover": (*spec.cover, stub)})
            if not _sight_fix_holds(trial, sight, before, base):
                continue
            edit.data["cover"].append(stub.model_dump(mode="json"))
            edit.log.append(Change(edit.solver, stub.id, "cover", None, stub.model_dump(mode="json")))
            return True
    return False


def _solve_sightlines(edit: _Edit) -> None:
    """End each sight line: narrow or move its opening, else add an L-entry, else move a spawn zone.

    For the last, the defenders move first, then the attackers; a capture zone never moves. A candidate is
    taken when the pair no longer sees each other, no other pair starts to, and the change raises no new lint
    (a moved spawn: none of the hard spawn lints nor a new route lint). When nothing works the spec stays and
    the lint finding remains.
    """
    for first_look in sightlines(edit.spec()):
        key = _sight_key(first_look)
        spec = edit.spec()
        before = {_sight_key(s) for s in sightlines(spec)}
        if key not in before:
            continue
        base = {(f.code, f.ids) for f in lint_spec(spec)}
        if _narrow_opening(edit, spec, first_look, before, base) or _add_l_entry(edit, spec, first_look, before, base):
            continue
        _move_spawn(edit, spec, first_look, before, key)


def _move_spawn(edit: _Edit, spec: Spec, first_look: Sight, before: set[Any], key: Any) -> None:
    """Move a spawn zone of the sight to another place where the pair is blind."""
    movable = [z for z in (first_look.second, first_look.first) if z.role != "capture"]
    movable.sort(key=lambda z: z.role != "defenders")
    graph = _graph(spec, _place_openings(spec, []))
    base = {(f.code, f.ids) for f in lint_spec(spec)}
    for zone in movable:
        chosen = None
        for name, box in _sight_candidates(spec, zone, graph):
            trial = _with_zone(spec, zone, name, box)
            after = {_sight_key(s) for s in sightlines(trial)}
            if after - before or key in after:
                continue
            found = lint_spec(trial)
            if any((f.code, f.ids) not in base and f.code in HARD_SPAWN_CODES for f in found):
                continue
            chosen = name, box
            break
        if chosen is None:
            continue
        node = edit.element(zone.stage)
        assert node is not None
        spawn = node[zone.role]
        edit.set(zone.stage, spawn, "area", f"{zone.role}.area", chosen[0])
        for axis in range(3):
            edit.set(zone.stage, spawn["zone"]["min"], axis, f"{zone.role}.zone.min[{axis}]", chosen[1].min[axis])
            edit.set(zone.stage, spawn["zone"]["size"], axis, f"{zone.role}.zone.size[{axis}]", chosen[1].size[axis])
        break


def solve(spec: Spec, name: str | None = None) -> tuple[Spec, list[Change]]:
    """Fix a spec's mechanical problems. `name` is the brief's map name; None keeps the spec's own."""
    edit = _Edit(spec)
    current = spec
    passes: list[tuple[str, Callable[[_Edit, Spec], None]]] = [
        ("grid", _solve_grid),
        ("openings", _solve_openings),
        ("ramps", _solve_ramps),
        ("capture zones", _solve_capture_zones),
        ("attacker areas", _solve_attacker_areas),
        ("defender areas", _solve_defender_areas),
        ("cover blocks", _solve_cover_blocks),
        ("cover gaps", _solve_cover_gaps),
        ("spawns", _solve_spawns),
    ]
    for label, run in passes:
        edit.solver = label
        run(edit, current)
        current = edit.spec()
    # Spacing is checked last, after every step that moves a zone, an area or a point count.
    edit.solver = "spacing"
    _spread_bunched_spawns(edit)
    _relocate_cramped_spawns(edit)
    # Last of the spawn solvers: it must see the zones where every earlier step left them.
    edit.solver = "sightlines"
    _solve_sightlines(edit)
    edit.solver = "map name"
    if name is not None:
        edit.set("map", edit.data["map"], "name", "name", name)
    fixed = edit.spec()
    order = {label: index for index, label in enumerate(SOLVER_ORDER)}
    return fixed, sorted(edit.log, key=lambda c: (order[c.solver], c.id))


def change_log_document(changes: list[Change]) -> dict[str, Any]:
    """The machine-readable change log: the same changes always give the same document."""
    return {"schema_version": 1, "change_count": len(changes), "changes": [c.as_dict() for c in changes]}
