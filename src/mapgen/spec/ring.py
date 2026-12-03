"""The ring of bot spawn points around each objective.

The tug2 `bm2_respawn` plugin ignores spawn zones. It teleports a respawning bot to any
`ins_spawnpoint` whose 3D distance to the active objective's control point is at most
`sm_botspawn_objmax` (400 by default; it widens the range by 50 per retry only when it finds
none, up to 350 more units: 750 in all) and at least `sm_botspawn_capped` (500) from the last
captured objective. A ring of points about 400 units from each objective gives it a place to put
bots; any point of another stage inside that range would pull bots there too.
"""

from collections import defaultdict
from math import atan2

import networkx as nx

from mapgen.spec.lint import _graph, _place_openings, clear_spawn_cells, objective_area, ramp_boxes
from mapgen.spec.model import Area, Box, Finding, Spec, Stage
from mapgen.spec.sightline import Scene, Zone, see_each_other, zone_points

RING_RADIUS = 400
# The furthest the plugin's widened search reaches (400 plus 350). The solver and the validator share it.
RING_MAX_RADIUS = 750
# "About 400": the nearest a ring point may stand to its objective in the first search.
RING_MIN_RADIUS = 300
# The widened search takes any floor within `RING_RADIUS`, however near the objective.
RING_WIDE_MIN_RADIUS = 0
RING_POINTS = 6
RING_MIN_POINTS = 2
CAPPED_DISTANCE = 500
# A capture's control point sits this far above the floor of its zone.
CONTROL_POINT_LIFT = 64
RING_KEY = "objective_ring"

Point = tuple[int, int, int]


def objective_point(stage: Stage) -> Point | None:
    """Where the plugin measures distance to a stage's objective: the control point, or the cache."""
    goal = stage.objective
    if goal is None:
        return None
    if goal.kind == "capture" and goal.zone is not None:
        zone = goal.zone
        return (
            round(zone.min[0] + zone.size[0] / 2),
            round(zone.min[1] + zone.size[1] / 2),
            zone.min[2] + CONTROL_POINT_LIFT,
        )
    if goal.kind == "cache" and goal.position is not None:
        return goal.position
    return None


def distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return float(sum((a[i] - b[i]) ** 2 for i in range(3)) ** 0.5)


def in_capture_zone(stage: Stage, x: float, y: float) -> bool:
    goal = stage.objective
    if goal is None or goal.zone is None:
        return False
    zone = goal.zone
    return zone.min[0] <= x <= zone.max[0] and zone.min[1] <= y <= zone.max[1]


class Approaches:
    """What the attackers walk to reach each objective, and which floor they or the capture zone can see."""

    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        placed = _place_openings(spec, [])
        graph = _graph(spec, placed)
        self.route: dict[str, set[str]] = {}
        self.from_attackers: dict[str, dict[str, int]] = {}
        self.scene = Scene(spec)
        self._watchers: dict[str, list[Point]] = {}
        for stage in spec.stages:
            goal = objective_area(spec, stage)
            if goal is None or stage.attackers is None:
                continue
            start = stage.attackers.area
            if start not in graph or goal.id not in graph or not nx.has_path(graph, start, goal.id):
                continue
            self.route[stage.id] = {node for path in nx.all_shortest_paths(graph, start, goal.id) for node in path}
            self.from_attackers[stage.id] = dict(nx.single_source_shortest_path_length(graph, start))
            self._watchers[stage.id] = zone_points(spec, Zone(stage.id, "attackers")) + zone_points(
                spec, Zone(stage.id, "capture")
            )

    def refusal(self, stage: Stage, area: Area, x: float, y: float) -> str | None:
        """Why a point may not hold a ring spawn, or None when it may.

        It must lie on the defenders' side: not in the objective's area (the capture room), not in
        an area the attackers cross, and in an area further from their spawn than the objective.
        No sight line may join it to the attackers' spawn zone or the capture zone, whose points
        come from the shared sight test.
        """
        route = self.route.get(stage.id)
        goal = objective_area(self.spec, stage)
        if route is None or goal is None:
            return None
        if area.id == goal.id:
            return "capture room"
        if area.id in route:
            return "attackers' route"
        distances = self.from_attackers[stage.id]
        if area.id in distances and distances[area.id] <= distances[goal.id]:
            return "attackers' side"
        if see_each_other(self.scene, self._watchers[stage.id], [(round(x), round(y), area.min[2])]) is not None:
            return "in sight"
        return None


def _covers(spec: Spec, area: Area) -> list[Box]:
    return [c.box for c in spec.cover if c.area == area.id]


def _ring_candidates(
    spec: Spec,
    stage: Stage,
    approaches: Approaches,
    previous: Point | None,
    *,
    min_radius: float = RING_MIN_RADIUS,
    max_radius: float = RING_RADIUS,
    by_area: dict[str, dict[str, int]] | None = None,
) -> tuple[list[Point], dict[str, int]]:
    """The floor cells a ring point of the stage may stand on, and how many cells each rule turned away.

    Every area is searched, the objective's own and its neighbours alike. A cell counts under the
    first rule that turns it away. `by_area`, when given, also collects those counts per area, leaving
    out the cells that only lie too far.
    """
    point = objective_point(stage)
    if point is None:
        return [], {}
    others = [p for s in spec.stages if s.id != stage.id and (p := objective_point(s)) is not None]
    cells: list[Point] = []
    refused = {
        "radius": 0,
        "capture zone": 0,
        "previous objective": 0,
        "other objective": 0,
        "capture room": 0,
        "attackers' route": 0,
        "attackers' side": 0,
        "in sight": 0,
    }
    for area in sorted(spec.areas, key=lambda a: a.id):
        blocks = _covers(spec, area) + ramp_boxes(spec).get(area.id, [])
        for x, y in clear_spawn_cells(area.box, area, blocks):
            cell = (x, y, area.min[2])
            rule: str | None
            if not min_radius <= distance(cell, point) <= max_radius:
                rule = "radius"
            elif in_capture_zone(stage, x, y):
                rule = "capture zone"
            elif previous is not None and distance(cell, previous) < CAPPED_DISTANCE:
                rule = "previous objective"
            elif any(distance(cell, other) <= RING_RADIUS for other in others):
                rule = "other objective"
            else:
                rule = approaches.refusal(stage, area, x, y)
            if rule is None:
                cells.append(cell)
                continue
            refused[rule] += 1
            if by_area is not None and rule != "radius":
                tally = by_area.setdefault(area.id, {})
                tally[rule] = tally.get(rule, 0) + 1
    return cells, refused


def _ring_search(
    spec: Spec,
    stage: Stage,
    approaches: Approaches,
    previous: Point | None,
    by_area: dict[str, dict[str, int]] | None = None,
) -> tuple[list[Point], dict[str, int]]:
    """The ring cells of the stage: the 300 to 400 unit search, then all floor within 400, then within 750.

    The widened search keeps every other rule (capture zone, spacing from other objectives, sight).
    """
    cells, refused = _ring_candidates(spec, stage, approaches, previous)
    if len(cells) >= RING_MIN_POINTS:
        return cells, refused
    cells, refused = _ring_candidates(spec, stage, approaches, previous, min_radius=RING_WIDE_MIN_RADIUS)
    if len(cells) >= RING_MIN_POINTS:
        return cells, refused
    return _ring_candidates(
        spec,
        stage,
        approaches,
        previous,
        min_radius=RING_WIDE_MIN_RADIUS,
        max_radius=RING_MAX_RADIUS,
        by_area=by_area,
    )


def _ring_cells(spec: Spec, stage: Stage, approaches: Approaches, previous: Point | None) -> list[Point]:
    return _ring_search(spec, stage, approaches, previous)[0]


def ring_shortages(spec: Spec) -> list[Finding]:
    """A finding for each stage with fewer than `RING_MIN_POINTS` floor cells a ring point may use.

    The spec then gives the respawn plugin no place to put bots, so the design has to change. The
    message says which rules turned the floor cells away, so the designer knows what to change.
    """
    approaches = Approaches(spec)
    findings: list[Finding] = []
    previous: Point | None = None
    for stage in spec.stages:
        point = objective_point(stage)
        if point is None:
            continue
        by_area: dict[str, dict[str, int]] = {}
        cells, refused = _ring_search(spec, stage, approaches, previous, by_area)
        if len(cells) < RING_MIN_POINTS:
            areas = "; ".join(
                f"area {name}: " + ", ".join(f"{n} {rule}" for rule, n in tally.items())
                for name, tally in sorted(by_area.items())
            )
            reasons = ", ".join(f"{n} {name}" for name, n in refused.items() if n)
            findings.append(
                Finding(
                    "ring-points-short",
                    (stage.id,),
                    f"stage {stage.id}: {len(cells)} floor cells around the objective can hold a ring spawn point, "
                    f"needs {RING_MIN_POINTS}. Floor cells turned away, by the first rule they break: "
                    f"{reasons or 'none'}. "
                    f"Floor within {RING_MAX_RADIUS} units, by area: {areas or 'none'}. "
                    f"Give an area on the defenders' side of the objective, "
                    f"off the attackers' route and out of their sight, floor within {RING_MAX_RADIUS} units "
                    f"of the objective.",
                )
            )
        previous = point
    return findings


def spawn_rings(spec: Spec) -> dict[str, list[Point]]:
    """The ring points of each stage, by stage ID: up to `RING_POINTS`, spread evenly around the objective."""
    approaches = Approaches(spec)
    rings: dict[str, list[Point]] = defaultdict(list)
    previous: Point | None = None
    for stage in spec.stages:
        point = objective_point(stage)
        if point is None:
            continue
        cells = _ring_cells(spec, stage, approaches, previous)
        cells.sort(key=lambda c: (atan2(c[1] - point[1], c[0] - point[0]), c))
        count = min(RING_POINTS, len(cells))
        rings[stage.id] = [cells[round(i * len(cells) / count)] for i in range(count)] if count else []
        previous = point
    return dict(rings)


def ring_problems(spec: Spec, points: list[tuple[Point, str, bool]]) -> list[str]:
    """Problems with the spawn points of a map against how the plugin picks them.

    `points` holds every `ins_spawnpoint` as its origin, its stage and whether it is a ring point
    (not a point of a team spawn zone). Each objective needs at least `RING_MIN_POINTS` ring
    points within `RING_MAX_RADIUS` of it, outside its capture zone and the capture room, off the
    attackers' route and side, out of their sight and `CAPPED_DISTANCE` from the previous objective. Points of other
    stages near an objective are only reported, by `cross_stage_warnings`.
    """
    approaches = Approaches(spec)
    problems: list[str] = []
    previous: Point | None = None
    for stage in spec.stages:
        center = objective_point(stage)
        if center is None:
            continue
        good = 0
        for origin, owner, ring in sorted(points):
            gap = distance(origin, center)
            if owner != stage.id or not ring:
                continue
            area = next((a for a in spec.areas if a.min[2] <= origin[2] <= a.box.max[2] and _contains(a, origin)), None)
            reasons = []
            if not RING_WIDE_MIN_RADIUS <= gap <= RING_MAX_RADIUS:
                reasons.append(f"{gap:.0f} units from the objective, more than {RING_MAX_RADIUS}")
            if in_capture_zone(stage, origin[0], origin[1]):
                reasons.append("inside the capture zone")
            if previous is not None and distance(origin, previous) < CAPPED_DISTANCE:
                reasons.append(f"less than {CAPPED_DISTANCE} units from the previous objective")
            why = approaches.refusal(stage, area, origin[0], origin[1]) if area is not None else "outside every area"
            if why is not None:
                reasons.append(
                    why if why == "in sight" else f"in the {why}" if why == "capture room" else f"on the {why}"
                )
            if reasons:
                problems.append(f"stage {stage.id}: ring spawn point at {origin} is " + ", ".join(reasons))
            else:
                good += 1
        if good < RING_MIN_POINTS:
            problems.append(
                f"stage {stage.id}: {good} usable ring spawn points around the objective, needs {RING_MIN_POINTS}"
            )
        previous = center
    return problems


def cross_stage_warnings(spec: Spec, points: list[tuple[Point, str, bool]]) -> list[str]:
    """Spawn points of another stage, in a ring or a spawn zone, within `RING_RADIUS` of an objective.

    The plugin may move bots to them, so they are worth a look, but a compact map cannot avoid them.
    """
    warnings: list[str] = []
    for stage in spec.stages:
        center = objective_point(stage)
        if center is None:
            continue
        for origin, owner, ring in sorted(points):
            gap = distance(origin, center)
            if owner != stage.id and gap <= RING_RADIUS:
                kind = "ring spawn point" if ring else "spawn point"
                warnings.append(
                    f"stage {stage.id}: a {kind} of stage {owner} at {origin} is {gap:.0f} "
                    f"units from the objective, inside the {RING_RADIUS} the respawn plugin searches"
                )
    return warnings


def _contains(area: Area, origin: Point) -> bool:
    return all(area.min[i] <= origin[i] <= area.box.max[i] for i in range(2))
