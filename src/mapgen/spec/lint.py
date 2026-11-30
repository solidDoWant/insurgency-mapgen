"""The spec linter: checks a spec before any geometry exists."""

from collections import deque
from pathlib import Path

import yaml

from mapgen.spec.model import GRID, Area, Box, Finding, Spec, Stage, parse_spec

MIN_DOOR_WIDTH = 48
MIN_DOOR_HEIGHT = 96
MIN_WINDOW_HEIGHT = 48
MIN_ROOM_HEIGHT = 96
MIN_CAPTURE_SIZE = 128
MIN_ATTACKERS = 8
MIN_DEFENDERS = 16
SPAWN_SPACING = 48
SPAWN_CLEARANCE = 8
MAX_SLOPE = 1  # rise over run; 45 degrees


def _overlap(a: Box, b: Box, axis: int) -> tuple[int, int]:
    return max(a.min[axis], b.min[axis]), min(a.max[axis], b.max[axis])


def _intersects(a: Box, b: Box) -> bool:
    return all(lo < hi for lo, hi in (_overlap(a, b, axis) for axis in range(3)))


def _inside(inner: Box, outer: Box) -> bool:
    return all(outer.min[i] <= inner.min[i] and inner.max[i] <= outer.max[i] for i in range(3))


def _shared_wall(a: Box, b: Box) -> tuple[int, int, int, int] | None:
    """The wall two touching boxes share: (axis along the wall, start, length, height), or None."""
    for normal, along in ((0, 1), (1, 0)):
        if a.max[normal] == b.min[normal] or b.max[normal] == a.min[normal]:
            low, high = _overlap(a, b, along)
            z_low, z_high = _overlap(a, b, 2)
            if low < high and z_low < z_high:
                return along, low, high - low, z_high - z_low
    return None


def _find(findings: list[Finding], code: str, ids: tuple[str, ...], message: str) -> None:
    findings.append(Finding(code, ids, message))


def _check_overlaps(spec: Spec, findings: list[Finding]) -> None:
    ordered = sorted(spec.areas, key=lambda area: area.id)
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            if _intersects(first.box, second.box):
                _find(findings, "overlapping-areas", (first.id, second.id), f"areas {first.id} and {second.id} overlap")


def _check_openings(spec: Spec, findings: list[Finding]) -> None:
    areas = {area.id: area for area in spec.areas}
    for opening in spec.openings:
        missing = [name for name in opening.between if name not in areas]
        if missing:
            _find(
                findings,
                "unknown-reference",
                (opening.id, *missing),
                f"opening {opening.id} names unknown area {missing[0]}",
            )
            continue
        first, second = (areas[name].box for name in opening.between)
        ids = (opening.id, *opening.between)
        wall = _shared_wall(first, second)
        if wall is None:
            _find(findings, "opening-not-on-shared-wall", ids, f"the areas of opening {opening.id} share no wall")
            continue
        _, _, length, height = wall
        if opening.offset < 0 or opening.offset + opening.width > length:
            _find(
                findings,
                "opening-too-wide",
                ids,
                f"opening {opening.id} (offset {opening.offset}, width {opening.width}) exceeds the {length}-wide wall",
            )
        top = opening.sill + opening.height if opening.kind == "window" else opening.height
        if top > height:
            _find(
                findings, "opening-too-tall", ids, f"opening {opening.id} reaches {top}, above the {height}-high wall"
            )


def _check_cover(spec: Spec, findings: list[Finding]) -> None:
    areas = {area.id: area for area in spec.areas}
    for cover in spec.cover:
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


def _check_ramps(spec: Spec, findings: list[Finding]) -> None:
    areas = {area.id: area for area in spec.areas}
    openings = {opening.id: opening for opening in spec.openings}
    for ramp in spec.ramps:
        opening = openings.get(ramp.opening)
        if opening is None:
            _find(
                findings,
                "unknown-reference",
                (ramp.id, ramp.opening),
                f"ramp {ramp.id} names unknown opening {ramp.opening}",
            )
            continue
        if any(name not in areas for name in opening.between):
            continue
        rise = abs(areas[opening.between[0]].box.min[2] - areas[opening.between[1]].box.min[2])
        ids = (ramp.id, *opening.between)
        if rise == 0:
            _find(findings, "ramp-without-height-change", ids, f"ramp {ramp.id} joins areas with the same floor height")
        elif ramp.run <= 0 or rise > ramp.run * MAX_SLOPE:
            _find(
                findings,
                "ramp-too-steep",
                ids,
                f"ramp {ramp.id} rises {rise} over a run of {ramp.run}: over 45 degrees",
            )


def _structure(spec: Spec, findings: list[Finding]) -> None:
    _check_overlaps(spec, findings)
    _check_openings(spec, findings)
    _check_cover(spec, findings)
    _check_ramps(spec, findings)


def _player_fit(spec: Spec, findings: list[Finding]) -> None:
    for area in spec.areas:
        if area.kind == "room" and area.box.size[2] < MIN_ROOM_HEIGHT:
            findings.append(
                Finding(
                    "room-too-low", (area.id,), f"room {area.id} is {area.box.size[2]} high, under {MIN_ROOM_HEIGHT}"
                )
            )
    for opening in spec.openings:
        if opening.kind == "door" and (opening.width < MIN_DOOR_WIDTH or opening.height < MIN_DOOR_HEIGHT):
            findings.append(
                Finding(
                    "door-too-small",
                    (opening.id,),
                    f"door {opening.id} ({opening.width} x {opening.height}) is too small",
                )
            )
        if opening.kind == "window" and opening.height < MIN_WINDOW_HEIGHT:
            findings.append(
                Finding(
                    "window-too-small",
                    (opening.id,),
                    f"window {opening.id} is {opening.height} high, under {MIN_WINDOW_HEIGHT}",
                )
            )


def _containing_area(spec: Spec, point: tuple[float, float, float]) -> Area | None:
    for area in sorted(spec.areas, key=lambda a: a.id):
        box = area.box
        if all(box.min[i] <= point[i] <= box.max[i] for i in range(3)):
            return area
    return None


def _graph(spec: Spec) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {area.id: set() for area in spec.areas}
    for opening in spec.openings:
        first, second = opening.between
        if opening.kind != "window" and first in graph and second in graph:
            graph[first].add(second)
            graph[second].add(first)
    return graph


def _reachable(graph: dict[str, set[str]], start: str) -> set[str]:
    seen = {start}
    queue = deque([start])
    while queue:
        for neighbour in sorted(graph[queue.popleft()]):
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append(neighbour)
    return seen


def _spawn_capacity(zone: Box) -> int:
    """How many spawn points fit in a zone at the spacing, keeping the clearance from its edge."""
    count = 1
    for size in zone.size[:2]:
        count *= (size - 2 * SPAWN_CLEARANCE) // SPAWN_SPACING + 1 if size > 2 * SPAWN_CLEARANCE else 0
    return count


def _objective_area(spec: Spec, stage: Stage, findings: list[Finding]) -> Area | None:
    """The area holding a stage's objective, with the zone-size and placement findings."""
    objective = stage.objective
    ids = (stage.id,)
    if objective is None:
        return None
    if objective.zone is not None:
        zone = objective.zone
        if zone.size[0] < MIN_CAPTURE_SIZE or zone.size[1] < MIN_CAPTURE_SIZE:
            _find(
                findings,
                "capture-zone-too-small",
                ids,
                f"capture zone of stage {stage.id} is {zone.size[0]} x {zone.size[1]}, minimum {MIN_CAPTURE_SIZE}",
            )
        centre = (zone.min[0] + zone.size[0] / 2, zone.min[1] + zone.size[1] / 2, zone.min[2] + zone.size[2] / 2)
        found = _containing_area(spec, centre)
    elif objective.position is not None:
        x, y, z = objective.position
        found = _containing_area(spec, (float(x), float(y), float(z)))
    else:
        return None
    if found is None:
        _find(findings, "objective-outside-area", ids, f"the objective of stage {stage.id} is not inside any area")
    return found


def _check_spawn(
    spec: Spec, stage: Stage, label: str, *, goal: Area | None, graph: dict[str, set[str]], findings: list[Finding]
) -> None:
    spawn = stage.attackers if label == "attackers" else stage.defenders
    minimum = MIN_ATTACKERS if label == "attackers" else MIN_DEFENDERS
    if spawn is None:
        return
    area = next((candidate for candidate in spec.areas if candidate.id == spawn.area), None)
    if area is None:
        _find(
            findings,
            "unknown-reference",
            (stage.id, spawn.area),
            f"stage {stage.id} {label} spawn names unknown area {spawn.area}",
        )
        return
    if not _inside(spawn.zone, area.box):
        _find(
            findings,
            "spawn-zone-outside-area",
            (stage.id, spawn.area),
            f"{label} spawn zone of stage {stage.id} is not inside area {spawn.area}",
        )
    if spawn.points < minimum:
        _find(
            findings,
            "too-few-spawn-points",
            (stage.id,),
            f"stage {stage.id} has {spawn.points} {label} points, needs {minimum}",
        )
    capacity = _spawn_capacity(spawn.zone)
    if spawn.points > capacity:
        _find(
            findings,
            "spawn-zone-too-small",
            (stage.id,),
            f"{label} zone of stage {stage.id} holds {capacity} points, needs {spawn.points}",
        )
    if goal is not None and goal.id not in _reachable(graph, area.id):
        _find(
            findings,
            "unreachable-objective",
            (stage.id, spawn.area, goal.id),
            f"{label} spawn area {spawn.area} of stage {stage.id} cannot reach area {goal.id}",
        )


def _objectives(spec: Spec, findings: list[Finding]) -> None:
    if len(spec.stages) < 2:
        _find(
            findings,
            "too-few-stages",
            tuple(stage.id for stage in spec.stages),
            f"a map needs at least 2 stages, found {len(spec.stages)}",
        )
    graph = _graph(spec)
    for stage in spec.stages:
        if stage.objective is None:
            _find(findings, "missing-objective", (stage.id,), f"stage {stage.id} has no objective")
        if stage.attackers is None or stage.defenders is None:
            _find(
                findings,
                "missing-spawn",
                (stage.id,),
                f"stage {stage.id} needs both an attackers and a defenders spawn",
            )
        goal = _objective_area(spec, stage, findings)
        _check_spawn(spec, stage, "attackers", goal=goal, graph=graph, findings=findings)
        _check_spawn(spec, stage, "defenders", goal=goal, graph=graph, findings=findings)


def lint_spec(spec: Spec) -> list[Finding]:
    """Findings for a parsed spec that the reader could not see."""
    findings: list[Finding] = []
    _structure(spec, findings)
    _player_fit(spec, findings)
    _objectives(spec, findings)
    return findings


def lint_data(data: object) -> list[Finding]:
    spec, findings = parse_spec(data)
    if spec is not None:
        findings.extend(lint_spec(spec))
    return sorted(set(findings))


def lint_text(text: str) -> list[Finding]:
    """Lint a spec held as YAML text."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        return [Finding("bad-yaml", (), str(error).replace("\n", " "))]
    return lint_data(data)


def lint_file(path: Path) -> list[Finding]:
    return lint_text(path.read_text(encoding="utf-8"))


__all__ = ["GRID", "Finding", "lint_data", "lint_file", "lint_spec", "lint_text"]
