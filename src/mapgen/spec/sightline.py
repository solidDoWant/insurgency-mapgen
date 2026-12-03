"""Line of sight between a spawn zone and the other team's spawn zone or the capture zone.

A player must never see the other team's spawn, nor a spawn the capture zone. The test works on the spec's
geometry: free space is the inside of every area plus the opening cut through each shared wall;
everything else (wall slabs, floors, ceilings) blocks. Cover blocks only when it reaches its area's
ceiling. Sample points, eye heights and the ray step are fixed, so the same spec gives the same rays.

Zones in play. A stage has its attackers' zone, its defenders' zone and the capture zone. The map
script names one `spawnzone_<n>` per stage, enabling both teams' zones of the stage together. When
the attackers capture a point the script moves on to the next stage, so during the counterattack
that follows, the attackers respawn in the next stage's attackers' zone while the defenders still
come from the captured stage's defenders' zone. The next attackers' zone normally lies at the
captured point, so the capture zone is not paired with it. The last stage has no next zone:
its counterattack uses the stage's own zones and adds no pair.
"""

from dataclasses import dataclass

import numpy as np

from mapgen.spec.lint import _place_openings, objective_area, ramp_boxes, spawn_cells, written_capture_zone
from mapgen.spec.model import Box, Finding, Spec, Stage
from mapgen.spec.rays import Point, grid_axis, spread_points, zone_pairs, zone_rays

# A wall slab is 16 thick; stepping by 8 cannot jump over one.
RAY_STEP = 8
SAMPLE_INSET = 0


@dataclass(frozen=True, order=True)
class Zone:
    """One zone in a pair: which stage it belongs to and its role (`attackers`, `defenders`, `capture`)."""

    stage: str
    role: str


@dataclass(frozen=True, order=True)
class Sight:
    """A pair of zones with a clear line between them, and one ray that gets through."""

    stage: str
    counterattack: bool
    first: Zone
    second: Zone
    ray: tuple[Point, Point]


def _capture_points(spec: Spec, stage: Stage) -> list[Point]:
    goal = stage.objective
    if goal is None:
        return []
    if goal.zone is None:
        return [goal.position] if goal.position is not None else []
    area = objective_area(spec, stage)
    floor = area.min[2] if area is not None else goal.zone.min[2]
    # The zone as built, which the map's own sightline check sees, not the smaller one in the spec.
    zone = goal.zone
    if area is not None:
        zone = written_capture_zone(zone, area, [c.box for c in spec.cover if c.area == area.id])
    return spread_points(_samples(zone, floor, area.box if area is not None else None))


def _samples(zone: Box, floor: int, within: Box | None = None) -> list[Point]:
    """Sample points of a zone, kept inside `within` so a zone far outside its area costs no more rays."""
    axes = []
    for axis in range(2):
        low, high = zone.min[axis] + SAMPLE_INSET, zone.max[axis] - SAMPLE_INSET
        if within is not None:
            low, high = max(low, within.min[axis]), min(high, within.max[axis])
        if high <= low:
            low = high = (zone.min[axis] + zone.max[axis]) // 2
            if within is not None:
                low = high = min(max(low, within.min[axis]), within.max[axis])
        axes.append(grid_axis(low, high))
    return [(x, y, floor) for x in axes[0] for y in axes[1]]


def _clip(zone: Box, within: Box) -> Box | None:
    low = [max(zone.min[i], within.min[i]) for i in range(3)]
    high = [min(zone.max[i], within.max[i]) for i in range(3)]
    if any(h < lo for lo, h in zip(low, high, strict=True)):
        return None
    return Box(min=(low[0], low[1], low[2]), size=(high[0] - low[0], high[1] - low[1], high[2] - low[2]))


def _spawn_points(spec: Spec, stage: Stage, role: str) -> list[Point]:
    """The spawn points the build lays in the zone, spread as the compiled check spreads them."""
    spawn = stage.attackers if role == "attackers" else stage.defenders
    if spawn is None:
        return []
    area = next((a for a in spec.areas if a.id == spawn.area), None)
    if area is None:
        return _samples(spawn.zone, spawn.zone.min[2])
    covers = [c.box for c in spec.cover if c.area == area.id] + ramp_boxes(spec).get(area.id, [])
    # Cells outside the area are never clear, so a zone far larger than its area costs no more cells.
    inside = _clip(spawn.zone, area.box)
    cells = spawn_cells(inside, area, covers, spawn.points) if inside is not None else []
    return spread_points([(x, y, area.min[2]) for x, y in cells])


def zone_points(spec: Spec, zone: Zone) -> list[Point]:
    """The fixed floor sample points of a zone."""
    stage = next(s for s in spec.stages if s.id == zone.stage)
    if zone.role == "capture":
        return _capture_points(spec, stage)
    return _spawn_points(spec, stage, zone.role)


def _opening_boxes(spec: Spec) -> dict[str, tuple[int, ...]]:
    """The free space cut through the wall by each opening, as (min x, y, z, max x, y, z), by opening ID."""
    boxes: dict[str, tuple[int, ...]] = {}
    for ident, item in _place_openings(spec, []).items():
        opening, wall = item.opening, item.wall
        low_area, high_area = sorted(item.areas, key=lambda a: a.min[wall.normal])
        lo = [0, 0, 0]
        hi = [0, 0, 0]
        lo[wall.normal], hi[wall.normal] = low_area.box.max[wall.normal], high_area.min[wall.normal]
        lo[wall.along] = wall.start + opening.offset
        hi[wall.along] = lo[wall.along] + opening.width
        lo[2] = item.bottom + (opening.sill or 0)
        hi[2] = item.top
        boxes[ident] = (*lo, *hi)
    return boxes


def openings_on_ray(spec: Spec, ray: tuple[Point, Point]) -> list[str]:
    """The IDs, sorted, of the openings a ray passes through."""
    a = np.array(ray[0], dtype=np.float64)
    b = np.array(ray[1], dtype=np.float64)
    steps = max(1, int(np.ceil(np.linalg.norm(b - a) / RAY_STEP)))
    points = a + (b - a) * np.linspace(0.0, 1.0, steps + 1)[:, None]
    boxes = _opening_boxes(spec)
    return sorted(i for i, box in boxes.items() if _covered(points, np.array([box], dtype=np.int64)).any())


class Scene:
    """The free space and the ceiling-high blockers of a spec, as boxes for a vectorised ray test."""

    def __init__(self, spec: Spec) -> None:
        free: list[tuple[int, ...]] = [(*a.box.min, *a.box.max) for a in spec.areas]
        free.extend(_opening_boxes(spec).values())
        blockers = []
        areas = {a.id: a for a in spec.areas}
        for cover in spec.cover:
            area = areas.get(cover.area)
            if area is not None and cover.box.max[2] >= area.box.max[2]:
                blockers.append((*cover.box.min, *cover.box.max))
        self.free = np.array(free, dtype=np.int64).reshape(-1, 6)
        self.blockers = np.array(blockers, dtype=np.int64).reshape(-1, 6)

    def clear(self, start: Point, end: Point) -> bool:
        """Whether a straight ray between two points stays in free space and misses every blocker."""
        a = np.array(start, dtype=np.float64)
        b = np.array(end, dtype=np.float64)
        steps = max(1, int(np.ceil(np.linalg.norm(b - a) / RAY_STEP)))
        t = np.linspace(0.0, 1.0, steps + 1)[:, None]
        points = a + (b - a) * t
        if not _covered(points, self.free).all():
            return False
        return not _covered(points, self.blockers).any()

    def first_clear(self, rays: list[tuple[Point, Point]]) -> int | None:
        """The index of the first ray that `clear` accepts.

        Rays are tested in growing batches, so a pair that sees early costs few rays and a blocked pair
        costs a handful of array passes.
        """
        done, size = 0, 4
        while done < len(rays):
            batch = rays[done : done + size]
            found = self._first_clear_in(batch)
            if found is not None:
                return done + found
            done += len(batch)
            size *= 4
        return None

    def _first_clear_in(self, rays: list[tuple[Point, Point]]) -> int | None:
        starts = np.array([r[0] for r in rays], dtype=np.float64)
        ends = np.array([r[1] for r in rays], dtype=np.float64)
        steps = np.maximum(1, np.ceil(np.linalg.norm(ends - starts, axis=1) / RAY_STEP).astype(np.int64))
        counts = steps + 1
        owner = np.repeat(np.arange(len(rays)), counts)
        first = np.cumsum(counts) - counts
        index = np.arange(len(owner)) - first[owner]
        # Same points as np.linspace(0, 1, steps + 1) per ray.
        t = (index / steps[owner].astype(np.float64))[:, None]
        points = starts[owner] + (ends[owner] - starts[owner]) * t
        bad = _uncovered(points, self.free) | _covered(points, self.blockers)
        blocked = np.zeros(len(rays), dtype=bool)
        blocked[owner[bad]] = True
        clear = np.flatnonzero(~blocked)
        return int(clear[0]) if len(clear) else None


def _uncovered(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Per point: whether it lies outside every box. Points already inside a box drop out of later tests."""
    outside = np.ones(len(points), dtype=bool)
    left = np.arange(len(points))
    for lx, ly, lz, hx, hy, hz in boxes.tolist():
        if len(left) == 0:
            break
        x, y, z = points[left, 0], points[left, 1], points[left, 2]
        inside = (x >= lx) & (x <= hx) & (y >= ly) & (y <= hy) & (z >= lz) & (z <= hz)
        outside[left[inside]] = False
        left = left[~inside]
    return outside


def _covered(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Per point: whether it lies inside (or on the face of) any box."""
    covered = np.zeros(len(points), dtype=bool)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    for lx, ly, lz, hx, hy, hz in boxes.tolist():
        covered |= (x >= lx) & (x <= hx) & (y >= ly) & (y <= hy) & (z >= lz) & (z <= hz)
    return covered


def see_each_other(scene: Scene, first: list[Point], second: list[Point]) -> tuple[Point, Point] | None:
    """The first ray (standing, zone top, crouched; sample pairs in order) that gets through, or None."""
    rays = [((int(a[0]), int(a[1]), int(a[2])), (int(b[0]), int(b[1]), int(b[2]))) for a, b in zone_rays(first, second)]
    found = scene.first_clear(rays)
    return None if found is None else rays[found]


def _pairs(spec: Spec) -> list[tuple[str, bool, Zone, Zone]]:
    ids = [stage.id for stage in spec.stages]
    return [
        (ids[i], counter, Zone(ids[x[0]], x[1]), Zone(ids[y[0]], y[1])) for i, counter, x, y in zone_pairs(len(ids))
    ]


_CACHE: dict[str, tuple[Sight, ...]] = {}
CACHE_LIMIT = 64


def sightlines(spec: Spec) -> list[Sight]:
    """Every pair of zones, in every stage and counterattack, that see each other.

    The solver and the lint ask about the same spec many times, so the answer is kept by the spec's JSON.
    """
    key = spec.model_dump_json()
    if key not in _CACHE:
        if len(_CACHE) >= CACHE_LIMIT:
            _CACHE.clear()
        _CACHE[key] = tuple(_sightlines(spec))
    return list(_CACHE[key])


def _sightlines(spec: Spec) -> list[Sight]:
    scene = Scene(spec)
    found = []
    for stage_id, counter, first, second in _pairs(spec):
        ray = see_each_other(scene, zone_points(spec, first), zone_points(spec, second))
        if ray is not None:
            found.append(Sight(stage_id, counter, first, second, ray))
    return sorted(found)


def _area_of(spec: Spec, zone: Zone) -> str:
    stage = next(s for s in spec.stages if s.id == zone.stage)
    if zone.role == "capture":
        area = objective_area(spec, stage)
        return area.id if area is not None else zone.stage
    spawn = stage.attackers if zone.role == "attackers" else stage.defenders
    return spawn.area if spawn is not None else zone.stage


def _label(zone: Zone, stage_id: str) -> str:
    suffix = "" if zone.stage == stage_id else f" of stage {zone.stage}"
    return ("capture zone" if zone.role == "capture" else f"{zone.role} spawn zone") + suffix


def sightline_findings(spec: Spec) -> list[Finding]:
    """One `spawn-sightline` finding per seeing pair, naming the stage or counterattack, both zones and a ray."""
    findings = []
    for sight in sightlines(spec):
        phase = f"the counterattack after stage {sight.stage}" if sight.counterattack else f"stage {sight.stage}"
        ids = (sight.stage, _area_of(spec, sight.first), _area_of(spec, sight.second))
        start, end = sight.ray
        findings.append(
            Finding(
                "spawn-sightline",
                ids,
                f"in {phase} the {_label(sight.first, sight.stage)} and the {_label(sight.second, sight.stage)} "
                f"see each other: the ray from {start} to {end} is not blocked",
            )
        )
    return findings


__all__ = [
    "Scene",
    "Sight",
    "Zone",
    "openings_on_ray",
    "see_each_other",
    "sightline_findings",
    "sightlines",
    "zone_points",
]
