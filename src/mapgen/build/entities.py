"""The point and brush entities of a built map: lights, viewpoint, spawn zones and points, capture zones.

Every entity carries a `mapgen_id` key naming the spec element that produced it. Caches are not
written here: the map script places them. Each cache gets an `env_explosion` just above it, so the
scripted objective check can destroy the cache from the console: the cache takes no bullet damage
and refuses every input that would break it.
"""

from collections.abc import Callable

from srctools.vmf import VMF, Entity, Solid

from mapgen.spec.lint import SPAWN_ANCHOR, objective_area, ramp_boxes, spawn_cells, written_capture_zone
from mapgen.spec.model import Area, Box, Spec, Stage
from mapgen.spec.ring import RING_KEY, spawn_rings

SECURITY = 2
INSURGENTS = 3
MAP_ID = "map"
SPAWNZONE_FLAGS = 2
SPAWNPOINT_FLAGS = 1
# The stock coop maps set this model on every spawn point, by team.
SPAWN_MODELS = {SECURITY: "models/characters/security_light.mdl", INSURGENTS: "models/characters/insurgent_light.mdl"}
CAPTURE_FLAGS = 4097
LIGHT_DROP = 32
ROOM_LIGHT_DROP = 16
# The most common indoor `light` value in the stock maps (warm white, brightness 50).
ROOM_LIGHT = "238 227 196 50"
VIEW_DROP = 16
VIEW_ANGLES = "60 45 0"
# The explosion that destroys a cache: this far above the cache's origin, with this magnitude.
EXPLOSION_LIFT = 24
EXPLOSION_MAGNITUDE = 500
# Without the Repeatable flag an env_explosion removes itself after its first Explode.
EXPLOSION_REPEATABLE = 2

BrushMaker = Callable[[tuple[int, int, int], tuple[int, int, int]], Solid]


def spawnzone_name(index: int) -> str:
    """The spawn zone name of stage `index` (0-based), as the map script lists it."""
    return f"spawnzone_{index + 1}"


def explosion_name(stage_id: str) -> str:
    """The targetname of the `env_explosion` that destroys the cache of stage `stage_id`."""
    return f"boom_{stage_id}"


def _vec(x: float, y: float, z: float) -> str:
    return f"{x:g} {y:g} {z:g}"


def _center(box: Box) -> tuple[float, float]:
    return box.min[0] + box.size[0] / 2, box.min[1] + box.size[1] / 2


def _top(area: Area, sky_height: int) -> int:
    return area.box.max[2] if area.kind == "room" else sky_height


def _ent(vmf: VMF, classname: str, mapgen_id: str, **keys: str) -> Entity:
    ent = vmf.create_ent(classname, mapgen_id=mapgen_id, **keys)
    return ent


def _environment(vmf: VMF, spec: Spec, area: Area) -> None:
    light = spec.map.light
    x, y = _center(area.box)
    origin = _vec(x, y, _top(area, spec.map.sky_height) - LIGHT_DROP)
    angles = f"0 {light.yaw} 0"
    _ent(
        vmf,
        "light_environment",
        MAP_ID,
        origin=origin,
        angles=angles,
        pitch=str(light.pitch),
        _light=f"255 255 255 {light.brightness}",
        _ambient="136 145 155 225",
        _lightscaleHDR="1",
        _AmbientScaleHDR="1",
        SunSpreadAngle="0",
    )
    _ent(
        vmf,
        "env_sun",
        MAP_ID,
        origin=_vec(x + 32, y, _top(area, spec.map.sky_height) - LIGHT_DROP),
        angles=angles,
        pitch=str(light.pitch),
        use_angles="1",
        size="16",
        rendercolor="255 245 217",
    )


def _zone_brush(vmf: VMF, make: BrushMaker, classname: str, stage: Stage, zone: Box, **keys: str) -> Entity:
    ent = _ent(vmf, classname, stage.id, **keys)
    ent.solids.append(make(zone.min, zone.max))
    return ent


def _zone_over_points(zone: Box, area: Area, cells: list[tuple[int, int]]) -> Box:
    """The spawn zone as written: the spec's zone grown to hold every spawn point, computed from the final points.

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


def _spawn(
    vmf: VMF, make: BrushMaker, spec: Spec, index: int, stage: Stage, *, team: int
) -> tuple[int, int, int] | None:
    spawn = stage.attackers if team == SECURITY else stage.defenders
    assert spawn is not None
    area = next(a for a in spec.areas if a.id == spawn.area)
    name = spawnzone_name(index)
    covers = [c.box for c in spec.cover if c.area == area.id] + ramp_boxes(spec).get(area.id, [])
    cells = spawn_cells(spawn.zone, area, covers, spawn.points)
    _zone_brush(
        vmf,
        make,
        "ins_spawnzone",
        stage,
        _zone_over_points(spawn.zone, area, cells),
        targetname=name,
        TeamNum=str(team),
        StartDisabled="1",
        spawnflags=str(SPAWNZONE_FLAGS),
    )
    for x, y in cells:
        _ent(
            vmf,
            "ins_spawnpoint",
            stage.id,
            origin=_vec(x, y, area.min[2]),
            angles="0 0 0",
            model=SPAWN_MODELS[team],
            TeamNum=str(team),
            StartDisabled="0",
            spawnflags=str(SPAWNPOINT_FLAGS),
        )
    return (cells[0][0], cells[0][1], area.min[2]) if cells else None


def add_entities(vmf: VMF, spec: Spec, make: BrushMaker) -> None:
    """Adds every entity of the spec to the VMF, in a fixed order."""
    areas = sorted(spec.areas, key=lambda a: a.id)
    if not areas or not spec.stages:
        return
    home = next((a for a in areas if a.kind == "yard"), areas[0])
    _environment(vmf, spec, home)
    for area in areas:
        if area.kind == "room":
            x, y = _center(area.box)
            _ent(vmf, "light", area.id, origin=_vec(x, y, area.box.max[2] - ROOM_LIGHT_DROP), _light=ROOM_LIGHT)
    first_start: tuple[int, int, int] | None = None
    for stage_id, ring in spawn_rings(spec).items():
        for x, y, z in ring:
            _ent(
                vmf,
                "ins_spawnpoint",
                stage_id,
                origin=_vec(x, y, z),
                angles="0 0 0",
                model=SPAWN_MODELS[INSURGENTS],
                TeamNum=str(INSURGENTS),
                StartDisabled="0",
                spawnflags=str(SPAWNPOINT_FLAGS),
                **{RING_KEY: stage_id},
            )
    for index, stage in enumerate(spec.stages):
        if stage.attackers is None or stage.defenders is None:
            continue
        for team in (SECURITY, INSURGENTS):
            start = _spawn(vmf, make, spec, index, stage, team=team)
            if team == SECURITY and first_start is None:
                first_start = start
        goal = stage.objective
        if goal is not None and goal.kind == "capture" and goal.zone is not None:
            x, y = _center(goal.zone)
            floor = goal.zone.min[2]
            written = goal.zone
            guarded = objective_area(spec, stage)
            if guarded is not None:
                written = written_capture_zone(goal.zone, guarded)
            _ent(
                vmf,
                "point_controlpoint",
                stage.id,
                origin=_vec(x, y, floor + 64),
                targetname=stage.id,
                default_owner="0",
            )
            _zone_brush(
                vmf,
                make,
                "trigger_capture_zone",
                stage,
                written,
                targetname=f"capture_{stage.id}",
                controlpoint=stage.id,
                StartDisabled="0",
                spawnflags=str(CAPTURE_FLAGS),
            )
        if goal is not None and goal.kind == "cache" and goal.position is not None:
            x, y, z = goal.position
            _ent(
                vmf,
                "env_explosion",
                stage.id,
                origin=_vec(x, y, z + EXPLOSION_LIFT),
                targetname=explosion_name(stage.id),
                iMagnitude=str(EXPLOSION_MAGNITUDE),
                spawnflags=str(EXPLOSION_REPEATABLE),
            )
    first = spec.stages[0].attackers
    start_area = next((a for a in areas if first is not None and a.id == first.area), home)
    x, y = _center(start_area.box)
    _ent(
        vmf,
        "ins_viewpoint",
        MAP_ID,
        origin=_vec(x, y, _top(start_area, spec.map.sky_height) - VIEW_DROP),
        angles=VIEW_ANGLES,
    )
    x0, y0, z0 = first_start if first_start is not None else (x, y, start_area.min[2])
    _ent(vmf, "info_player_start", MAP_ID, origin=_vec(x0, y0, z0), angles="0 0 0")
