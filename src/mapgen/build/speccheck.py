"""Checks the written VMF and map script against the spec, before a build is sent.

The entities are read back from the text that would be compiled (srctools for the VMF,
`parse_map_script` for the script), not taken from the writers' in-memory model. A writer
bug that turns a capture stage into a cache then ends the run here, not after the compile.
"""

from __future__ import annotations

import math

from srctools import Keyvalues, Vec
from srctools.vmf import VMF, Entity

from mapgen.build.layout import floor_under, grounded
from mapgen.build.remote import RemoteBuildError
from mapgen.build.sky import SHIPPED_SKIES
from mapgen.model.mapscript import MapScript, MapScriptError, ScriptEntity, parse_map_script
from mapgen.spec.lint import CAPTURE_REACH, SPAWN_SPACING
from mapgen.spec.model import Spec
from mapgen.spec.ring import RING_KEY, cross_stage_warnings, ring_problems

MISMATCH_KIND = "written_map_mismatch"
SKY_TEXTURE = "tools/toolsskybox"
CEILING_SAMPLES = 5


class SpecMismatch(RemoteBuildError):
    """The written VMF or map script does not give what the spec says. A new revision cannot fix it."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("the written map does not match the spec: " + "; ".join(problems))


def _kind_found(zone: bool, caches: int) -> str:
    if caches:
        return "cache" if not zone else "capture and cache"
    return "capture" if zone else "nothing"


def _zone_height_problems(spec: Spec, stage_id: str, vmf_ents: list[Entity]) -> list[str]:
    """Problems with where the written capture zone of a stage sits above its floor.

    The nav check finds a zone's areas at `CAPTURE_REACH` above the floor, so a brush that
    does not span that height covers no nav area.
    """
    problems: list[str] = []
    for ent in vmf_ents:
        if ent["classname"] != "trigger_capture_zone" or ent["controlpoint"] != stage_id:
            continue
        for solid in ent.solids:
            low, high = solid.get_bbox()
            floors = [
                a.min[2]
                for a in spec.areas
                if all(a.min[i] <= low[i] and high[i] <= a.min[i] + a.size[i] for i in range(2))
                and a.min[2] <= low[2] <= a.min[2] + a.size[2]
            ]
            if floors and not any(low.z <= floor + CAPTURE_REACH <= high.z for floor in floors):
                problems.append(
                    f"stage {stage_id}: the written capture zone spans z {low.z:g} to {high.z:g}, "
                    f"which misses {CAPTURE_REACH} units above the floor ({floors[0]}), so it covers no nav area"
                )
    return problems


def _spawn_points(vmf_ents: list[Entity]) -> list[tuple[tuple[int, int, int], str, bool]]:
    """Every written spawn point: its origin, its stage and whether it is a ring point."""
    found = []
    for ent in vmf_ents:
        if ent["classname"] == "ins_spawnpoint":
            x, y, z = (round(n) for n in Vec.from_str(ent["origin"]))
            found.append(((x, y, z), ent[RING_KEY] or ent["mapgen_id"], bool(ent[RING_KEY])))
    return found


def _floating_problems(spec: Spec, vmf: VMF, script: MapScript, vmf_ents: list[Entity]) -> list[str]:
    """Cover blocks and caches that do not rest on the floor of their area."""
    problems: list[str] = []
    boxes = {(tuple(low), tuple(high)) for low, high in (solid.get_bbox() for solid in vmf.brushes)}
    areas = {area.id: area for area in spec.areas}
    for cover in spec.cover:
        area = areas.get(cover.area)
        if area is None:
            continue
        floor = area.min[2]
        want = (
            (float(cover.min[0]), float(cover.min[1]), float(floor)),
            (float(cover.box.max[0]), float(cover.box.max[1]), float(floor + cover.size[2])),
        )
        if want not in boxes:
            problems.append(f"cover {cover.id} does not rest on the floor of {area.id} (z {floor})")
    origins: list[tuple[str, tuple[float, float, float]]] = [
        (e.get("ControlPoint") or "", e.origin)
        for e in script.entities
        if e.classname.lower() == "obj_weapon_cache" and e.origin is not None
    ]
    origins += [
        (e["ControlPoint"], (origin.x, origin.y, origin.z))
        for e in vmf_ents
        if e["classname"] == "obj_weapon_cache"
        for origin in [Vec.from_str(e["origin"])]
    ]
    for stage_id, (x, y, z) in origins:
        found = floor_under(spec, x, y, z)
        if found is not None and z != found:
            problems.append(f"stage {stage_id}: the cache is at z {z:g}, not on the floor of its area (z {found})")
    return problems


def _zone_wall_problems(spec: Spec, stage_id: str, vmf_ents: list[Entity]) -> list[str]:
    """Problems with a written capture zone that is not inside one area, so a wall cuts through it."""
    problems: list[str] = []
    for ent in vmf_ents:
        if ent["classname"] != "trigger_capture_zone" or ent["controlpoint"] != stage_id:
            continue
        for solid in ent.solids:
            low, high = solid.get_bbox()
            if not any(
                all(a.min[i] <= low[i] and high[i] <= a.min[i] + a.size[i] for i in range(3)) for a in spec.areas
            ):
                problems.append(
                    f"stage {stage_id}: the written capture zone crosses a wall (it is not inside one area)"
                )
    return problems


def _security_zone_problems(spec: Spec, script: MapScript, vmf_ents: list[Entity]) -> list[str]:
    """Problems with the Security spawn zone of each stage; the zone is also where players resupply.

    The stock maps give no separate resupply entity: a Security player standing in an enabled
    `ins_spawnzone` resupplies. So each stage needs a script-enabled Security zone with the stock
    keys whose brush covers the points Security spawns on.
    """
    problems: list[str] = []
    if not script.disable_spawns:
        problems.append("the script does not set disablespawns, as every stock script does")
    for index, stage in enumerate(spec.stages):
        if stage.attackers is None:
            continue
        name = script.spawn_zones.get(index)
        zones = [
            e for e in vmf_ents if e["classname"] == "ins_spawnzone" and e["TeamNum"] == "2" and e["targetname"] == name
        ]
        where = f"stage {stage.id}: the Security spawn zone"
        if name is None or len(zones) != 1:
            problems.append(f"{where} {name!r} is not in the VMF exactly once ({len(zones)} found)")
            continue
        zone = zones[0]
        if zone["StartDisabled"] != "1" or zone["spawnflags"] != "2":
            problems.append(f"{where} lacks the stock keys StartDisabled 1 and spawnflags 2")
        boxes = [solid.get_bbox() for solid in zone.solids]
        for ent in vmf_ents:
            if ent["classname"] != "ins_spawnpoint" or ent["TeamNum"] != "2" or ent["mapgen_id"] != stage.id:
                continue
            point = ent.get_origin()
            if not any(all(low[i] <= point[i] <= high[i] for i in range(3)) for low, high in boxes):
                problems.append(f"{where} does not cover the spawn point at {point.x:g} {point.y:g} {point.z:g}")
    return problems


def _sky_problems(spec: Spec, vmf: VMF) -> list[str]:
    """Problems with the sky: a `skyname` the game ships, and sky brushes above every yard."""
    problems: list[str] = []
    skyname = vmf.spawn["skyname"]
    if skyname not in SHIPPED_SKIES:
        problems.append(f"sky: skyname {skyname!r} is not a sky the game ships, so the sky renders black")
    sky_boxes = [
        solid.get_bbox() for solid in vmf.brushes if any(side.mat.casefold() == SKY_TEXTURE for side in solid.sides)
    ]
    for area in spec.areas:
        if area.kind == "room":
            continue
        top = area.min[2] + area.size[2]
        x, y = (area.min[0] + area.size[0] / 2, area.min[1] + area.size[1] / 2)
        if not any(lo.x <= x <= hi.x and lo.y <= y <= hi.y and lo.z >= top for lo, hi in sky_boxes):
            problems.append(f"sky: yard {area.id} has no {SKY_TEXTURE} brush above it, so the map is not sealed")
    return problems


def _ceiling_problems(spec: Spec, vmf: VMF) -> list[str]:
    """Problems with room ceilings: each room needs a solid, non-sky brush straight above its whole floor.

    The artillery plugin traces straight up and only accepts a spot whose trace ends on the
    sky texture, so a room whose ceiling is missing or textured as sky takes the strike.
    """
    boxes = [
        (solid.get_bbox(), any(side.mat.casefold() == SKY_TEXTURE for side in solid.sides)) for solid in vmf.brushes
    ]
    problems: list[str] = []
    for area in spec.areas:
        if area.kind != "room":
            continue
        top = area.min[2] + area.size[2]
        for i in range(1, CEILING_SAMPLES + 1):
            for j in range(1, CEILING_SAMPLES + 1):
                x = area.min[0] + area.size[0] * i / (CEILING_SAMPLES + 1)
                y = area.min[1] + area.size[1] * j / (CEILING_SAMPLES + 1)
                above = [
                    (lo.z, sky)
                    for (lo, hi), sky in boxes
                    if lo.x <= x <= hi.x and lo.y <= y <= hi.y and lo.z >= top - 0.5
                ]
                if not above:
                    problems.append(f"ceiling: room {area.id} has no brush above the point ({x:g}, {y:g})")
                    break
                z, sky = min(above)
                if z > top + 0.5 or sky:
                    why = "is sky texture" if sky else f"starts at z {z:g}, above the room top {top}"
                    problems.append(f"ceiling: room {area.id} has a ceiling that {why} over ({x:g}, {y:g})")
                    break
            else:
                continue
            break
    return problems


def _spawn_point_problems(spec: Spec, vmf_ents: list[Entity]) -> list[str]:
    """Problems with the written spawn points: each team has enough of them, none closer than the spacing.

    Bots that spawn on taken points overlap and stand still, so a short or crowded grid is a mismatch.
    """
    problems: list[str] = []
    for stage in spec.stages:
        for team, spawn in (("2", stage.attackers), ("3", stage.defenders)):
            if spawn is None:
                continue
            points = [
                tuple(Vec.from_str(e["origin"]))
                for e in vmf_ents
                if e["classname"] == "ins_spawnpoint"
                and e["mapgen_id"] == stage.id
                and e["TeamNum"] == team
                and not e[RING_KEY]
            ]
            if len(points) < spec.map.min_spawn_points:
                problems.append(
                    f"stage {stage.id}: team {team} has {len(points)} spawn points, needs {spec.map.min_spawn_points}"
                )
            closest = min((math.dist(a, b) for i, a in enumerate(points) for b in points[i + 1 :]), default=None)
            if closest is not None and closest < SPAWN_SPACING:
                problems.append(
                    f"stage {stage.id}: team {team} has spawn points {closest:g} units apart, "
                    f"needs at least {SPAWN_SPACING}"
                )
    return problems


def check_written_map(spec: Spec, vmf_text: str, script_text: str, map_name: str) -> list[str]:
    """The ways the written files differ from the spec; empty when they match."""
    try:
        script: MapScript = parse_map_script(script_text, map_name)
        vmf = VMF.parse(Keyvalues.parse(vmf_text, filename=f"{map_name}.vmf"))
    except (MapScriptError, ValueError) as error:
        return [f"the written files cannot be read back: {error}"]
    problems: list[str] = _sky_problems(spec, vmf) + _ceiling_problems(spec, vmf)
    ids = [stage.id for stage in spec.stages]
    if list(script.control_points) != ids:
        problems.append(f"stage order: the spec has {ids}, the script lists {list(script.control_points)}")
    vmf_ents: list[Entity] = list(vmf.entities)
    zones = {n for e in vmf_ents if e["classname"] == "ins_spawnzone" and (n := e["targetname"])}
    wanted = sum(1 for s in spec.stages if s.attackers is not None and s.defenders is not None)
    if len(zones) != wanted:
        problems.append(f"spawn zones: the spec has {wanted}, the VMF has {len(zones)}")
    if len(script.spawn_zones) != len(spec.stages):
        problems.append(f"spawn zones: the spec has {len(spec.stages)}, the script names {len(script.spawn_zones)}")
    problems.extend(_spawn_point_problems(spec, vmf_ents))
    script_caches: list[ScriptEntity] = [e for e in script.entities if e.classname.lower() == "obj_weapon_cache"]
    for stage in spec.stages:
        if stage.objective is None:
            continue
        expected = stage.objective.kind
        capture_zone = any(e["classname"] == "trigger_capture_zone" and e["controlpoint"] == stage.id for e in vmf_ents)
        point = any(e["classname"] == "point_controlpoint" and e["targetname"] == stage.id for e in vmf_ents) or any(
            e.classname.lower() == "point_controlpoint" and e.get("targetname") == stage.id for e in script.entities
        )
        if expected == "capture" and capture_zone:
            problems.extend(_zone_height_problems(spec, stage.id, vmf_ents))
            problems.extend(_zone_wall_problems(spec, stage.id, vmf_ents))
        caches = sum(1 for e in script_caches if e.get("ControlPoint") == stage.id)
        caches += sum(1 for e in vmf_ents if e["classname"] == "obj_weapon_cache" and e["ControlPoint"] == stage.id)
        found = _kind_found(capture_zone, caches)
        where = f"stage {stage.id}: the spec says {expected}, the written files give {found}"
        if expected == "capture" and not (capture_zone and point and caches == 0):
            problems.append(f"{where} (needs a capture zone and a control point and no obj_weapon_cache)")
        elif expected == "cache" and not (caches == 1 and point):
            problems.append(f"{where} (needs exactly one obj_weapon_cache tied to the stage's control point)")
    problems.extend(_floating_problems(spec, vmf, script, vmf_ents))
    problems.extend(_security_zone_problems(spec, script, vmf_ents))
    # The writer sets a cache on the floor and places ring points from that spec, so measure from it too.
    problems.extend(ring_problems(grounded(spec), _spawn_points(vmf_ents)))
    return problems


def written_map_warnings(spec: Spec, vmf_text: str) -> list[str]:
    """Things in the written VMF worth a look that do not stop a build."""
    try:
        vmf = VMF.parse(Keyvalues.parse(vmf_text, filename="map.vmf"))
    except ValueError:
        return []
    return cross_stage_warnings(grounded(spec), _spawn_points(list(vmf.entities)))


def require_written_map(spec: Spec, vmf_text: str, script_text: str, map_name: str) -> None:
    """Raise `SpecMismatch` when the written files differ from the spec."""
    problems = check_written_map(spec, vmf_text, script_text, map_name)
    if problems:
        raise SpecMismatch(problems)
