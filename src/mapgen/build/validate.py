"""The checkpoint validator: facts about a compiled map that must hold before anyone plays it.

It reads `<map>.bsp`, `<map>.nav`, `<map>.txt` and `<map>.ids.json` from one folder and
reports every finding with the spec IDs it concerns. Spec IDs come from the `mapgen_id`
key of an entity, else from the id map's smallest element box around a point, else from
the stage name (a stage's control point is named after the stage's spec ID).
The validator does not lint the spec.

Id map (`<map>.ids.json`): `{"schema_version": 1, "elements": {"<spec id>": {"mins": [x, y, z],
"maxs": [x, y, z]}}}`; other keys are ignored.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog

from mapgen.analyze import MapFiles
from mapgen.analyze.limits import bsp_limits
from mapgen.geometry.collision import BrushPlanes, CollisionMesh, collision_brushes, load_collision_mesh
from mapgen.model.bsp_entities import CheckpointEntities, merge_script_entities, read_bsp_entities
from mapgen.model.bsp_file import open_bsp
from mapgen.model.mapscript import MapScript, read_map_script
from mapgen.model.nav import NavMesh, load_nav
from mapgen.model.navgraph import build_nav_graph, unreachable_targets
from mapgen.model.objectives import TEAMS, AreaLocator, ObjectiveGraph, SpawnZone, build_objective_graph
from mapgen.sim.map import EYE_HEIGHT
from mapgen.spec.ring import RING_KEY, RING_RADIUS
from mapgen.spec.sightline import EYE_CROUCHED, SAMPLES_PER_AXIS

SCHEMA_VERSION = 1
# A limit this full leaves too little room for the game's own entities.
LIMIT_SHARE = 80.0
# Player hull (32 x 32 x 72, origin at the bottom centre), lifted off the floor.
HULL_HALF = 16.0
HULL_HEIGHT = 72.0
HULL_LIFT = 1.0
CLEARANCE = 8.0
# A spawn point stands on the floor; a nav area further than this above or below it is not under the point.
SPAWN_NAV_TOLERANCE = 16.0
_OVERLAP_EPSILON = 1e-6

Vec3 = tuple[float, float, float]
Box = tuple[Vec3, Vec3]


class ValidateError(ValueError):
    """The map's files cannot be read at all."""


@dataclass(frozen=True)
class Finding:
    code: str
    spec_ids: tuple[str, ...]
    stage: str | None
    message: str


@dataclass(frozen=True)
class RawEntity:
    """The keys of one BSP entity that the checks read."""

    classname: str
    origin: Vec3
    mapgen_id: str | None
    keys: Mapping[str, str]


def elements_at(point: Vec3, elements: Mapping[str, Box]) -> str | None:
    """The spec element whose box holds `point`: the smallest box, ties to the lowest spec ID."""
    best: tuple[float, str] | None = None
    for spec_id, (lo, hi) in elements.items():
        if all(lo[i] <= point[i] <= hi[i] for i in range(3)):
            volume = float(np.prod([hi[i] - lo[i] for i in range(3)]))
            if best is None or (volume, spec_id) < best:
                best = (volume, spec_id)
    return None if best is None else best[1]


def read_id_map(path: Path) -> dict[str, Box]:
    """Each spec element's world box from the id map; raises ValidateError."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        elements = data["elements"]
        return {str(name): (_vec(box["mins"]), _vec(box["maxs"])) for name, box in elements.items()}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValidateError(f"{path.name}: not a valid id map: {error}") from error


def _vec(value: Sequence[float]) -> Vec3:
    if len(value) != 3:
        raise ValueError("a vector needs three numbers")
    return (float(value[0]), float(value[1]), float(value[2]))


def _ids(*names: str | None) -> tuple[str, ...]:
    return tuple(sorted({n for n in names if n}))


def check_graph(graph: ObjectiveGraph, script: MapScript) -> list[Finding]:
    """Every stage resolves in the objective graph, and the script's teams are known."""
    found: list[Finding] = []
    for stage in graph.stages:
        name = script.control_points[stage.index]
        for problem in stage.problems:
            found.append(Finding("stage_unresolved", _ids(name), name, problem))
    return found


def check_entities(entities: Sequence[RawEntity], graph: ObjectiveGraph, script: MapScript) -> list[Finding]:
    """Team numbers, control point links and the viewpoint."""
    found: list[Finding] = []
    stage_of = {p.lower(): p for p in script.control_points}
    points = {e.keys.get("targetname", "").lower() for e in entities if e.classname == "point_controlpoint"}
    for ent in entities:
        spec = ent.mapgen_id
        if ent.classname in ("ins_spawnzone", "ins_spawnpoint"):
            team = ent.keys.get("TeamNum", "")
            if team not in (str(TEAMS["security"]), str(TEAMS["insurgents"])):
                found.append(
                    Finding(
                        "bad_team", _ids(spec), None, f"{ent.classname} {_label(ent)} has team {team!r}, not 2 or 3"
                    )
                )
        if ent.classname == "trigger_capture_zone":
            link = ent.keys.get("controlpoint", "").lower()
            if link not in points:
                stage = stage_of.get(link)
                found.append(
                    Finding(
                        "capture_zone_unlinked",
                        _ids(spec, stage),
                        stage,
                        f"trigger_capture_zone {_label(ent)} links to control point {link!r}, which does not exist",
                    )
                )
    views = [e for e in entities if e.classname == "ins_viewpoint"]
    if len(views) != 1:
        found.append(
            Finding(
                "viewpoint_count",
                _ids(*(v.mapgen_id for v in views)),
                None,
                f"{len(views)} ins_viewpoint entities, expected 1",
            )
        )
    return found


def _at(point: Vec3) -> str:
    return " ".join(f"{c:g}" for c in point)


def _label(ent: RawEntity) -> str:
    return ent.keys.get("targetname") or "at " + " ".join(f"{c:g}" for c in ent.origin)


def hull_box(point: Vec3) -> Box:
    """The player hull at a spawn point, grown by the clearance on the sides and the top, not the floor."""
    reach = HULL_HALF + CLEARANCE
    x, y, z = point
    return (x - reach, y - reach, z + HULL_LIFT), (x + reach, y + reach, z + HULL_LIFT + HULL_HEIGHT + CLEARANCE)


def box_overlaps_brush(box: Box, brush: BrushPlanes) -> bool:
    """Whether the box and the convex brush share volume (touching faces do not count)."""
    lo, hi = np.array(box[0]), np.array(box[1])
    # Quick reject: the box lies wholly outside one of the brush's planes.
    nearest = np.where(brush.normals > 0, lo, hi)
    if np.any(np.einsum("ij,ij->i", brush.normals, nearest) >= brush.dists - _OVERLAP_EPSILON):
        return False
    # The largest ball-like margin t that fits in both: maximise t.
    lengths = np.linalg.norm(brush.normals, axis=1)
    a_ub = np.hstack([brush.normals, lengths[:, None]])
    b_ub = brush.dists
    # The margin must also fit inside the box, so it cannot exceed half its smallest side.
    bounds = [*((float(lo[i]), float(hi[i])) for i in range(3)), (0.0, float(np.min(hi - lo)) / 2)]
    result = linprog([0, 0, 0, -1], A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    return bool(result.success and result.fun is not None and -result.fun > _OVERLAP_EPSILON)


def check_spawn_clearance(
    points: Iterable[tuple[Vec3, str | None]], brushes: Sequence[BrushPlanes], elements: Mapping[str, Box]
) -> list[Finding]:
    """Each spawn point's hull, with 8 units to spare, touches no wall, ceiling or cover brush."""
    found: list[Finding] = []
    for origin, spec in points:
        box = hull_box(origin)
        if any(box_overlaps_brush(box, b) for b in brushes):
            found.append(
                Finding(
                    "spawn_clearance",
                    _ids(spec, elements_at(origin, elements)),
                    None,
                    f"spawn point at {_at(origin)} is within {CLEARANCE:g} units of a wall, ceiling or cover",
                )
            )
    return found


def check_limits(results: Mapping[str, Any]) -> list[Finding]:
    """No BSP limit (lump or edicts) is 80% full or more."""
    rows = [*results["lumps"], results["edicts"]]
    return [
        Finding(
            "limit_near", (), None, f"{r['name']} uses {r['percent']:.1f}% of its limit ({r['used']} of {r['limit']})"
        )
        for r in rows
        if r["percent"] >= LIMIT_SHARE
    ]


def _raw_entities(bsp_path: Path) -> list[RawEntity]:
    bsp = open_bsp(bsp_path)
    out = []
    for ent in bsp.ents.entities:
        keys = dict(ent.items())
        try:
            origin = _vec([float(c) for c in keys.get("origin", "0 0 0").split()])
        except ValueError:
            origin = (0.0, 0.0, 0.0)
        out.append(RawEntity(keys.get("classname", ""), origin, keys.get("mapgen_id"), keys))
    return out


def _brush_list(bsp_path: Path) -> list[BrushPlanes]:
    return list(collision_brushes(open_bsp(bsp_path)))


def validate_map(bsp_path: Path) -> list[Finding]:
    """Run every check on the compiled map at `bsp_path`; missing sibling files are findings."""
    folder, name = bsp_path.parent, bsp_path.stem
    findings: list[Finding] = []
    sibling = {kind: folder / f"{name}.{kind}" for kind in ("nav", "txt", "ids.json")}
    missing = [kind for kind, path in sibling.items() if not path.is_file()]
    for kind in missing:
        findings.append(Finding("missing_file", (), None, f"{name}.{kind} is not next to the BSP"))
    if not bsp_path.is_file():
        raise ValidateError(f"{bsp_path} does not exist")
    findings += check_limits(bsp_limits(MapFiles(name, {"bsp": bsp_path})))
    raw = _raw_entities(bsp_path)
    elements = {} if "ids.json" in missing else read_id_map(sibling["ids.json"])
    if "txt" not in missing and "nav" not in missing:
        script = read_map_script(sibling["txt"], name)
        entities = merge_script_entities(read_bsp_entities(bsp_path, name), script)
        mesh = load_nav(sibling["nav"])
        graph = build_objective_graph(entities, script, mesh)
        findings += check_graph(graph, script)
        findings += check_entities(raw, graph, script)
        findings += check_spawns(entities, raw, bsp_path, elements)
        findings += check_spawn_navigation(graph, mesh)
        findings += check_sightlines(graph, load_collision_mesh(bsp_path))
    return sorted(findings, key=lambda f: (f.code, f.spec_ids, f.stage or "", f.message))


def check_spawns(
    entities: CheckpointEntities, raw: Sequence[RawEntity], bsp_path: Path, elements: Mapping[str, Box]
) -> list[Finding]:
    """Spawn points lie in a zone of their team and keep their clearance."""
    ids_at = {e.origin: e.mapgen_id for e in raw if e.classname == "ins_spawnpoint"}
    ring_at = {e.origin for e in raw if e.classname == "ins_spawnpoint" and RING_KEY in e.keys}
    found: list[Finding] = []
    points: list[tuple[Vec3, str | None]] = []
    for ent in entities.of_class("ins_spawnpoint"):
        spec = ids_at.get(ent.origin) or elements_at(ent.origin, elements)
        if ent.orphaned and ent.origin not in ring_at:
            found.append(
                Finding(
                    "spawn_outside_zone",
                    _ids(spec),
                    None,
                    f"spawn point at {_at(ent.origin)} is in no spawn zone of team {ent.team}",
                )
            )
        else:
            points.append((ent.origin, spec))
    return found + check_spawn_clearance(points, _brush_list(bsp_path), elements)


def validate_warnings(bsp_path: Path) -> list[str]:
    """The warnings for the compiled map at `bsp_path`; none when its map script is missing."""
    name = bsp_path.stem
    script_path = bsp_path.parent / f"{name}.txt"
    if not bsp_path.is_file() or not script_path.is_file():
        return []
    entities = merge_script_entities(read_bsp_entities(bsp_path, name), read_map_script(script_path, name))
    return spawn_warnings(entities, _raw_entities(bsp_path))


def spawn_warnings(entities: CheckpointEntities, raw: Sequence[RawEntity]) -> list[str]:
    """Spawn points of one stage within `RING_RADIUS` of another stage's objective. They do not fail a map.

    The respawn plugin teleports bots to any spawn point that close, whatever its zone.
    """
    owners = {e.origin: e.mapgen_id for e in raw if e.classname == "ins_spawnpoint"}
    objectives: list[tuple[str, Vec3]] = []
    for ent in entities.entities:
        if ent.classname == "point_controlpoint" and ent.targetname:
            objectives.append((ent.targetname, ent.origin))
        elif ent.classname == "obj_weapon_cache":
            name = dict(ent.links).get("controlpoint")
            if name:
                objectives.append((name, ent.origin))
    found = []
    for name, center in sorted(objectives):
        for point in entities.of_class("ins_spawnpoint"):
            owner = owners.get(point.origin)
            gap = float(np.linalg.norm(np.subtract(point.origin, center)))
            if owner and owner != name and gap <= RING_RADIUS:
                found.append(
                    f"objective {name}: a spawn point of {owner} at {_at(point.origin)} is {gap:.0f} units away, "
                    f"inside the {RING_RADIUS} the respawn plugin searches"
                )
    return found


def check_spawn_navigation(graph: ObjectiveGraph, mesh: NavMesh) -> list[Finding]:
    """Each spawn point stands on a nav area that has a walkable path to its stage's objective.

    A bot spawned off the mesh, or on an area cut off from the rest, has no path and stands still.
    """
    locator = AreaLocator(mesh)
    nav = build_nav_graph(mesh)
    found: list[Finding] = []
    for stage in graph.stages:
        if stage.objective is None or not stage.objective.nav_areas:
            continue
        name = stage.objective.control_point
        for zone in (stage.attacker_spawn, stage.defender_spawn):
            if zone is None:
                continue
            for point in zone.spawn_points:
                area = locator.under(point, tolerance=SPAWN_NAV_TOLERANCE)
                if area is None:
                    found.append(
                        Finding(
                            "spawn_off_nav",
                            _ids(name),
                            name,
                            f"spawn point at {_at(point)} of team {zone.team} is on no nav area",
                        )
                    )
                elif unreachable_targets(nav, [area], stage.objective.nav_areas) == sorted(stage.objective.nav_areas):
                    found.append(
                        Finding(
                            "spawn_unconnected",
                            _ids(name),
                            name,
                            f"spawn point at {_at(point)} of team {zone.team} is on nav area {area}, "
                            f"which has no path to the objective",
                        )
                    )
    return found


# Most spawn points of a zone used as ray ends, picked evenly from the sorted points.
MAX_ZONE_POINTS = 9
_CROUCH_DROP = EYE_HEIGHT - EYE_CROUCHED


def _spread(points: Iterable[Vec3]) -> list[Vec3]:
    ordered = sorted(set(points))
    if len(ordered) <= MAX_ZONE_POINTS:
        return ordered
    return [ordered[i * (len(ordered) - 1) // (MAX_ZONE_POINTS - 1)] for i in range(MAX_ZONE_POINTS)]


def _capture_points(stage: Any) -> list[Vec3]:
    goal = stage.objective
    if goal is None:
        return []
    points = [goal.position]
    if goal.footprint is not None:
        (x0, y0, _), (x1, y1, _) = goal.footprint
        z = goal.position[2]
        steps = SAMPLES_PER_AXIS - 1
        points += [
            (x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * j / steps, z)
            for i in range(SAMPLES_PER_AXIS)
            for j in range(SAMPLES_PER_AXIS)
        ]
    return _spread(points)


def _first_clear_ray(mesh: CollisionMesh, first: Sequence[Vec3], second: Sequence[Vec3]) -> tuple[Vec3, Vec3] | None:
    """The first unblocked ray (standing eyes, then crouched) between two point sets, or None."""
    if not first or not second:
        return None
    for drop in (0.0, _CROUCH_DROP):
        rays = [
            ((a[0], a[1], a[2] + EYE_HEIGHT - drop), (b[0], b[1], b[2] + EYE_HEIGHT - drop))
            for a in first
            for b in second
        ]
        clear = mesh.visible_many(np.array(rays, dtype=np.float64))
        if clear.any():
            return rays[int(np.argmax(clear))]
    return None


def check_sightlines(graph: ObjectiveGraph, mesh: CollisionMesh) -> list[Finding]:
    """No spawn zone sees the other team's zone or the capture zone of its stage, nor the next stage's attackers.

    Eyes are at standing and crouched height. The counterattack after a stage pairs its defenders' zone with the
    next stage's attackers' zone, as the spec's sight test does; the last stage adds no counterattack pair.
    """
    found: list[Finding] = []

    def test(stage: Any, phase: str, left: tuple[str, str, list[Vec3]], right: tuple[str, str, list[Vec3]]) -> None:
        ray = _first_clear_ray(mesh, left[2], right[2])
        if ray is None:
            return
        name = stage.objective.control_point if stage.objective else f"stage {stage.index}"
        start, end = ray
        found.append(
            Finding(
                "spawn_sightline",
                _ids(name, left[1], right[1]),
                name,
                f"in {phase} the {left[0]} and the {right[0]} see each other: "
                f"the ray from {_at(start)} to {_at(end)} is not blocked",
            )
        )

    def spawn(zone: SpawnZone | None, label: str) -> tuple[str, str, list[Vec3]] | None:
        if zone is None:
            return None
        return (f"{label} spawn zone {zone.name}", zone.name, _spread(zone.spawn_points))

    stages = graph.stages
    for index, stage in enumerate(stages):
        name = stage.objective.control_point if stage.objective else f"stage {stage.index}"
        attackers, defenders = spawn(stage.attacker_spawn, "attackers"), spawn(stage.defender_spawn, "defenders")
        capture = (f"capture zone {name}", name, _capture_points(stage))
        phase = f"stage {name}"
        for pair in ((capture, attackers), (capture, defenders), (attackers, defenders)):
            if pair[0] is not None and pair[1] is not None:
                test(stage, phase, pair[0], pair[1])
        if index + 1 < len(stages) and defenders is not None:
            after = spawn(stages[index + 1].attacker_spawn, "attackers")
            if after is not None:
                test(stage, f"the counterattack after stage {name}", defenders, after)
    return found


def validation_document(name: str, findings: Sequence[Finding], warnings: Sequence[str] = ()) -> dict[str, Any]:
    """The machine-readable result: the same findings always give the same document."""
    return {
        "schema_version": SCHEMA_VERSION,
        "map": name,
        "passed": not findings,
        "finding_count": len(findings),
        "warnings": sorted(warnings),
        "findings": [
            {"code": f.code, "spec_ids": list(f.spec_ids), "stage": f.stage, "message": f.message} for f in findings
        ],
    }


def render_findings(document: Mapping[str, Any]) -> list[str]:
    """Human lines drawn only from the document."""
    lines = [f"{f['code']} [{', '.join(f['spec_ids']) or '-'}]: {f['message']}" for f in document["findings"]]
    return lines + [f"warning: {w}" for w in document.get("warnings", [])]
