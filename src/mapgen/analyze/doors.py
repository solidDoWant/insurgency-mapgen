"""doors: every door and breakable object of a map, how it behaves and where it sits.

Reads the BSP entity lump through srctools. Flag meanings are the Source SDK
FGD's for each class. The output holds numbers, flags and entity ids only (the
entity's index in the lump), never names of models or materials files.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mapgen.analyze import MapFiles, register
from mapgen.analyze.climbs import (
    BRUSH_LADDER_CLASS,
    LADDER_CLASSES,
    describe_ladder,
    match_nav_ladders,
    reachable_surfaces,
)
from mapgen.geometry.collision import ladder_brush_boxes, load_collision_mesh
from mapgen.model.bsp_file import open_bsp
from mapgen.model.nav import NavArea, NavMesh, load_nav

Vec3 = tuple[float, float, float]
Bounds = tuple[Vec3, Vec3]

DOOR_CLASSES = ("prop_door_rotating", "func_door", "func_door_rotating")
BREAKABLE_BRUSH_CLASSES = ("func_breakable",)
GLASS_SURFACE_CLASSES = ("func_breakable_surf",)
BREAKABLE_PROP_CLASSES = ("prop_physics", "prop_physics_multiplayer", "prop_physics_override", "prop_dynamic")
ALL_CLASSES = (*DOOR_CLASSES, *BREAKABLE_BRUSH_CLASSES, *GLASS_SURFACE_CLASSES, *BREAKABLE_PROP_CLASSES)

# Spawnflag bits by class, from the Source SDK FGD.
_SPAWN_OPEN = 1
_FUNC_DOOR_USE = 256
_FUNC_DOOR_TOUCH = 1024
_FUNC_DOOR_LOCKED = 2048
_FUNC_DOOR_TOGGLE = 32
_PROP_DOOR_LOCKED = 2048
_PROP_DOOR_USE = 256
_PROP_DOOR_TOUCH = 1024
_BREAKABLE_TRIGGER_ONLY = 1
_BREAKABLE_TOUCH = 2
_BREAKABLE_PRESSURE = 4

# `material` key of func_breakable, by value.
MATERIALS = (
    "glass",
    "wood",
    "metal",
    "flesh",
    "cinder_block",
    "ceiling_tile",
    "computer",
    "unbreakable_glass",
    "rock",
    "web",
    "none",
    "metal_panel",
)
_UNBREAKABLE_MATERIAL = "unbreakable_glass"

# How far past a door's bounds a nav area still counts as joined through it.
_NAV_MARGIN = 16.0


def _num(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        number = float(value)
    except ValueError:
        return default
    return number if math.isfinite(number) else default


def _vec(value: str | None) -> list[float] | None:
    if value is None:
        return None
    parts = value.split()
    if len(parts) != 3:
        return None
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        return None
    return numbers if all(math.isfinite(n) for n in numbers) else None


def _opening_modes(classname: str, flags: int) -> list[str]:
    """How a player opens the door: `touch`, `use`, both, or `none` (a trigger or a script opens it)."""
    if classname == "prop_door_rotating":
        use, touch = _PROP_DOOR_USE, _PROP_DOOR_TOUCH
    else:
        use, touch = _FUNC_DOOR_USE, _FUNC_DOOR_TOUCH
    modes = [m for m, bit in (("touch", touch), ("use", use)) if flags & bit]
    return modes or ["none"]


def describe_door(kv: Mapping[str, str]) -> dict[str, object]:
    """The behaviour of one door entity from its key values."""
    classname = kv["classname"]
    flags = int(_num(kv.get("spawnflags")))
    rotating = classname != "func_door"
    if classname == "prop_door_rotating":
        locked = bool(flags & _PROP_DOOR_LOCKED)
        delay = _num(kv.get("returndelay"), -1.0)
        toggle = False
        open_angle = _num(kv.get("distance"))
        starts_open = _num(kv.get("spawnpos")) != 0 or bool(flags & _SPAWN_OPEN)
    else:
        locked = bool(flags & _FUNC_DOOR_LOCKED)
        delay = _num(kv.get("wait"), 4.0)
        toggle = bool(flags & _FUNC_DOOR_TOGGLE)
        open_angle = _num(kv.get("distance")) if rotating else 0.0
        starts_open = bool(flags & _SPAWN_OPEN)
    auto_close = delay >= 0 and not toggle
    return {
        "opening_modes": _opening_modes(classname, flags),
        "locked": locked,
        "starts_open": starts_open,
        "auto_close": auto_close,
        "auto_close_delay": delay if auto_close else None,
        "speed": _num(kv.get("speed")),
        "open_angle": open_angle if rotating else None,
        "open_distance": None if rotating else _num(kv.get("lip")),
        "move_direction": None if rotating else _vec(kv.get("movedir")),
        "spawnflags": flags,
    }


def describe_breakable(kv: Mapping[str, str]) -> dict[str, object] | None:
    """The behaviour of one breakable, or None when the entity does not break."""
    classname = kv["classname"]
    flags = int(_num(kv.get("spawnflags")))
    health = _num(kv.get("health"))
    if classname in GLASS_SURFACE_CLASSES:
        return {
            "kind": "glass_surface",
            "health": health,
            "material": "glass",
            "broken_by": ["bullets", "explosives"] if health > 0 else ["explosives"],
            "spawnflags": flags,
        }
    if classname in BREAKABLE_PROP_CLASSES:
        if health <= 0:
            return None
        return {
            "kind": "prop",
            "health": health,
            "material": None,
            "broken_by": ["bullets", "explosives"],
            "spawnflags": flags,
        }
    index = int(_num(kv.get("material")))
    material = MATERIALS[index] if 0 <= index < len(MATERIALS) else None
    if flags & _BREAKABLE_TRIGGER_ONLY or material == _UNBREAKABLE_MATERIAL:
        broken_by: list[str] = ["trigger"] if flags & _BREAKABLE_TRIGGER_ONLY else []
    else:
        broken_by = ["bullets", "explosives"] if health > 0 else ["explosives"]
    return {
        "kind": "brush",
        "health": health,
        "material": material,
        "broken_by": broken_by,
        "break_on_touch": bool(flags & (_BREAKABLE_TOUCH | _BREAKABLE_PRESSURE)),
        "spawnflags": flags,
    }


def nav_areas_near(nav: NavMesh, bounds: Bounds) -> list[NavArea]:
    """The nav areas whose box overlaps `bounds` grown by a margin in x and y."""
    (x0, y0, z0), (x1, y1, z1) = bounds
    found = []
    for area in nav.areas:
        zs = [c[2] for c in area.corners]
        ax0, ay0 = area.north_west[0], area.south_east[1]
        ax1, ay1 = area.south_east[0], area.north_west[1]
        if min(ax0, ax1) > x1 + _NAV_MARGIN or max(ax0, ax1) < x0 - _NAV_MARGIN:
            continue
        if min(ay0, ay1) > y1 + _NAV_MARGIN or max(ay0, ay1) < y0 - _NAV_MARGIN:
            continue
        if min(zs) > z1 + 72 or max(zs) < z0 - 72:
            continue
        found.append(area)
    return sorted(found, key=lambda a: a.id)


def _area_center(area: NavArea) -> Vec3:
    corners = area.corners
    return (
        sum(c[0] for c in corners) / 4,
        sum(c[1] for c in corners) / 4,
        sum(c[2] for c in corners) / 4,
    )


def segment_crosses_box(start: Vec3, end: Vec3, bounds: Bounds) -> bool:
    """Whether the segment passes through the box (slab test; touching counts)."""
    low, high = 0.0, 1.0
    for axis in range(3):
        lo, hi = min(bounds[0][axis], bounds[1][axis]), max(bounds[0][axis], bounds[1][axis])
        delta = end[axis] - start[axis]
        if delta == 0.0:
            if start[axis] < lo or start[axis] > hi:
                return False
            continue
        t0, t1 = (lo - start[axis]) / delta, (hi - start[axis]) / delta
        low, high = max(low, min(t0, t1)), min(high, max(t0, t1))
        if low > high:
            return False
    return True


def crossing_connections(nav: NavMesh, bounds: Bounds) -> list[list[int]]:
    """Connected area pairs (lower id first) whose centre-to-centre line crosses the box."""
    centers = {a.id: _area_center(a) for a in nav.areas}
    pairs = {
        (min(a.id, b), max(a.id, b))
        for a in nav.areas
        for ids in a.connections
        for b in ids
        if b in centers and b != a.id
    }
    return [[a, b] for a, b in sorted(pairs) if segment_crosses_box(centers[a], centers[b], bounds)]


def _touches(areas: Sequence[int], wanted: Sequence[int]) -> bool:
    return bool(set(areas) & set(wanted))


def attach_context(
    items: list[dict[str, Any]],
    nav: NavMesh,
    stages: Sequence[Mapping[str, Any]],
    routes: Sequence[Mapping[str, Any]],
) -> None:
    """Add the nav areas of each item, and the objectives and routes through them."""
    for item in items:
        bounds = item.pop("_bounds")
        item.pop("_hammerid", None)
        areas = nav_areas_near(nav, bounds)
        ids = [a.id for a in areas]
        item["nav_areas"] = ids
        item["crossing_connections"] = (
            crossing_connections(nav, bounds) if item.get("group") == "breakables" and item["kind"] != "prop" else []
        )
        item["nav_attributes"] = sorted({a.attributes for a in areas})
        item["objectives"] = [
            s["stage"] for s in stages if s["objective"] and _touches(ids, s["objective"]["nav_areas"])
        ]
        item["routes"] = [
            {"stage": r["stage"], "team": team}
            for r in routes
            for team in ("attacker", "defender")
            if r[team] and _touches(ids, r[team]["areas"])
        ]


def _overlaps(low: Sequence[float], high: Sequence[float], bounds: Mapping[str, Sequence[float]]) -> bool:
    return all(low[i] <= bounds["maxs"][i] and bounds["mins"][i] <= high[i] for i in range(3))


def read_ladders(bsp_path: Path) -> list[dict[str, Any]]:
    """The ladders of the BSP with their boxes: the ladder entities (`LADDER_CLASSES`), then the brushes with
    ladder contents in the world and the solid brush entities.

    A ladder entity has the entity's index as its id. A ladder brush has the class ``ladder_brush`` and ids that
    follow the last entity index, in the order of their boxes. A ladder brush that overlaps a ladder entity is the
    same ladder and is left out."""
    bsp = open_bsp(bsp_path)
    bsp.read()
    found: list[dict[str, Any]] = []
    for i, ent in enumerate(bsp.ents.entities):
        if ent["classname"] not in LADDER_CLASSES:
            continue
        bmodel = bsp.bmodels.get(ent)
        if bmodel is None:
            continue
        origin = _vec(ent.get("origin")) or [0.0, 0.0, 0.0]
        mins = [bmodel.mins.x + origin[0], bmodel.mins.y + origin[1], bmodel.mins.z + origin[2]]
        maxs = [bmodel.maxes.x + origin[0], bmodel.maxes.y + origin[1], bmodel.maxes.z + origin[2]]
        found.append(describe_ladder(i, ent["classname"], mins, maxs))
    entity_bounds = [ladder["bounds"] for ladder in found]
    next_id = len(bsp.ents.entities)
    for low, high in ladder_brush_boxes(bsp):
        if any(_overlaps(low, high, bounds) for bounds in entity_bounds):
            continue
        found.append(describe_ladder(next_id, BRUSH_LADDER_CLASS, low, high))
        next_id += 1
    return found


def _hammer_id(value: object) -> int | None:
    """The `hammerid` key of an entity, or None when it has none or it is not a whole number."""
    try:
        return int(str(value))
    except ValueError:
        return None


def read_items(bsp_path: Path) -> list[dict[str, Any]]:
    """Doors and breakables of the BSP, each with a private `_bounds` for `attach_context`."""
    bsp = open_bsp(bsp_path)
    bsp.read()
    wanted = [(i, e) for i, e in enumerate(bsp.ents.entities) if e["classname"] in ALL_CLASSES]
    models = {i: e.get("model", "") for i, e in wanted}
    items: list[dict[str, Any]] = []
    for i, ent in wanted:
        kv = dict(ent.items())
        origin = _vec(kv.get("origin")) or [0.0, 0.0, 0.0]
        corner = (origin[0], origin[1], origin[2])
        bounds: Bounds = (corner, corner)
        if models[i].startswith("*"):
            bmodel = bsp.bmodels.get(ent)
            if bmodel is not None:
                bounds = (
                    (bmodel.mins.x + origin[0], bmodel.mins.y + origin[1], bmodel.mins.z + origin[2]),
                    (bmodel.maxes.x + origin[0], bmodel.maxes.y + origin[1], bmodel.maxes.z + origin[2]),
                )
        classname = kv["classname"]
        if classname in DOOR_CLASSES:
            detail: dict[str, object] | None = describe_door(kv)
            group = "doors"
        else:
            detail = describe_breakable(kv)
            group = "breakables"
        if detail is None:
            continue
        items.append(
            {
                "group": group,
                "id": i,
                "classname": classname,
                "targetname": kv.get("targetname"),
                "origin": [round(c, 3) for c in origin],
                "bounds": {"mins": [round(c, 3) for c in bounds[0]], "maxs": [round(c, 3) for c in bounds[1]]},
                "_bounds": bounds,
                "_hammerid": _hammer_id(kv.get("hammerid")),
                **detail,
            }
        )
    return items


@register(
    "doors",
    version=3,
    physics_models=True,
    description=(
        "Every door and breakable: how it opens or breaks, where it sits, its objectives and routes; "
        "for glass and breakable brushes, the nav connections that cross them. Also the ladders and "
        "the surfaces a jump reaches that the nav leaves out."
    ),
    inputs=["bsp", "nav", "script"],
    uses=["objectives", "routes"],
)
def doors(files: MapFiles) -> Mapping[str, object]:
    items = read_items(files.path("bsp"))
    stages = files.output("objectives")["stages"]
    route_stages = files.output("routes")["stages"]
    assert isinstance(stages, list)
    assert isinstance(route_stages, list)
    nav = load_nav(files.path("nav"))
    attach_context(items, nav, stages, route_stages)
    ladders = read_ladders(files.path("bsp"))
    match_nav_ladders(ladders, nav)
    mesh = load_collision_mesh(files.path("bsp"), files.models_root)
    return {
        "ladders": ladders,
        "surfaces_outside_nav": reachable_surfaces(mesh, nav),
        "doors": [_clean(i) for i in items if i["group"] == "doors"],
        "breakables": [_clean(i) for i in items if i["group"] == "breakables"],
    }


def _clean(item: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in item.items() if k != "group"}
