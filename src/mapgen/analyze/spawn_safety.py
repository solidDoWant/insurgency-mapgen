"""spawn_safety: per stage, how exposed each team's spawn zone is to the enemy.

Reads the `objectives` results for the stages and spawn zones. The rules and
the measures are in `mapgen.model.spawnsafety`.
"""

from collections.abc import Mapping, Sequence
from typing import Any, cast

from mapgen.analyze import MapFiles, register
from mapgen.geometry.collision import load_collision_mesh
from mapgen.model.bsp_entities import merge_script_entities, read_bsp_entities
from mapgen.model.mapscript import read_map_script
from mapgen.model.nav import load_nav
from mapgen.model.navgraph import build_nav_graph
from mapgen.model.spawnsafety import Sightline, Walk, areas_touching, measure_zone


@register(
    "spawn_safety",
    version=2,
    physics_models=True,
    description="Per stage and spawn zone: shortest walk and shortest sightline from enemy-reachable space.",
    inputs=["bsp", "nav", "script"],
    uses=["objectives"],
)
def spawn_safety(files: MapFiles) -> Mapping[str, object]:
    script = read_map_script(files.path("script"), files.map_name)
    entities = merge_script_entities(read_bsp_entities(files.path("bsp"), files.map_name), script)
    nav = load_nav(files.path("nav"))
    graph = build_nav_graph(nav)
    mesh = load_collision_mesh(files.path("bsp"), files.models_root)
    bounds: dict[str, list[Any]] = {}
    for ent in entities.entities:
        if ent.classname == "ins_blockzone" and ent.targetname and ent.bounds is not None:
            bounds.setdefault(ent.targetname.lower(), []).append(ent.bounds)

    stages = []
    for stage in cast(Sequence[Mapping[str, Any]], files.output("objectives")["stages"]):
        zones = {side: stage[f"{side}_spawn"] for side in ("attacker", "defender")}
        out: dict[str, object] = {"stage": stage["stage"]}
        for side, enemy_side in (("attacker", "defender"), ("defender", "attacker")):
            zone, enemy = zones[side], zones[enemy_side]
            if zone is None or enemy is None:
                out[f"{side}_spawn"] = None
                continue
            names = sorted({b.lower() for b in zone["block_zones"]})
            blocked = areas_touching(nav, [b for n in names for b in bounds.get(n, [])])
            safety = measure_zone(
                mesh,
                graph,
                enemy_areas=enemy["nav_areas"],
                zone_areas=zone["nav_areas"],
                spawn_points=[tuple(p) for p in zone["spawn_points"]],
                blocked=blocked,
            )
            out[f"{side}_spawn"] = {
                "name": zone["name"],
                "team": zone["team"],
                "block_zones": list(zone["block_zones"]),
                "blocked_areas": list(blocked),
                "enemy_reachable_area_count": len(safety.enemy_reachable),
                "walk": _walk(safety.walk),
                "sightline": _sightline(safety.sightline),
                "seen_from_enemy_space": safety.sightline is not None,
            }
        stages.append(out)
    return {"stages": stages}


def _walk(walk: Walk | None) -> object:
    if walk is None:
        return None
    return {"distance": round(walk.distance, 3), "from_area": walk.from_area, "to_area": walk.to_area}


def _sightline(line: Sightline | None) -> object:
    if line is None:
        return None
    return {"distance": round(line.distance, 3), "from_area": line.from_area, "spawn_point": list(line.spawn_point)}
