"""objectives: the checkpoint stages in order, each resolved to nav areas.

The graph itself is `mapgen.model.objectives`; this module reads the map's
files and turns the graph into JSON.
"""

from collections.abc import Mapping

from mapgen.analyze import MapFiles, register
from mapgen.model.bsp_entities import CheckpointEntity, merge_script_entities, read_bsp_entities
from mapgen.model.mapscript import read_map_script
from mapgen.model.nav import load_nav
from mapgen.model.objectives import Objective, ObjectiveGraph, SpawnZone, build_objective_graph


@register(
    "objectives",
    version=1,
    description="Checkpoint stages in order: objective, attacker and defender spawn zones, and their nav areas.",
    inputs=["bsp", "nav", "script"],
)
def objectives(files: MapFiles) -> Mapping[str, object]:
    script = read_map_script(files.path("script"), files.map_name)
    entities = merge_script_entities(read_bsp_entities(files.path("bsp"), files.map_name), script)
    graph = build_objective_graph(entities, script, load_nav(files.path("nav")))
    return graph_json(graph)


def graph_json(graph: ObjectiveGraph) -> dict[str, object]:
    """The graph as plain JSON values, in a fixed order."""
    return {
        "attacking_team": graph.attacking_team,
        "stages": [
            {
                "stage": stage.index,
                "objective": _objective(stage.objective),
                "attacker_spawn": _zone(stage.attacker_spawn),
                "defender_spawn": _zone(stage.defender_spawn),
                "problems": list(stage.problems),
            }
            for stage in graph.stages
        ],
        "unused": [_entity(e) for e in graph.unused],
    }


def _bounds(bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None) -> object:
    return None if bounds is None else {"mins": list(bounds[0]), "maxs": list(bounds[1])}


def _entity(ent: CheckpointEntity) -> dict[str, object]:
    return {
        "classname": ent.classname,
        "targetname": ent.targetname,
        "team": ent.team,
        "source": ent.source,
        "origin": list(ent.origin),
        "bounds": _bounds(ent.bounds),
    }


def _objective(objective: Objective | None) -> object:
    if objective is None:
        return None
    return {
        "control_point": objective.control_point,
        "kind": objective.kind,
        "position": list(objective.position),
        "source": objective.source,
        "footprint": _bounds(objective.footprint),
        "entities": [_entity(e) for e in objective.entities],
        "nav_areas": list(objective.nav_areas),
    }


def _zone(zone: SpawnZone | None) -> object:
    if zone is None:
        return None
    return {
        "name": zone.name,
        "team": zone.team,
        "entities": [_entity(e) for e in zone.entities],
        "spawn_points": [list(p) for p in zone.spawn_points],
        "block_zones": list(zone.block_zones),
        "nav_areas": list(zone.nav_areas),
    }
