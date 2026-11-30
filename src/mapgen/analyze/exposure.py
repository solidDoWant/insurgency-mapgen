"""exposure: per approach, the share of its length that defenders see, and the share with cover.

Defender positions are standing eye positions over nav areas (rules below);
`mapgen.model.exposure` defines how an approach is walked and what counts as
cover. Output lists, per stage and approach, the steps, the exposed and
covered shares and the defender position count.

Defender positions of a stage: the centre of every nav area within
`DEFENDER_RADIUS` of walking distance from the objective's areas, and of every
area on the defender spawn's route to the objective that is within
`ROUTE_REACH` of walking distance from the objective along that route. At most
`MAX_DEFENDERS` are kept, spread evenly over the area ids in order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

import networkx as nx
import numpy as np
from numpy.typing import NDArray

from mapgen.analyze import MapFiles, register
from mapgen.geometry.collision import load_collision_mesh
from mapgen.model import exposure as model
from mapgen.model.nav import load_nav
from mapgen.model.navgraph import build_nav_graph
from mapgen.model.spawnsafety import EYE_HEIGHT

DEFENDER_RADIUS: Final = 1000.0
ROUTE_REACH: Final = 2000.0
MAX_DEFENDERS: Final = 48


def defender_areas(
    graph: nx.DiGraph[int], goals: Sequence[int], route: Sequence[int] | None, max_defenders: int = MAX_DEFENDERS
) -> list[int]:
    """Nav areas that hold the sampled defender positions, sorted by id."""
    goals = sorted(g for g in goals if g in graph)
    chosen: set[int] = set()
    if goals:
        chosen |= set(nx.multi_source_dijkstra_path_length(graph, goals, cutoff=DEFENDER_RADIUS, weight="distance"))
    if route:
        remaining = 0.0
        ordered = [a for a in route if a in graph]
        for later, area in zip(reversed(ordered[1:]), reversed(ordered[:-1]), strict=True):
            remaining += graph[area][later]["distance"]
            if remaining <= ROUTE_REACH:
                chosen.add(area)
        if ordered:
            chosen.add(ordered[-1])
    areas = sorted(chosen)
    if len(areas) > max_defenders:
        picks = np.unique(np.linspace(0, len(areas) - 1, max_defenders).round().astype(int))
        areas = [areas[i] for i in picks.tolist()]
    return areas


def _defender_eyes(graph: nx.DiGraph[int], areas: Sequence[int]) -> NDArray[np.float64]:
    eyes = np.array([graph.nodes[a]["position"] for a in areas], dtype=np.float64).reshape(-1, 3)
    eyes[:, 2] += EYE_HEIGHT
    return eyes


@register(
    "exposure",
    version=2,
    physics_models=True,
    description="Per approach: share of its length that defenders near the objective see, and share with cover.",
    inputs=["bsp", "nav"],
    uses=["objectives", "routes", "approaches"],
)
def exposure(files: MapFiles) -> Mapping[str, object]:
    mesh = load_collision_mesh(files.path("bsp"), files.models_root)
    graph = build_nav_graph(load_nav(files.path("nav")))
    objective_stages = files.output("objectives")["stages"]
    route_stages = files.output("routes")["stages"]
    approach_stages = files.output("approaches")["stages"]
    assert isinstance(objective_stages, list)
    assert isinstance(route_stages, list)
    assert isinstance(approach_stages, list)
    routes_by_stage: dict[int, Any] = {s["stage"]: s for s in route_stages}
    approaches_by_stage: dict[int, Any] = {s["stage"]: s for s in approach_stages}
    stages = []
    for stage in objective_stages:
        objective = stage["objective"]
        route = (routes_by_stage.get(stage["stage"]) or {}).get("defender")
        areas = defender_areas(graph, objective["nav_areas"] if objective else [], route["areas"] if route else None)
        eyes = _defender_eyes(graph, areas)
        found = []
        for index, approach in enumerate((approaches_by_stage.get(stage["stage"]) or {}).get("approaches", [])):
            result = model.measure_exposure(mesh, approach["polyline"], eyes)
            found.append(
                {
                    "approach": index,
                    "steps": result.steps,
                    "exposed_steps": result.exposed,
                    "exposed_share": round(result.exposed_share, 6),
                    "full_cover_steps": result.full_cover,
                    "crouch_cover_steps": result.crouch_cover,
                    "covered_share": round(result.covered_share, 6),
                }
            )
        stages.append({"stage": stage["stage"], "defender_positions": len(areas), "approaches": found})
    return {
        "parameters": {
            "step": model.STEP,
            "cover_distance": model.COVER_DISTANCE,
            "defender_radius": DEFENDER_RADIUS,
            "route_reach": ROUTE_REACH,
            "max_defenders": MAX_DEFENDERS,
            "eye_height": EYE_HEIGHT,
            "crouch_eye_height": model.CROUCH_EYE_HEIGHT,
        },
        "stages": stages,
    }
