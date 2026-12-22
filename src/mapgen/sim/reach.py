"""Objectives the attackers cannot walk to: a stand-in area near a cache, or a flagged stage.

Some shipped navs leave an objective with no walk from the attackers' spawn: a cache on a rooftop that no
nav edge reaches, or one that only one-way drops from elsewhere lead into. Neither the puppets nor the
simulator's attackers then have a route, so the round stalls at that stage.

The rule is an approximation of a player who throws or plants a charge from below. For a cache, the reachable
area nearest to the cache that is at most `CHARGE_RADIUS` from it and has a clear ray (the collision mesh,
from any eye point of the area) to it is the stage's `stand_in_area`. Routes, zones and puppet goals use the
stage's `objective_areas`, which hold it, so an attacker there destroys the cache. A capture zone needs a
player inside it, so it gets no stand-in. When no area passes both checks, the stage is marked `unreachable`
and nothing stands in for it: no capture is faked.

Reachable means reachable on the walk graph (`SimMap.graph`) from the stage's attacker spawn, without the
stage's `broken_areas`.

A map is played with more links gone than it was built with (the hull check of `mapgen.sim.hullroutes`), so a
loader does not trust the flag: `stages_without_route` walks the graph of the map it is given.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Final

import networkx as nx
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.graphreach import reachable_from
from mapgen.sim.map import SimMap, SimStage, eye_points

# How far from a cache a charge destroys it, in game units.
CHARGE_RADIUS: Final = 600.0


def reachable_areas(graph: nx.DiGraph[int], starts: list[int], removed: frozenset[int]) -> set[int]:
    """The areas a walk from any of `starts` reaches on `graph` without the `removed` areas."""
    return reachable_from(graph, starts, removed)


def _stage_reach(sim: SimMap, stage: SimStage, graph: nx.DiGraph[int], mesh: CollisionMesh) -> SimStage:
    objective, spawn = stage.objective, stage.attacker_spawn
    if objective is None or spawn is None or not objective.nav_areas:
        return stage
    starts = sorted(spawn.nav_areas)
    reached = reachable_areas(graph, starts, frozenset(stage.broken_areas))
    if reached & set(objective.nav_areas):
        return stage
    target = np.asarray(objective.position, dtype=np.float64)
    candidates: list[tuple[float, int]] = []
    if objective.kind == "cache":
        for area in sim.areas:
            if area.id not in reached:
                continue
            distance = float(np.linalg.norm(np.asarray(area.center, dtype=np.float64) - target))
            if distance > CHARGE_RADIUS:
                continue
            eyes = eye_points(area)
            segments = np.stack([eyes, np.broadcast_to(target, eyes.shape)], axis=1)
            if mesh.open_many(segments, "blast").any():
                candidates.append((distance, area.id))
    if not candidates:
        return replace(stage, unreachable=True)
    return replace(stage, stand_in_area=min(candidates)[1])


def with_reachable_objectives(sim: SimMap, mesh: CollisionMesh) -> SimMap:
    """The map with a stand-in area added to each cache no attacker can walk to, or the stage flagged."""
    graph = sim.graph()
    return replace(sim, stages=tuple(_stage_reach(sim, s, graph, mesh) for s in sim.stages))


def stages_without_route(sim: SimMap) -> tuple[int, ...]:
    """The indexes of the stages with an objective that no attacker can walk to from the stage's spawn, over the
    links of `sim` as it is played; a stand-in area counts as the objective."""
    graph = sim.graph()
    cut = []
    for stage in sim.stages:
        if stage.objective is None:
            continue
        starts = [] if stage.attacker_spawn is None else sorted(stage.attacker_spawn.nav_areas)
        if not reachable_areas(graph, starts, frozenset(stage.broken_areas)) & set(stage.objective_areas):
            cut.append(stage.index)
    return tuple(cut)


__all__ = ["CHARGE_RADIUS", "reachable_areas", "stages_without_route", "with_reachable_objectives"]
