"""The agents of a simulated round and the checks on a round's settings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx
import numpy as np

from mapgen.sim.map import Vec3
from mapgen.sim.movement import GAIT_SPEEDS
from mapgen.sim.policy import LoadoutView


class SimCoreError(ValueError):
    """The agents or settings do not fit the map."""


@dataclass(frozen=True)
class AgentSpec:
    """One agent of every round in a batch.

    `routes` are the routes the agent may take; each round picks one with its
    own generator. A route is a sequence of area ids, joined by the quickest
    walkable path; it starts where the agent spawns. `spots` are the points of
    the starts, one for each route; without them an agent starts at the middle
    of the first area. `yaws` is the way each of these points faces (degrees,
    NaN: not known), one for each route or none. `in_turn`: it is an attacker
    at the spawn points of the first stage, which its team takes in turn
    (`mapgen.sim.spawnplaces.TurnList`). `loadout` is the kit the agent
    observes it carries, None when the round gives it no known kit.
    """

    team: int
    routes: tuple[tuple[int, ...], ...]
    gait: str = "run"
    loadout: LoadoutView | None = None
    spots: tuple[Vec3, ...] = ()
    yaws: tuple[float, ...] = ()
    in_turn: bool = False


def expand_route(
    graph: nx.DiGraph[int], index: dict[int, int], spec: AgentSpec, route: tuple[int, ...]
) -> tuple[int, ...]:
    """The area path an agent walks for `route`: its areas joined by the quickest walkable paths."""
    if spec.gait not in GAIT_SPEEDS:
        raise SimCoreError(f"gait {spec.gait!r} is not one of {sorted(GAIT_SPEEDS)}")
    if not route:
        raise SimCoreError("a route needs at least one area")
    unknown = sorted({a for a in route if a not in index})
    if unknown:
        raise SimCoreError(f"route names areas that are not on the map: {unknown}")
    path = [route[0]]
    for goal in route[1:]:
        if goal == path[-1]:
            continue
        try:
            leg = nx.shortest_path(graph, path[-1], goal, weight="time")
        except nx.NetworkXNoPath as error:
            raise SimCoreError(f"no walkable path from area {path[-1]} to area {goal}") from error
        path.extend(leg[1:])
    return tuple(path)


def _round_seeds(seed: int, first: int, rounds: int) -> list[np.random.SeedSequence]:
    return np.random.SeedSequence(seed).spawn(first + rounds)[first:]


def _check_settings(seed: int, rounds: int, first_round: int, time_limit: float, agents: Sequence[AgentSpec]) -> None:
    if seed < 0:
        raise SimCoreError("the seed must be zero or more")
    if rounds < 1:
        raise SimCoreError("a batch needs at least one round")
    if first_round < 0:
        raise SimCoreError("the first round must be zero or more")
    if time_limit <= 0:
        raise SimCoreError("the time limit must be positive")
    if not agents:
        raise SimCoreError("a batch needs at least one agent")
