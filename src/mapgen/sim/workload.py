"""The workload both backends play, and the NumPy side of it.

The JAX port (`mapgen.sim.jaxcore`) and the NumPy simulator (`mapgen.sim.core`)
play the same *scenario*: the same agents, weapons, game settings and a fixed
simple policy, so their results can be compared and timed. The policy is fixed
because a Python policy cannot be jitted:

* attackers walk the quickest path to the nearest nav area of the active stage's
  objective and wait there; when the stage changes (or they respawn) they walk to
  the new objective;
* defenders stand where they spawn.

Sight is the map's ray matrix, with no refinement by rays on the collision mesh
(both backends skip it, so the comparison is not about ray casting). Counterattacks,
the `bm2_respawn` placement and the lives respawn mode are not ported; a scenario
refuses settings that turn them on.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Final

import networkx as nx
import numpy as np
import numpy.typing as npt

from mapgen.sim.agentspec import AgentSpec, SimCoreError
from mapgen.sim.areageometry import Bools, Floats, Ints, _Geometry
from mapgen.sim.checkpoint import CheckpointRules, round_limit
from mapgen.sim.core import Batch
from mapgen.sim.engagement import DEFAULT_PARAMS, Engagement
from mapgen.sim.map import SimMap
from mapgen.sim.sanity import RoundFlags
from mapgen.sim.settings import ROUND_SERVER, EngagementParams, GameSettings, Level0Knobs

# The speed workload: 6 v 6 for a full round.
DEFAULT_AGENTS: Final = 6


class WorkloadError(ValueError):
    """The scenario does not fit the map or the ported rules."""


@dataclass(frozen=True)
class Scenario:
    sim_map: SimMap
    # Per agent: team, nav area id of the spawn, weapon class.
    teams: tuple[int, ...]
    spawns: tuple[int, ...]
    weapons: tuple[str, ...]
    settings: GameSettings = ROUND_SERVER
    params: EngagementParams = DEFAULT_PARAMS
    time_limit: float = ROUND_SERVER.round_time
    # Per agent: the level-0 skill knobs. Empty gives every agent the defaults, with the engagement model's
    # reaction time.
    level0: tuple[Level0Knobs, ...] = ()

    def __post_init__(self) -> None:
        if self.settings.counterattack_disable is False or self.settings.bm2_respawn:
            raise WorkloadError("the port needs counterattacks off and bm2_respawn off")
        if self.settings.respawn_mode != "waves":
            raise WorkloadError("the port needs the waves respawn mode")
        if self.sim_map.attacking_team is None or not self.sim_map.stages:
            raise WorkloadError("the scenario needs a map with an attacking team and stages")
        if not (len(self.teams) == len(self.spawns) == len(self.weapons)):
            raise WorkloadError("teams, spawns and weapons need one entry for each agent")
        if self.level0 and len(self.level0) != len(self.teams):
            raise WorkloadError("level0 needs one set of knobs for each agent, or none")

    def agent_knobs(self) -> tuple[Level0Knobs, ...]:
        """The level-0 knobs of every agent, in agent order."""
        if self.level0:
            return self.level0
        return (replace(Level0Knobs(), reaction_time=self.params.reaction_time),) * len(self.teams)

    @property
    def attackers(self) -> npt.NDArray[np.bool_]:
        return np.array([t == self.sim_map.attacking_team for t in self.teams], dtype=bool)


def objective_scenario(
    sim_map: SimMap,
    attackers: int = DEFAULT_AGENTS,
    defenders: int = DEFAULT_AGENTS,
    *,
    settings: GameSettings = ROUND_SERVER,
    time_limit: float | None = None,
) -> Scenario:
    """Attackers spawn in the first stage's attacker zone, defenders in its defender zone; all carry rifles."""
    team = sim_map.attacking_team
    first = sim_map.stages[0] if sim_map.stages else None
    if team is None or first is None or first.attacker_spawn is None or first.defender_spawn is None:
        raise WorkloadError("the first stage needs an attacker and a defender spawn zone")
    attack_areas = sorted(first.attacker_spawn.nav_areas)
    defend_areas = sorted(first.defender_spawn.nav_areas)
    if not attack_areas or not defend_areas:
        raise WorkloadError("the first stage's spawn zones have no nav areas")
    defend_team = first.defender_spawn.team
    spawns = [attack_areas[i % len(attack_areas)] for i in range(attackers)]
    spawns += [defend_areas[i % len(defend_areas)] for i in range(defenders)]
    teams = (team,) * attackers + (defend_team,) * defenders
    return Scenario(
        sim_map,
        teams,
        tuple(spawns),
        ("rifle",) * (attackers + defenders),
        settings,
        time_limit=round_limit(settings, len(sim_map.stages)) if time_limit is None else time_limit,
    )


@dataclass(frozen=True)
class Guidance:
    """For each stage and area (by index): the next edge on the quickest walk to the stage's objective, or -1."""

    next_edge: npt.NDArray[np.int64]  # S x N
    target_area: npt.NDArray[np.int64]  # S x N, the objective area the walk ends in (an area id), or -1


def guidance(sim_map: SimMap, geometry: _Geometry) -> Guidance:
    count = len(sim_map.areas)
    stages = len(sim_map.stages)
    next_edge = np.full((stages, count), -1, dtype=np.int64)
    target = np.full((stages, count), -1, dtype=np.int64)
    reverse = sim_map.graph().reverse(copy=False)
    for s, stage in enumerate(sim_map.stages):
        sources = sorted(a for a in stage.objective_areas if a in reverse)
        if not sources:
            continue
        _, paths = nx.multi_source_dijkstra(reverse, sources, weight="time")
        assert isinstance(paths, dict)
        for area, path in paths.items():
            if len(path) < 2:
                continue  # an objective area: already there
            i = geometry.index[area]
            next_edge[s, i] = geometry.edge_index[(area, path[-2])]
            target[s, i] = path[0]
    return Guidance(next_edge, target)


@dataclass(frozen=True)
class RoundResults:
    """What a backend reports for R rounds."""

    outcome: npt.NDArray[np.int64]  # index into `mapgen.sim.checkpoint.OUTCOMES`
    ended_at: npt.NDArray[np.float64]
    stage_done: npt.NDArray[np.float64]  # R x S, game seconds a stage's objective was taken, NaN when not
    flags: RoundFlags | None = None  # the sanity flags, for a backend that computes them


@dataclass(frozen=True)
class Summary:
    rounds: int
    objectives_per_round: float
    seconds_per_objective: float  # mean over all taken objectives of the time since the previous one; NaN if none


def summarize(results: RoundResults) -> Summary:
    done = results.stage_done
    taken = ~np.isnan(done)
    previous = np.concatenate([np.zeros((done.shape[0], 1)), done[:, :-1]], axis=1)
    # Stages are taken in order, so the previous time of a taken stage is a real time.
    gaps = (done - previous)[taken]
    return Summary(
        rounds=done.shape[0],
        objectives_per_round=float(taken.sum() / done.shape[0]),
        seconds_per_objective=float(gaps.mean()) if gaps.size else float("nan"),
    )


class _ObjectiveWalker:
    """The attackers' policy as a tick hook: idle attackers walk to the active stage's objective."""

    def __init__(self, scenario: Scenario, rules: CheckpointRules, guide: Guidance) -> None:
        self.attackers = scenario.attackers
        self.rules = rules
        self.guide = guide

    def __call__(self, batch: Batch, sight: Bools) -> None:
        idle = batch.alive & (batch.step_index >= batch.route_length) & ~batch.round_over[:, None]
        idle &= self.attackers[None, :]
        for r, a in np.argwhere(idle):
            target = self.guide.target_area[self.rules.stage[r], batch.area_index[r, a]]
            if target >= 0:
                batch.set_route(int(r), int(a), int(target))


def _no_refinement(sim_map: SimMap, positions: Floats, areas: Ints, candidates: Bools) -> Bools:
    return candidates


def play_numpy(scenario: Scenario, *, seed: int, rounds: int, first_round: int = 0) -> RoundResults:
    """Play rounds `first_round` onward of `seed` with the NumPy simulator."""
    agents = [AgentSpec(team, ((spawn,),)) for team, spawn in zip(scenario.teams, scenario.spawns, strict=True)]
    rules = CheckpointRules(scenario.sim_map, scenario.settings)
    try:
        batch = Batch(
            scenario.sim_map,
            agents,
            seed=seed,
            rounds=rounds,
            time_limit=scenario.time_limit,
            refine_sight=_no_refinement,
            ends_on_arrival=False,
            first_round=first_round,
        )
    except SimCoreError as error:
        raise WorkloadError(str(error)) from error
    guide = guidance(scenario.sim_map, batch.geometry)
    engagement = Engagement(scenario.weapons, scenario.params)
    batch.hooks = (engagement, rules, _ObjectiveWalker(scenario, rules, guide))
    batch.run()
    return RoundResults(rules.outcome.copy(), batch.ended_at.copy(), rules.stage_done.copy())
