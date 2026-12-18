"""Run policies in a simulator batch: the tick hook that builds observations and applies commands.

Every `DECISION_STEP` the hook gives each team's living agents' observations
(built from the batch state: positions, the sight matrix, the active stage of
the checkpoint rules) to that team's policy of that round, and applies the
commands. A `PathToArea` command sends the agent on the quickest walk to the
area, once; the same target again changes nothing. The walk is on the graph of
the team's movement class, which its policy decides (`mapgen.sim.climbs.movement_of`). Direction moves, stance, aim
and fire are not applied: the engagement model decides shooting. Each
(round, team) has its own policy, built from a seed derived from the batch
seed, the round and the team, so a round's play does not depend on the batch size.
"""

from __future__ import annotations

import numpy as np

from mapgen.sim.areageometry import Bools
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.climbs import movement_of
from mapgen.sim.constants import TICK
from mapgen.sim.core import Batch
from mapgen.sim.map import SimMap
from mapgen.sim.policy import (
    DECISION_STEP,
    Command,
    Contact,
    Event,
    LoadoutArrays,
    ObjectiveState,
    Observation,
    PathToArea,
    Policy,
    PolicyFactory,
    StageState,
    TeamCommands,
    TeamPolicy,
    TeamStep,
    derive_seed,
    loadout_arrays,
)

_COUNTER = 2  # the checkpoint rules' counterattack phase
_EVERY = round(DECISION_STEP / TICK)


def _team_loadout(batch: Batch, players: tuple[int, ...]) -> LoadoutArrays | None:
    """R x P: the players' kits, the same in every round; None when no player has a known kit."""
    views = [batch.agents[a].loadout for a in players]
    if all(v is None for v in views):
        return None
    rounds = batch.alive.shape[0]
    return LoadoutArrays(*(np.broadcast_to(field, (rounds, len(players))) for field in loadout_arrays(views)))


class PolicyDriver:
    """The tick hook; create one for each batch. Put it before the checkpoint rules in the hook list."""

    def __init__(
        self,
        sim_map: SimMap,
        factories: dict[int, PolicyFactory],
        rules: CheckpointRules | None = None,
        *,
        one_round: bool = False,
    ) -> None:
        self.sim_map = sim_map
        self.factories = factories
        self.rules = rules
        # Policies with a batch form get one call per team over every round; `one_round` forces the per-round call.
        self.one_round = one_round
        self.policies: dict[tuple[int, int], Policy] = {}
        self.team_policies: dict[int, TeamPolicy] = {}

    def policy(self, r: int, team: int, seed: int) -> Policy:
        key = (r, team)
        if key not in self.policies:
            self.policies[key] = self.factories[team](self.sim_map, StageState(0), derive_seed(seed + r, team), team)
        return self.policies[key]

    def _stage(self, r: int) -> int:
        return int(self.rules.stage[r]) if self.rules is not None and self.rules._ready else 0

    def _objective(self, r: int) -> ObjectiveState | None:
        index = self._stage(r)
        objective = self.sim_map.stages[index].objective
        if objective is None:
            return None
        progress = float(self.rules.progress[r]) if self.rules is not None and self.rules._ready else 0.0
        return ObjectiveState(index, objective.position, min(max(progress, 0.0), 1.0), progress > 0.0)

    def batch_policy(self, team: int, batch: Batch) -> TeamPolicy | None:
        """The team's batch-form policy, built on first use; None when its factory has only the one-round form."""
        factory = self.factories[team]
        if not self.one_round and team not in self.team_policies and hasattr(factory, "batch"):
            rounds = batch.alive.shape[0]
            seeds = [derive_seed(batch.seed + batch.first_round + r, team) for r in range(rounds)]
            self.team_policies[team] = factory.batch(self.sim_map, StageState(0), seeds, team)
        return self.team_policies.get(team)

    def _team_step(self, batch: Batch, sight: Bools, players: tuple[int, ...]) -> TeamStep:
        rounds = batch.alive.shape[0]
        ready = self.rules is not None and self.rules._ready
        stage = self.rules.stage.astype(np.int64) if self.rules is not None and ready else np.zeros(rounds, np.int64)
        index = np.full(rounds, -1, dtype=np.int64)
        position = np.zeros((rounds, 3), dtype=np.float64)
        for s, entry in enumerate(self.sim_map.stages):
            if entry.objective is not None:
                index[stage == s] = s
                position[stage == s] = entry.objective.position
        progress = self.rules.progress.astype(np.float64) if self.rules is not None and ready else np.zeros(rounds)
        counter = self.rules.phase == _COUNTER if self.rules is not None and ready else np.zeros(rounds, bool)
        columns = list(players)
        return TeamStep(
            time=batch.time,
            players=players,
            active=~batch.round_over,
            alive=batch.alive[:, columns],
            positions=batch.positions,
            nav_area=batch.area_ids[:, columns],
            enemies=sight[:, columns],
            objective_index=index,
            objective_position=position,
            captured_fraction=np.clip(progress, 0.0, 1.0),
            contested=progress > 0.0,
            counterattack=np.asarray(counter, dtype=np.bool_),
            health=batch.health[:, columns],
            loadout=_team_loadout(batch, players),
        )

    def _apply(self, batch: Batch, step: TeamStep, commands: TeamCommands, team: int) -> None:
        movement = movement_of(self.factories[team])
        columns = np.array(step.players, dtype=np.int64)
        goal = batch.geometry.ids[batch.goal[:, columns]]
        move = commands.move_area
        change = step.alive & step.active[:, None] & (move >= 0) & (move != goal)
        for r, p in zip(*np.nonzero(change), strict=True):
            batch.set_route(int(r), int(columns[p]), int(move[r, p]), movement)

    def __call__(self, batch: Batch, sight: Bools) -> None:
        if batch.tick % _EVERY:
            return
        one_round = []
        for team in sorted(self.factories):
            policy = self.batch_policy(team, batch)
            if policy is None:
                one_round.append(team)
                continue
            players = tuple(int(a) for a in np.flatnonzero(batch.team == team))
            step = self._team_step(batch, sight, players)
            self._apply(batch, step, policy.act_batch(step), team)
        if one_round:
            self._one_round(batch, sight, one_round)

    def _one_round(self, batch: Batch, sight: Bools, teams: list[int]) -> None:
        positions = batch.positions
        for r in range(positions.shape[0]):
            if batch.round_over[r]:
                continue
            objective = self._objective(r)
            counter = self.rules is not None and self.rules._ready and int(self.rules.phase[r]) == _COUNTER
            for team in teams:
                members = [a for a in range(len(batch.agents)) if batch.team[a] == team and batch.alive[r, a]]
                if not members:
                    continue
                observations = []
                for a in members:
                    pos = tuple(float(v) for v in positions[r, a])
                    enemies = tuple(
                        Contact(int(e), tuple(float(v) for v in positions[r, e]))  # type: ignore[arg-type]
                        for e in np.flatnonzero(sight[r, a])
                    )
                    allies = tuple(
                        Contact(int(m), tuple(float(v) for v in positions[r, m]))  # type: ignore[arg-type]
                        for m in members
                        if m != a
                    )
                    events = (Event("counterattack", batch.time),) if counter else ()
                    observations.append(
                        Observation(
                            time=batch.time,
                            player=a,
                            position=pos,  # type: ignore[arg-type]
                            nav_area=int(batch.area_ids[r, a]),
                            view=(0.0, 0.0),
                            health=100,
                            enemies=enemies,
                            allies=allies,
                            objective=objective,
                            events=events,
                            loadout=batch.agents[a].loadout,
                            fog_present=batch.fog is not None,
                        )
                    )
                commands: list[Command] = list(self.policy(r, team, batch.seed + batch.first_round).act(observations))
                for a, command in zip(members, commands, strict=True):
                    move = command.move
                    if isinstance(move, PathToArea) and move.area != int(batch.geometry.ids[batch.goal[r, a]]):
                        batch.set_route(r, a, move.area, movement_of(self.factories[team]))
