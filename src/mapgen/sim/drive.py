"""Run policies in a simulator batch: the tick hook that builds observations and applies commands.

Every `DECISION_STEP` the hook gives each team's living agents' observations
(built from the batch state: positions, the sight matrix, the active stage of
the checkpoint rules) to that team's policy of that round, and applies the
commands. A `PathToArea` command sends the agent on the quickest walk to the
area, once; the same target again changes nothing. Direction moves, stance, aim
and fire are not applied: the engagement model decides shooting. Each
(round, team) has its own policy, built from a seed derived from the batch
seed, the round and the team, so a round's play does not depend on the batch size.
"""

from __future__ import annotations

import numpy as np

from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.core import TICK, Batch, Bools
from mapgen.sim.map import SimMap
from mapgen.sim.policy import (
    DECISION_STEP,
    Command,
    Contact,
    Event,
    ObjectiveState,
    Observation,
    PathToArea,
    Policy,
    PolicyFactory,
    StageState,
    derive_seed,
)

_COUNTER = 2  # the checkpoint rules' counterattack phase
_EVERY = round(DECISION_STEP / TICK)


class PolicyDriver:
    """The tick hook; create one for each batch. Put it before the checkpoint rules in the hook list."""

    def __init__(
        self, sim_map: SimMap, factories: dict[int, PolicyFactory], rules: CheckpointRules | None = None
    ) -> None:
        self.sim_map = sim_map
        self.factories = factories
        self.rules = rules
        self.policies: dict[tuple[int, int], Policy] = {}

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

    def __call__(self, batch: Batch, sight: Bools) -> None:
        if batch.tick % _EVERY:
            return
        positions = batch.positions
        for r in range(positions.shape[0]):
            if batch.round_over[r]:
                continue
            objective = self._objective(r)
            counter = self.rules is not None and self.rules._ready and int(self.rules.phase[r]) == _COUNTER
            for team in sorted(self.factories):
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
                        )
                    )
                commands: list[Command] = list(self.policy(r, team, batch.seed).act(observations))
                for a, command in zip(members, commands, strict=True):
                    move = command.move
                    if isinstance(move, PathToArea) and move.area != int(batch.geometry.ids[batch.goal[r, a]]):
                        batch.set_route(r, a, move.area)
