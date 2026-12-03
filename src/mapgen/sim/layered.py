"""The opt-in layered policy: the scripted team commander and the new skills and motor control.

The default policies (`mapgen.sim.scripted`) keep the route and hold skills that calibration fitted. These
factories play the same commanders' orders through `SkillBrain` (`mapgen.sim.team_skills`) and level 0
instead: a route is walked to the objective, a hold becomes "hold an angle" toward the objective, a
counterattack is a move. They have only the one-round form, which `PolicyDriver` uses when a factory has
no batch form. Choose them where evolution or the engine confirmation needs the new levels.

Each round and team has one seeded generator, shared by the commander and the skills.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mapgen.sim import motor
from mapgen.sim.commander import AttackCommander, DefendCommander, FollowRoute, HoldArea, MoveTo, Order
from mapgen.sim.intent import Intent
from mapgen.sim.map import SimMap
from mapgen.sim.policy import Command, Observation, Policy, StageState
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams
from mapgen.sim.skill_params import SkillParams
from mapgen.sim.team_skills import HoldAngle, SkillBrain, SkillGoal

DEFAULT_SKILLS = SkillParams()


def _goal(sim_map: SimMap, o: Observation, order: Order) -> SkillGoal | None:
    goal = order.goal
    if isinstance(goal, HoldArea):
        stage = sim_map.stages[o.objective.index if o.objective is not None else 0]
        look = stage.objective.position if stage.objective is not None else o.position
        return HoldAngle(goal.area, look)
    if isinstance(goal, FollowRoute | MoveTo):
        return goal
    return None


class _Layered:
    def __init__(self, sim_map: SimMap, skills: SkillParams, seed: int) -> None:
        self.sim_map = sim_map
        self.rng = np.random.default_rng(seed)
        self.brain = SkillBrain(sim_map, skills, seed + 1)
        self._previous: set[int] = set()

    def _forget(self, gone: list[int]) -> None:
        raise NotImplementedError

    def _order(self, o: Observation, rank: int) -> Order:
        raise NotImplementedError

    def act(self, observations: Sequence[Observation]) -> Sequence[Command]:
        return [motor.command(i) for i in self.act_intents(observations)]

    def act_intents(self, observations: Sequence[Observation]) -> Sequence[Intent]:
        """The level-0 intents of one step; `act` gives the same step as commands."""
        here = {o.player for o in observations}
        gone = sorted(self._previous - here)
        self._previous = here
        for player in gone:
            self.brain.bots.pop(player, None)
        self._forget(gone)
        ranks = {o.player: i for i, o in enumerate(sorted(observations, key=lambda o: o.player))}
        goals = {o.player: _goal(self.sim_map, o, self._order(o, ranks[o.player])) for o in observations}
        return self.brain.act(observations, goals)


class LayeredAttackers(_Layered):
    def __init__(self, sim_map: SimMap, book: RouteBook, skills: SkillParams, seed: int) -> None:
        super().__init__(sim_map, skills, seed)
        self.commander = AttackCommander(sim_map, book, self.rng)

    def _forget(self, gone: list[int]) -> None:
        for player in gone:
            self.commander.forget(player)

    def _order(self, o: Observation, rank: int) -> Order:
        return self.commander.order(o, rank)


class LayeredDefenders(_Layered):
    def __init__(self, sim_map: SimMap, params: ScriptedParams, skills: SkillParams, seed: int) -> None:
        super().__init__(sim_map, skills, seed)
        self.commander = DefendCommander(sim_map, params, self.rng)

    def _forget(self, gone: list[int]) -> None:
        for player in gone:
            self.commander.forget(player)

    def _order(self, o: Observation, rank: int) -> Order:
        return self.commander.order(o)


class LayeredAttackerFactory:
    """A `PolicyFactory` for attackers that play through the new skills."""

    def __init__(self, params: ScriptedParams = DEFAULT_PARAMS, skills: SkillParams = DEFAULT_SKILLS) -> None:
        self.book = RouteBook(params)
        self.skills = skills

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        return LayeredAttackers(sim_map, self.book, self.skills, seed)


class LayeredDefenderFactory:
    """A `PolicyFactory` for defenders that play through the new skills."""

    def __init__(self, params: ScriptedParams = DEFAULT_PARAMS, skills: SkillParams = DEFAULT_SKILLS) -> None:
        self.params = params
        self.skills = skills

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        return LayeredDefenders(sim_map, self.params, self.skills, seed)


__all__ = ["LayeredAttackerFactory", "LayeredAttackers", "LayeredDefenderFactory", "LayeredDefenders"]
