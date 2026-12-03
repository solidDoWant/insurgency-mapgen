"""The scripted attacker and defender policies, through the shared policy interface.

Each policy is the three levels of the policy hierarchy put together: the team commander
(`mapgen.sim.commander`) gives each bot a role and a goal, a skill (`mapgen.sim.skills`) turns the goal
into intents, and motor control (`mapgen.sim.motor`) turns the intents into commands. The modules of the
levels describe the behaviour; the routes and the parameters are in `mapgen.sim.routes`.

Every random draw comes from the seeded generator of the policy, one per round and team, shared by the
levels. For each bot in turn the commander draws first, then the skill.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mapgen.sim import motor
from mapgen.sim.commander import (
    AttackCommander,
    BatchAttackCommander,
    BatchDefendCommander,
    DefendCommander,
    FollowRoute,
)
from mapgen.sim.map import SimMap
from mapgen.sim.policy import Command, Observation, Policy, StageState, TeamCommands, TeamPolicy, TeamStep
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams, stage_routes
from mapgen.sim.skills import BatchFollowRouteSkill, FollowRouteSkill, batch_go_to, go_to


class _Roster:
    """The players seen at the last call: a player missing now died, and a respawn starts over."""

    def __init__(self) -> None:
        self._previous: set[int] = set()

    def gone(self, observations: Sequence[Observation]) -> list[int]:
        here = {o.player for o in observations}
        gone = sorted(self._previous - here)
        self._previous = here
        return gone


class ScriptedAttackers:
    """One team of scripted attackers for one round."""

    def __init__(self, sim_map: SimMap, book: RouteBook, seed: int) -> None:
        self.params = book.params
        self.rng = np.random.default_rng(seed)
        self.commander = AttackCommander(sim_map, book, self.rng)
        self.skill = FollowRouteSkill(self.params, self.rng)
        self._roster = _Roster()

    def route_choice(self, player: int, stage: int) -> int | None:
        """The index (in `stage_routes` order) of the route this attacker was sent on in that stage."""
        return self.commander.chosen.get((player, stage))

    def act(self, observations: Sequence[Observation]) -> Sequence[Command]:
        for player in self._roster.gone(observations):
            self.commander.forget(player)
            self.skill.forget(player)
        ranks = {o.player: i for i, o in enumerate(sorted(observations, key=lambda o: o.player))}
        out = []
        for o in observations:
            goal = self.commander.order(o, ranks[o.player]).goal
            assert isinstance(goal, FollowRoute)
            out.append(motor.command(self.skill.intent(o, goal)))
        return out


class ScriptedDefenders:
    """One team of scripted defenders for one round."""

    def __init__(self, sim_map: SimMap, seed: int, params: ScriptedParams) -> None:
        self.params = params
        self.commander = DefendCommander(sim_map, params, np.random.default_rng(seed))
        self._roster = _Roster()

    def holds(self, stage: int) -> tuple[int, ...]:
        """The hold positions of a stage: walkable areas within the hold radius of the objective, by distance."""
        return self.commander.holds(stage)

    def act(self, observations: Sequence[Observation]) -> Sequence[Command]:
        for player in self._roster.gone(observations):
            self.commander.forget(player)
        return [motor.command(go_to(o, self.commander.order(o).goal)) for o in observations]


class BatchAttackers:
    """The scripted attackers of every round of a batch, as arrays: the same commands as `ScriptedAttackers`.

    Every round keeps its own generator and draws in the same order as the one-round form: by player, the
    group's route pick when it starts a stage, then the aggression draw when engaged and walking.
    """

    def __init__(self, sim_map: SimMap, book: RouteBook, seeds: Sequence[int]) -> None:
        self.params = book.params
        self.rngs = [np.random.default_rng(seed) for seed in seeds]
        self.commander = BatchAttackCommander(sim_map, book, self.rngs)
        self.skill = BatchFollowRouteSkill(self.params)

    def route_choice(self, r: int, player: int, stage: int) -> int | None:
        """The index (in `stage_routes` order) of the route this attacker of round `r` was sent on in that stage."""
        return self.commander.chosen.get((r, player, stage))

    def act_batch(self, step: TeamStep) -> TeamCommands:
        self.commander.shape(step.alive.shape)
        self.skill.shape(step.alive.shape)
        live = step.alive & step.active[:, None]
        # A player that died starts over when it respawns; a round without a living player is not called.
        dead = ~step.alive & live.any(axis=1)[:, None]
        self.commander.forget(dead)
        self.skill.forget(dead)
        rank = np.cumsum(live, axis=1) - 1
        begin = self.commander.due(step, live, rank)
        self.skill.restart(begin)
        engaged = self.skill.sense(step)
        draw = live & engaged & ~self.skill.stopped
        for r in np.flatnonzero((begin | draw).any(axis=1)):
            for i in np.flatnonzero(live[r]):
                if begin[r, i]:
                    self.commander.assign(int(r), int(i), step.players[i], int(rank[r, i]))
                if draw[r, i]:
                    self.skill.react(int(r), int(i), self.rngs[r])
        return motor.commands(self.skill.intents(step, live, engaged, self.commander.orders(live)))


class BatchDefenders:
    """The scripted defenders of every round of a batch, as arrays: the same commands as `ScriptedDefenders`."""

    def __init__(self, sim_map: SimMap, seeds: Sequence[int], params: ScriptedParams) -> None:
        self.params = params
        self.rngs = [np.random.default_rng(seed) for seed in seeds]
        self.commander = BatchDefendCommander(sim_map, params, self.rngs)

    def act_batch(self, step: TeamStep) -> TeamCommands:
        return motor.commands(batch_go_to(step, self.commander.orders(step)))


class ScriptedAttackerFactory:
    """A `PolicyFactory` for the attackers; routes are found once for all the rounds it builds."""

    def __init__(self, params: ScriptedParams = DEFAULT_PARAMS) -> None:
        self.book = RouteBook(params)

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        return ScriptedAttackers(sim_map, self.book, seed)

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> TeamPolicy:
        return BatchAttackers(sim_map, self.book, seeds)


class ScriptedDefenderFactory:
    """A `PolicyFactory` for the defenders."""

    def __init__(self, params: ScriptedParams = DEFAULT_PARAMS) -> None:
        self.params = params

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        return ScriptedDefenders(sim_map, seed, self.params)

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> TeamPolicy:
        return BatchDefenders(sim_map, seeds, self.params)


__all__ = [
    "DEFAULT_PARAMS",
    "BatchAttackers",
    "BatchDefenders",
    "ScriptedAttackerFactory",
    "ScriptedAttackers",
    "ScriptedDefenderFactory",
    "ScriptedDefenders",
    "ScriptedParams",
    "stage_routes",
]
