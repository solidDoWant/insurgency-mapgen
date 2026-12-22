"""Level 1 skills as state machines: a goal and an observation in, a level-0 intent out.

The goals are "move to the objective by a route" (`FollowRoute` of `mapgen.sim.commander`), `ClearRoom`,
`HoldAngle` and `FallBack`. `SkillBrain` runs one team's bots, in the simulator and in the puppet brain
alike; it needs only observations, so a recorded stream gives the same intents in both. Its numbers are
`SkillParams` (`mapgen.sim.skill_params`); the human-likeness limits (`mapgen.sim.limits`) apply on top:

- a bot fires only after the reaction time, which is never below the engagement model's;
- a bot knows an enemy that a teammate saw only `SHARE_DELAY` seconds after the teammate saw it;
- a bot makes each decision `DECISION_NOISE` seconds early or late, and keeps its last intent between.

Clear a room: walk through the room's areas, stopping `room_pause` seconds at each to pie the corner
toward the next one. Hold an angle: stand at the area looking at the point and peek every `peek_period`
seconds; crouch when an enemy is near. Fall back: run to the area. A bot whose goal names a fall-back
area runs there when its health is below `fall_back_health`. Every skill engages a known enemy; on a route, a move
or a fall back the bot shoots at the enemy it sees and keeps walking.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from mapgen.sim.commander import FollowRoute, MoveTo
from mapgen.sim.intent import PEEK, PIE_CORNER, Intent, Primitive
from mapgen.sim.limits import DECISION_NOISE, RUN_SPEED, SHARE_DELAY, limit_reaction, limit_speed
from mapgen.sim.map import SimMap
from mapgen.sim.policy import DECISION_STEP, Observation, Vec3
from mapgen.sim.skill_params import SkillParams

# Seconds a teammate's sighting stays known after the last time it was seen.
SIGHT_MEMORY = 2.0


@dataclass(frozen=True)
class ClearRoom:
    """Walk through the nav areas of a room, in order, and look into each."""

    areas: tuple[int, ...]
    fall_back: int | None = None  # the area to run to when health is below `fall_back_health`


@dataclass(frozen=True)
class HoldAngle:
    """Hold the nav area `area` watching `point`."""

    area: int
    point: Vec3
    fall_back: int | None = None


@dataclass(frozen=True)
class FallBack:
    """Run to the nav area."""

    area: int


SkillGoal = FollowRoute | MoveTo | ClearRoom | HoldAngle | FallBack


@dataclass
class _Known:
    first: float
    last: float
    position: Vec3
    seen_by: int


@dataclass
class _Bot:
    goal: SkillGoal | None = None
    pointer: int = 0
    pause_until: float = -math.inf
    next_peek: float = -math.inf
    first_seen: float | None = None
    next_decision: float = -math.inf
    last: Intent = field(default_factory=Intent)


class SkillBrain:
    """The level-1 skills of one team for one round."""

    def __init__(self, sim_map: SimMap, params: SkillParams, seed: int) -> None:
        self.params = params.clamped()
        self.rng = np.random.default_rng(seed)
        self.centers = {a.id: a.center for a in sim_map.areas}
        self.bots: dict[int, _Bot] = {}
        self.known: dict[int, _Known] = {}

    def _share(self, observations: Sequence[Observation]) -> None:
        for o in observations:
            for c in o.enemies:
                k = self.known.get(c.id)
                if k is None or o.time - k.last > SIGHT_MEMORY:
                    self.known[c.id] = _Known(o.time, o.time, c.position, o.player)
                else:
                    k.last, k.position = o.time, c.position

    def _targets(self, o: Observation) -> list[tuple[int, Vec3, bool]]:
        """(id, position, seen by this bot) of every enemy the bot knows: those it sees first, then those it only
        remembers, each nearest first, ties to the lower id."""
        own = {c.id: c.position for c in o.enemies}
        found = [(i, p, True) for i, p in own.items()]
        for i, k in self.known.items():
            if i not in own and o.time - k.first >= SHARE_DELAY - 1e-9 and o.time - k.last <= SIGHT_MEMORY:
                found.append((i, k.position, False))
        return sorted(found, key=lambda t: (not t[2], math.dist(t[1], o.position), t[0]))

    def act(self, observations: Sequence[Observation], goals: dict[int, SkillGoal | None]) -> list[Intent]:
        """One intent per observation, in order; `goals` gives each bot's goal by player id."""
        self._share(observations)
        out = []
        for o in observations:
            bot = self.bots.setdefault(o.player, _Bot())
            if goals.get(o.player) != bot.goal:
                bot.goal, bot.pointer, bot.pause_until = goals.get(o.player), 0, -math.inf
            if o.time >= bot.next_decision - DECISION_STEP / 2:
                bot.last = self._decide(o, bot)
                lateness = float(self.rng.normal(0.0, DECISION_NOISE))
                bot.next_decision = o.time + DECISION_STEP + lateness
            out.append(bot.last)
        return out

    def _engage(self, o: Observation, bot: _Bot, crouch: bool = False) -> Intent | None:
        targets = self._targets(o)
        if not targets:
            bot.first_seen = None
            return None
        if bot.first_seen is None:
            bot.first_seen = o.time
        i, pos, seen = targets[0]
        ready = seen and o.time - bot.first_seen >= limit_reaction(self.params.reaction) - 1e-9
        return Intent(
            move_to=o.nav_area, crouch=crouch, aim_at=i if seen else None, aim_point=None if seen else pos, fire=ready
        )

    def _decide(self, o: Observation, bot: _Bot) -> Intent:
        goal, p = bot.goal, self.params
        speed = min(limit_speed(p.speed), RUN_SPEED)  # a skill never orders a sprint
        if goal is None:
            return self._engage(o, bot) or Intent()
        if isinstance(goal, ClearRoom | HoldAngle) and goal.fall_back is not None and o.health < p.fall_back_health:
            goal = FallBack(goal.fall_back)
        if isinstance(goal, FallBack):
            return self._on_the_way(o, bot, goal.area, speed)
        if isinstance(goal, MoveTo):
            return self._on_the_way(o, bot, goal.area, speed)
        if isinstance(goal, FollowRoute):
            return self._route(o, bot, goal, speed)
        if isinstance(goal, ClearRoom):
            return self._clear(o, bot, goal, speed)
        return self._hold(o, bot, goal, speed)

    def _route(self, o: Observation, bot: _Bot, goal: FollowRoute, speed: float) -> Intent:
        if not goal.waypoints or o.time < goal.depart_at:
            return Intent(move_to=o.nav_area)
        while bot.pointer < len(goal.waypoints) - 1 and o.nav_area == goal.waypoints[bot.pointer]:
            bot.pointer += 1
        return self._on_the_way(o, bot, goal.waypoints[bot.pointer], speed)

    def _on_the_way(self, o: Observation, bot: _Bot, to: int, speed: float) -> Intent:
        engaged = self._engage(o, bot)
        aim = engaged.aim_at if engaged else None
        return Intent(move_to=to, speed=speed, aim_at=aim, fire=bool(engaged and engaged.fire))

    def _clear(self, o: Observation, bot: _Bot, goal: ClearRoom, speed: float) -> Intent:
        engaged = self._engage(o, bot)
        if engaged is not None:
            return engaged
        if not goal.areas:
            return Intent()
        here = goal.areas[min(bot.pointer, len(goal.areas) - 1)]
        if o.nav_area == here and bot.pointer < len(goal.areas) - 1:
            if bot.pause_until == -math.inf:
                bot.pause_until = o.time + self.params.room_pause
            if o.time >= bot.pause_until:
                bot.pointer += 1
                bot.pause_until = -math.inf
            else:
                nxt = self.centers[goal.areas[bot.pointer + 1]]
                return Intent(move_to=here, speed=speed, primitive=Primitive(PIE_CORNER, nxt))
        return Intent(move_to=goal.areas[min(bot.pointer + (o.nav_area == here), len(goal.areas) - 1)], speed=speed)

    def _hold(self, o: Observation, bot: _Bot, goal: HoldAngle, speed: float) -> Intent:
        p = self.params
        targets = self._targets(o)
        near = bool(targets) and math.dist(targets[0][1], o.position) <= p.angle_crouch_range
        engaged = self._engage(o, bot, crouch=near)
        if engaged is not None:
            return engaged
        if o.nav_area != goal.area:
            return Intent(move_to=goal.area, speed=speed)
        if bot.next_peek == -math.inf:
            bot.next_peek = o.time + p.peek_period
        if o.time >= bot.next_peek:
            bot.next_peek = o.time + p.peek_period
            bot.pause_until = o.time + 1.5
        if o.time < bot.pause_until:
            return Intent(move_to=goal.area, speed=speed, primitive=Primitive(PEEK, goal.point))
        return Intent(move_to=goal.area, crouch=True, aim_point=goal.point)


__all__ = ["SIGHT_MEMORY", "ClearRoom", "FallBack", "HoldAngle", "SkillBrain", "SkillGoal"]
