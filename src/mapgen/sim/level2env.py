"""The level-2 training environment: a team commander gives orders about once a game second, and the
level-1 skills and level 0 play them in between.

`Level2Env` is a batch of rounds (episodes) of one stock simulator map on the JAX core. The learner is the
attackers' commander. Each re-plan it sees the team (`CommanderObs`: time, stage, who is alive and where, who
sees an enemy, the objective, and the episode's inputs) and gives one `Orders` row per attacker. Between
re-plans the level-1 skills (`mapgen.sim.jaxskills`, the scripted ones now, a frozen checkpoint later) turn
each bot's goal into level-1 intents at every decision step, and level 0 (`mapgen.sim.jaxmotor`) plays them.
The defenders are the scripted layered policy: the fixed benchmark the commander plays against.

The order encoding is behind one function, `goals_of`: an order is a kind (`ORDER_*`), a target and a start
time per bot, and only `goals_of` knows how that becomes a level-1 goal. The kinds are primitives: follow
one of the stage's routes, move to an area, hold an area. Nothing named a tactic exists: groups, flanks and
splits are what a policy makes of the orders of several bots.

What an episode samples (`sample_episode`, from the seed, one draw for the rounds of one environment):
each agent's skill (applied as the engagement model's reaction time), the team skill composition, the server
settings (within about +-50% of the stage's settings; switches take both states) and the commander knobs
(`CommanderKnobs`). All of them are in `CommanderObs`, so a policy can adapt to them. The re-plan interval, the
group limit and the number of routes considered change what happens; the other commander knobs are inputs
only until a commander that uses them exists.

`scripted_commander` is the scripted attackers' commander (`mapgen.sim.routes.ScriptedParams`) as a
`CommanderPolicy`, for the warm start and as the benchmark. It is a function of the observation alone.

Rewards, the exam and training are not here.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core import TICK, AgentSpec
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.jaxlayered import (
    LayeredParams,
    LayeredState,
    layered_defenders,
    layered_params,
)
from mapgen.sim.jaxmotor import command
from mapgen.sim.jaxscripted import (
    AttackTables,
    attack_tables,
    defend_state,
    defend_tables,
    pick_weighted,
)
from mapgen.sim.jaxskills import (
    FOLLOW_ROUTE,
    HOLD_ANGLE,
    MOVE_TO,
    NO_GOAL,
    Goals,
    SkillState,
    no_goals,
    skill_state,
    skills,
)
from mapgen.sim.map import SimMap
from mapgen.sim.policy import DECISION_STEP, TeamObservations
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams
from mapgen.sim.settings import ROUND_SERVER, GameSettings
from mapgen.sim.skill_params import SkillParams

ORDER_NONE, ORDER_ROUTE, ORDER_MOVE, ORDER_HOLD = range(4)

# The level-2 stages of the curriculum. Each turns on only what it teaches.
LEVEL2_STAGES: Final = (
    CurriculumStage(
        "level2-many-v-many-respawns",
        Features(respawns=True, counterattacks=False, objectives="none"),
    ),
    CurriculumStage(
        "level2-one-checkpoint",
        Features(respawns=True, counterattacks=False, objectives="capture", stages=1),
    ),
    CurriculumStage(
        "level2-several-checkpoints",
        Features(respawns=True, counterattacks=False, objectives="capture"),
    ),
    CurriculumStage(
        "level2-caches",
        Features(respawns=True, counterattacks=False, objectives="cache"),
    ),
    CurriculumStage(
        "level2-counterattacks",
        Features(respawns=True, counterattacks=True, objectives="all"),
    ),
)

COMPOSITIONS: Final = ("all_low", "all_high", "mixed", "strong_attackers", "strong_defenders")
# A bot's skill runs from 0 (slowest) to 1 (fastest); its reaction time runs from the slowest to the fastest.
SLOWEST_REACTION, FASTEST_REACTION = 0.6, 0.15
SETTING_NAMES: Final = (
    "capture_time",
    "cache_destroy_time",
    "counterattack_delay",
    "counterattack_duration",
    "wave_count_attackers",
    "wave_count_defenders",
    "bm2_respawn",
)
# Seconds of play between two commander calls at the shortest re-plan interval.
COMMANDER_STEP: Final = 1.0


class Level2EnvError(ValueError):
    """A configuration the environment cannot run."""


@dataclass(frozen=True)
class CommanderKnobs:
    """The commander's difficulty settings, sampled per episode and given to the policy as inputs."""

    replan_interval: float = 1.0  # seconds between decisions
    latency: float = 0.0  # seconds an order arrives late
    report_delay: float = 0.0  # age of the picture, seconds
    report_drop: float = 0.0  # chance a report is lost
    history: float = 30.0  # seconds of history attended over
    adapts: float = 0.0  # 1 when it adapts to the opponent's patterns within a round
    temperature: float = 0.0  # decision noise
    sync_jitter: float = 0.0  # timing jitter on coordinated orders, seconds
    max_groups: float = 4.0  # 1 means everyone together
    sync: float = 1.0  # 1 when synchronised orders are available
    routes_considered: float = 4.0

    def vector(self) -> list[float]:
        return [float(getattr(self, name)) for name in KNOB_NAMES]


KNOB_NAMES: Final = tuple(f for f in CommanderKnobs.__dataclass_fields__)
# name -> (lowest, highest) sampled uniformly per episode; a name that is 0 or 1 in the range is a switch.
KNOB_RANGES: Final[dict[str, tuple[float, float]]] = {
    "replan_interval": (1.0, 10.0),
    "latency": (0.0, 3.0),
    "report_delay": (0.0, 5.0),
    "report_drop": (0.0, 0.3),
    "history": (5.0, 60.0),
    "adapts": (0.0, 1.0),
    "temperature": (0.0, 1.0),
    "sync_jitter": (0.0, 2.0),
    "max_groups": (1.0, 4.0),
    "sync": (0.0, 1.0),
    "routes_considered": (1.0, 4.0),
}
_WHOLE_KNOBS: Final = ("max_groups", "routes_considered", "adapts", "sync")


@dataclass(frozen=True)
class Level2Config:
    """The configuration of a level-2 environment."""

    stage: CurriculumStage = LEVEL2_STAGES[2]
    attackers: int = 6
    defenders: int = 6
    rounds: int = 4
    time_limit: float | None = None
    # The settings the stages' switches start from: the round server's, with counterattacks allowed.
    settings: GameSettings = field(default_factory=lambda: replace(ROUND_SERVER, counterattack_disable=False))
    # The share of its value a numeric server setting varies by.
    settings_spread: float = 0.5
    knob_ranges: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(KNOB_RANGES))
    scripted: ScriptedParams = DEFAULT_PARAMS

    def __post_init__(self) -> None:
        if self.attackers < 1 or self.defenders < 1 or self.rounds < 1:
            raise Level2EnvError("attackers, defenders and rounds must each be at least 1")
        if sorted(self.knob_ranges) != sorted(KNOB_NAMES):
            raise Level2EnvError(f"knob_ranges must name exactly {list(KNOB_NAMES)}")
        if not 0.0 <= self.settings_spread < 1.0:
            raise Level2EnvError("settings_spread must be at least 0 and below 1")


@dataclass(frozen=True)
class Episode:
    """What one reset sampled: the inputs of the policies."""

    composition: str
    skill: tuple[float, ...]  # per agent, attackers first
    settings: GameSettings
    knobs: CommanderKnobs

    def settings_vector(self) -> list[float]:
        return [float(getattr(self.settings, name)) for name in SETTING_NAMES]


def sample_episode(config: Level2Config, seed: int) -> Episode:
    """The skills, composition, server settings and commander knobs of an episode: the same for the same seed."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    composition = str(rng.choice(COMPOSITIONS))
    count = config.attackers + config.defenders
    levels = rng.choice([0.0, 0.5, 1.0], size=count)
    low, high = 0.0, 1.0
    skill = {
        "all_low": np.full(count, low),
        "all_high": np.full(count, high),
        "mixed": levels,
        "strong_attackers": np.r_[np.full(config.attackers, high), np.full(config.defenders, low)],
        "strong_defenders": np.r_[np.full(config.attackers, low), np.full(config.defenders, high)],
    }[composition]
    spread = config.settings_spread
    base = config.settings

    def around(value: float) -> float:
        return float(value * rng.uniform(1.0 - spread, 1.0 + spread))

    def whole(value: int) -> int:
        return round(around(float(value)))

    settings = replace(
        base,
        capture_time=around(base.capture_time),
        cache_destroy_time=around(base.cache_destroy_time),
        counterattack_delay=around(base.counterattack_delay),
        counterattack_duration=around(base.counterattack_duration),
        wave_count_attackers=whole(base.wave_count_attackers),
        wave_count_defenders=whole(base.wave_count_defenders),
        bm2_respawn=bool(rng.integers(0, 2)),
    )
    drawn: dict[str, float] = {}
    for name in KNOB_NAMES:
        lowest, highest = config.knob_ranges[name]
        value = float(rng.uniform(lowest, highest))
        drawn[name] = float(round(value)) if name in _WHOLE_KNOBS else value
    return Episode(composition, tuple(float(s) for s in skill), settings, CommanderKnobs(**drawn))


def reaction_of(skill: float) -> float:
    """The reaction time of a bot of that skill, seconds."""
    return SLOWEST_REACTION + (FASTEST_REACTION - SLOWEST_REACTION) * skill


class Orders(NamedTuple):
    """One order per attacker (P, or R x P in a batch): `kind` (`ORDER_*`), `target` (a route index for
    `ORDER_ROUTE`, a nav area id for the others) and `depart_at` (game seconds, when a route starts)."""

    kind: Any
    target: Any
    depart_at: Any


def no_orders(players: int) -> Orders:
    return Orders(
        jnp.full(players, ORDER_NONE, jnp.int32), jnp.full(players, -1, jnp.int32), jnp.zeros(players, jnp.float32)
    )


def goals_of(orders: Orders, tables: AttackTables, looks: Any, stage: Any, width: int) -> Goals:
    """The level-1 goals of one round's orders: the one place that knows the order encoding.

    `stage` is the objective's index, `looks` (S x 3) is what a hold watches. A route order that names no
    route of the stage gives no goal."""
    players = orders.kind.shape[0]
    routes = tables.waypoints.shape[1]
    route = jnp.clip(orders.target, 0, routes - 1)
    has_route = (orders.kind == ORDER_ROUTE) & (orders.target >= 0) & (orders.target < routes)
    count = jnp.where(has_route, tables.lengths[stage, route], 0)
    has_route &= count > 0
    row = jnp.where(has_route[:, None], tables.waypoints[stage, route], -1)
    kind = jnp.select(
        [has_route, orders.kind == ORDER_MOVE, orders.kind == ORDER_HOLD],
        [FOLLOW_ROUTE, MOVE_TO, HOLD_ANGLE],
        NO_GOAL,
    )
    look = jnp.broadcast_to(looks[stage], (players, 3))
    return no_goals(players, width)._replace(
        kind=kind.astype(jnp.int32),
        area=jnp.where((kind == MOVE_TO) | (kind == HOLD_ANGLE), orders.target, -1).astype(jnp.int32),
        point=jnp.where(jnp.isnan(look), 0.0, look).astype(jnp.float32),
        waypoints=row.astype(jnp.int32),
        count=count.astype(jnp.int32),
        depart_at=orders.depart_at.astype(jnp.float32),
    )


class CommandedState(NamedTuple):
    """The commanded attackers' state: the standing orders (first, so the environment can set them) and the skills'."""

    orders: Orders
    skills: SkillState


def _stage(obs: TeamObservations) -> jax.Array:
    return jnp.where(obs.objective_index >= 0, obs.objective_index, 0)


def _commanded_attack(
    bound: tuple[AttackTables, Any],
    obs: TeamObservations,
    state: CommandedState,
    params: LayeredParams,
    key: jax.Array,
) -> tuple[Any, CommandedState]:
    tables, looks = bound
    width = tables.waypoints.shape[2]
    goals = goals_of(state.orders, tables, looks, _stage(obs), width)
    live = obs.alive & obs.active
    goals = goals._replace(kind=jnp.where(live, goals.kind, NO_GOAL).astype(jnp.int32))
    intents, skill = skills(obs, goals, state.skills, params.skills, key)
    return command(intents), CommandedState(state.orders, skill)


class CommanderObs(NamedTuple):
    """What the commander sees, with a leading axis of rounds (R) and P attackers."""

    time: Any  # R: game seconds
    stage: Any  # R: the objective's index
    stage_time: Any  # R: seconds since the stage began
    alive: Any  # R x P
    area: Any  # R x P: the nav area id of each attacker
    position: Any  # R x P x 3
    sees_enemy: Any  # R x P
    objective_progress: Any  # R
    counterattack: Any  # R
    skill: Any  # R x P: each attacker's skill, 0 to 1
    enemy_skill: Any  # R x D: each defender's skill
    knobs: Any  # R x len(KNOB_NAMES)
    settings: Any  # R x len(SETTING_NAMES)
    key: Any  # R: one random key per round and decision


CommanderPolicy = Callable[[CommanderObs], Orders]


def scripted_commander(
    sim_map: SimMap, params: ScriptedParams = DEFAULT_PARAMS, tables: AttackTables | None = None
) -> CommanderPolicy:
    """The scripted attackers' commander as a policy.

    Bots go in groups of `params.group_size` by player index (at most `max_groups` groups, from the knobs),
    each group on one route picked by the `spread` rule among the first `routes_considered`, leaving
    `spacing_seconds` apart."""
    tables = tables or attack_tables(sim_map, RouteBook(params))
    group_size = max(params.group_size, 1)
    names = {name: i for i, name in enumerate(KNOB_NAMES)}

    def one(  # noqa: PLR0917
        key: jax.Array, stage: jax.Array, stage_time: jax.Array, now: jax.Array, knobs: jax.Array, players: int
    ) -> Orders:
        routes_total = (tables.lengths[stage] > 0).sum()
        routes = jnp.minimum(routes_total, knobs[names["routes_considered"]].astype(jnp.int32))
        k = jnp.arange(tables.lengths.shape[1])
        weights = jnp.where(k < routes, params.spread / jnp.maximum(routes, 1), 0.0) + jnp.where(
            k == 0, 1.0 - params.spread, 0.0
        )
        rank = jnp.arange(players)
        max_groups = jnp.maximum(knobs[names["max_groups"]].astype(jnp.int32), 1)
        group = jnp.minimum(rank // group_size, max_groups - 1)
        keys = jax.vmap(lambda g: jax.random.fold_in(jax.random.fold_in(key, stage), g))(jnp.arange(players))
        picks = jax.vmap(lambda kk: pick_weighted(kk, weights, 1)[0])(keys)
        has = routes > 0
        depart = now - stage_time + (rank % group_size) * params.spacing_seconds
        return Orders(
            jnp.full(players, jnp.where(has, ORDER_ROUTE, ORDER_NONE), jnp.int32),
            jnp.where(has, picks[group], -1).astype(jnp.int32),
            depart.astype(jnp.float32),
        )

    def policy(obs: CommanderObs) -> Orders:
        players = obs.alive.shape[1]
        return jax.vmap(lambda k, s, st, t, kn: one(k, s, st, t, kn, players))(
            obs.key, obs.stage, obs.stage_time, obs.time, obs.knobs
        )

    return jax.jit(policy)


class Level2Env:
    """A batch of level-2 episodes: build one to reset, then `step` it with a commander policy."""

    def __init__(self, sim_map: SimMap, config: Level2Config, seed: int, *, first_round: int = 0) -> None:
        features = config.stage.features
        if sim_map.attacking_team is None:
            raise Level2EnvError(f"map {sim_map.map_name!r} has no attacking team")
        self.config = config
        self.seed = seed
        self.sim_map = features.play_map(sim_map)
        self.episode = sample_episode(config, seed)
        self.settings = features.game_settings(self.episode.settings)
        stage0 = self.sim_map.stages[0]
        if stage0.attacker_spawn is None or stage0.defender_spawn is None:
            raise Level2EnvError("the first stage has no spawn zones")
        self.attack_team = sim_map.attacking_team
        self.defend_team = next(t for t in (2, 3) if t != self.attack_team)
        a_areas, d_areas = stage0.attacker_spawn.nav_areas, stage0.defender_spawn.nav_areas
        agents = [AgentSpec(self.attack_team, ((a_areas[i % len(a_areas)],),)) for i in range(config.attackers)] + [
            AgentSpec(self.defend_team, ((d_areas[i % len(d_areas)],),)) for i in range(config.defenders)
        ]
        self.rules = JaxCheckpointRules(self.sim_map, self.settings)
        self.tables = attack_tables(self.sim_map, RouteBook(config.scripted))
        self.policies = self._policies(len(agents))
        engage = JaxEngagement(["rifle"] * len(agents), reactions=[reaction_of(s) for s in self.episode.skill])
        self.batch = JaxBatch(
            self.sim_map,
            agents,
            seed=seed,
            rounds=config.rounds,
            first_round=first_round,
            time_limit=self.rules.time_limit if config.time_limit is None else config.time_limit,
            hooks=(self.policies, engage, self.rules),
            ends_on_arrival=False,
        )
        self._keys = jax.random.split(jax.random.key(seed), config.rounds)
        self._decisions = 0
        self._next_replan = 0.0
        self._last_stage = np.full(config.rounds, -1, np.int32)
        self._stage_began = np.zeros(config.rounds, np.float32)

    def _policies(self, agents: int) -> JaxPolicies:
        sim, config = self.sim_map, self.config
        attack = self.tables
        defend = defend_tables(sim, config.scripted)
        named = np.concatenate([np.asarray(t).ravel() for t in (attack.waypoints, defend.holds, defend.objective)])
        looks = jnp.asarray(
            [st.objective.position if st.objective is not None else (np.nan, np.nan, np.nan) for st in sim.stages]
            or [(np.nan, np.nan, np.nan)],
            jnp.float32,
        )
        width = attack.waypoints.shape[2]

        def attack_init(players: int) -> CommandedState:
            return CommandedState(no_orders(players), skill_state(players, agents, width))

        def defend_init(players: int) -> LayeredState:
            return LayeredState(defend_state(players), skill_state(players, agents, 1))

        teams = {
            self.attack_team: JaxTeam(
                functools.partial(_commanded_attack, (attack, looks)),
                attack_init,
                layered_params(config.scripted, SkillParams()),
            ),
            self.defend_team: JaxTeam(
                layered_defenders(defend, looks), defend_init, layered_params(config.scripted, SkillParams())
            ),
        }
        return JaxPolicies(sim, teams, sorted({int(a) for a in named if a >= 0}))

    # -- the commander's side

    @property
    def time(self) -> float:
        return float(self.batch.time)

    @property
    def done(self) -> bool:
        return bool(self.batch.finished)

    def _players(self) -> np.ndarray[Any, Any]:
        return np.flatnonzero(self.batch.team == self.attack_team)

    def observation(self) -> CommanderObs:
        """What the commander sees now. The key changes with each decision."""
        batch, rounds = self.batch, self.config.rounds
        state = batch.state
        players = self._players()
        stage = np.asarray(state["stage"], np.int32)
        changed = stage != self._last_stage
        self._stage_began = np.where(changed, np.float32(self.time), self._stage_began)
        self._last_stage = stage
        skill = np.asarray(self.episode.skill, np.float32)
        keys = jax.vmap(lambda k: jax.random.fold_in(k, self._decisions))(self._keys)
        return CommanderObs(
            time=jnp.full(rounds, self.time, jnp.float32),
            stage=jnp.asarray(stage),
            stage_time=jnp.asarray(np.float32(self.time) - self._stage_began),
            alive=jnp.asarray(np.asarray(state["alive"])[:, players]),
            area=jnp.asarray(batch.area_ids[:, players].astype(np.int32)),
            position=jnp.asarray(np.asarray(state["positions"])[:, players]),
            sees_enemy=jnp.asarray(np.asarray(state["seen_enemy"])[:, players] >= 0),
            objective_progress=jnp.asarray(np.asarray(state["objective_progress"], np.float32)),
            counterattack=jnp.asarray(np.asarray(state["counterattack"])),
            skill=jnp.broadcast_to(skill[players], (rounds, len(players))),
            enemy_skill=jnp.broadcast_to(skill[len(players) :], (rounds, len(skill) - len(players))),
            knobs=jnp.broadcast_to(jnp.asarray(self.episode.knobs.vector(), jnp.float32), (rounds, len(KNOB_NAMES))),
            settings=jnp.broadcast_to(
                jnp.asarray(self.episode.settings_vector(), jnp.float32), (rounds, len(SETTING_NAMES))
            ),
            key=keys,
        )

    def set_orders(self, orders: Orders) -> None:
        """Give the attackers these orders (R x P arrays). The level-1 skills play them from the next tick."""
        own = self.batch.hook_state[0]
        players = len(self._players())
        for k, (name, value) in enumerate(zip(Orders._fields, orders, strict=True)):
            leaf = own[f"state.{self.attack_team}.{k}"]
            new = np.asarray(value)
            if new.shape != leaf.shape:
                raise Level2EnvError(f"orders.{name} must have shape {(self.config.rounds, players)}, not {new.shape}")
            own[f"state.{self.attack_team}.{k}"] = new.astype(leaf.dtype)

    def standing_orders(self) -> Orders:
        """The orders the attackers hold now, R x P."""
        tree = self.policies._tree[self.attack_team]
        own = self.batch.hook_state[0]
        state = jax.tree_util.tree_unflatten(
            tree, [own[f"state.{self.attack_team}.{k}"] for k in range(tree.num_leaves)]
        )
        orders: Orders = state.orders
        return orders

    def move_areas(self) -> np.ndarray[Any, Any]:
        """The area each attacker's level-1 skill last sent it to (-1 for none), R x P."""
        return np.asarray(self.batch.hook_state[0][f"move_area.{self.attack_team}"])

    def tick(self) -> None:
        """One level-1 step (a decision step of the policies)."""
        self.batch.step()

    def step(self, commander: CommanderPolicy | None = None) -> None:
        """Ask the commander when its re-plan is due (its `replan_interval` knob), then play one second."""
        if commander is not None and self.time + 1e-6 >= self._next_replan:
            self.set_orders(commander(self.observation()))
            self._decisions += 1
            self._next_replan = self.time + max(self.episode.knobs.replan_interval, COMMANDER_STEP)
        for _ in range(max(1, round(COMMANDER_STEP / max(TICK, DECISION_STEP)))):
            if self.done:
                break
            self.tick()

    def play(self, commander: CommanderPolicy | None, seconds: float | None = None) -> None:
        """Step until the rounds end or `seconds` of game time have passed."""
        limit = math.inf if seconds is None else self.time + seconds
        while not self.done and self.time < limit - 1e-6:
            self.step(commander)

    def outcomes(self) -> list[dict[str, Any]]:
        """The checkpoint rules' result of each round."""
        out = self.rules.document(self.batch)["rounds"]
        assert isinstance(out, list)
        return out


__all__ = [
    "COMPOSITIONS",
    "KNOB_NAMES",
    "LEVEL2_STAGES",
    "ORDER_HOLD",
    "ORDER_MOVE",
    "ORDER_NONE",
    "ORDER_ROUTE",
    "SETTING_NAMES",
    "CommanderKnobs",
    "CommanderObs",
    "CommanderPolicy",
    "Episode",
    "Level2Config",
    "Level2Env",
    "Level2EnvError",
    "Orders",
    "goals_of",
    "no_orders",
    "reaction_of",
    "sample_episode",
    "scripted_commander",
]
