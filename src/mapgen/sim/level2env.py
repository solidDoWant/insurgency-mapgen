"""The level-2 training environment: a team commander gives orders about once a game second, and the
level-1 skills and level 0 play them in between.

`Level2Env` is a batch of rounds (episodes) of one stock simulator map on the JAX core. The learner is the
attackers' commander. Each re-plan it sees the team (`CommanderObs`: time, stage, who is alive and where, who
sees an enemy, the objective, and the episode's inputs) and gives one `Orders` row per attacker. Between
re-plans the level-1 skills (`mapgen.sim.jaxskills`, the scripted ones now, a frozen checkpoint later) turn
each bot's goal into level-1 intents at every decision step, and level 0 (`mapgen.sim.jaxmotor`) plays them.
The defenders are the scripted layered policy: the fixed benchmark the commander plays against.

The order encoding is behind one function, `goals_of`. An order is one row per bot: a group, a goal area
*X*, a route (or none: the shortest walk), a posture (`POSTURE_*`), a start delay and an optional group to
synchronise with, and a utility (smoke or an explosive, thrown at a utility area; masked off unless the
stage's explosives switch for that kind is on and the bot carries one).
`goals_of` maps the posture to a level-1 goal by a fixed table (aggressive: follow the
route; cautious: clear the rooms on it; hold: hold *X*; overwatch: hold *X* and watch another group's goal
area). Bots of one group that hold the same *X* spread over the areas within `HOLD_SPREAD` units of it,
nearest first. `depart_times` turns delays and syncs into start times when orders change; a synced bot
arrives with the group it names by the walk table's travel times, give or take the `sync_jitter` knob.
Nothing named a tactic exists: flanks and splits are what a policy makes of the orders of several bots.

The reward (`step`) is outcomes only and zero-sum: objectives taken, objectives kept through their counterattack,
the round won, enemy lives taken and own lives lost. No term names an order, a route, a posture or a place.

What an episode samples (`sample_episode`, from the seed, one draw for the rounds of one environment):
each agent's skill (applied as the engagement model's reaction time), the team skill composition, the server
settings (`mapgen.sim.settings.sample_settings`) and the commander knobs
(`CommanderKnobs`). All of them are in `CommanderObs`, so a policy can adapt to them. The re-plan interval, the
group limit and the number of routes considered change what happens; the other commander knobs are inputs
only until a commander that uses them exists.

`scripted_commander` is the scripted attackers' commander (`mapgen.sim.routes.ScriptedParams`) as a
`CommanderPolicy`, for the warm start and as the benchmark. It is a function of the observation alone.

Training is not here; the exam is `mapgen.sim.level2exam`.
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
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from mapgen.sim.core import TICK, AgentSpec
from mapgen.sim.explosive_use import KINDS
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.jaxbatch import JaxBatch, JaxCheckpointRules, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.jaxexplosives import JaxExplosives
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
    CLEAR_ROOM,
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
from mapgen.sim.settings import ROUND_SERVER, GameSettings, sample_settings
from mapgen.sim.skill_params import SkillParams
from mapgen.sim.walks import walk_graph

POSTURE_NONE, POSTURE_AGGRESSIVE, POSTURE_CAUTIOUS, POSTURE_HOLD, POSTURE_OVERWATCH = range(5)
# A utility order is `UTILITY_NONE`, or 1 + the index of an explosive kind (`mapgen.sim.explosive_use.KINDS`).
UTILITY_NONE: Final = 0
# What each agent carries in a stage with explosives: the one fixed kit.
DEFAULT_KIT: Final = (("frag", 1), ("smoke", 1), ("launcher", 1))
# A hold spreads over the areas this close to its goal area (game units).
HOLD_SPREAD: Final = 600.0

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
# The checkpoint rules' round outcome when the defenders retake the objective.
_RETAKEN: Final = 2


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
class RewardWeights:
    """Outcome rewards of the attackers (the defenders get the opposite): an objective taken, the round won,
    an enemy life taken or an own life lost (from any cause, friendly fire included)."""

    objective: float = 1.0
    win: float = 3.0
    life: float = 0.05
    kept: float = 1.0  # an objective held through its counterattack


class StepReward(NamedTuple):
    """The reward of one commander step, per round (R)."""

    attack: Any
    defend: Any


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
    knob_ranges: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(KNOB_RANGES))
    scripted: ScriptedParams = DEFAULT_PARAMS
    kit: tuple[tuple[str, int], ...] = DEFAULT_KIT
    reward: RewardWeights = field(default_factory=RewardWeights)

    def __post_init__(self) -> None:
        if self.attackers < 1 or self.defenders < 1 or self.rounds < 1:
            raise Level2EnvError("attackers, defenders and rounds must each be at least 1")
        if sorted(self.knob_ranges) != sorted(KNOB_NAMES):
            raise Level2EnvError(f"knob_ranges must name exactly {list(KNOB_NAMES)}")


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
    # The stage's switches decide whether counterattacks happen; the draw covers the rest.
    settings = replace(
        sample_settings(int(rng.integers(2**31 - 1)), config.settings),
        counterattack_disable=config.settings.counterattack_disable,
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
    """One order per attacker (P, or R x P in a batch): its `group`, goal `area` (a nav area id, -1 for
    none), `route` (an index in the stage's routes, -1 for the shortest walk), `posture` (`POSTURE_*`; none is
    no order), `start_delay` (game seconds after the decision) and `sync_with` (a group the bot arrives with,
    -1 for none), `utility` (`UTILITY_NONE`, or 1 + an explosive kind: the bot throws one at `utility_area`, a
    nav area id) and `utility_area` (-1 for none). A utility order the stage or the bot's kit does not allow
    is masked off when the orders are set."""

    group: Any
    area: Any
    route: Any
    posture: Any
    start_delay: Any
    sync_with: Any
    utility: Any
    utility_area: Any


def no_orders(players: int) -> Orders:
    return Orders(
        jnp.zeros(players, jnp.int32),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, POSTURE_NONE, jnp.int32),
        jnp.zeros(players, jnp.float32),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, UTILITY_NONE, jnp.int32),
        jnp.full(players, -1, jnp.int32),
    )


class AreaCenters(NamedTuple):
    """The map's nav area ids (ascending) and the centre of each."""

    ids: Any
    centers: Any


def area_centers(sim_map: SimMap) -> AreaCenters:
    areas = sorted(sim_map.areas, key=lambda a: a.id)
    return AreaCenters(
        jnp.asarray([a.id for a in areas], jnp.int32), jnp.asarray([a.center for a in areas], jnp.float32)
    )


def _center(where: AreaCenters, area: Any) -> Any:
    i = jnp.clip(jnp.searchsorted(where.ids, area), 0, where.ids.shape[0] - 1)
    return jnp.where((where.ids[i] == area)[..., None], where.centers[i], jnp.nan)


def goals_of(  # noqa: PLR0917
    orders: Orders,
    depart_at: Any,
    tables: AttackTables,
    looks: Any,
    where: AreaCenters,
    stage: Any,
    width: int,
) -> Goals:
    """The level-1 goals of one round's orders: the one place that knows the order encoding.

    `stage` is the objective's index, `looks` (S x 3) is what a hold watches by default, `depart_at` (P) is when
    each bot leaves. An order whose posture needs a goal and has none gives no goal."""
    players = orders.posture.shape[0]
    routes = tables.waypoints.shape[1]
    route = jnp.clip(orders.route, 0, routes - 1)
    count = jnp.where((orders.route >= 0) & (orders.route < routes), tables.lengths[stage, route], 0)
    has_route = count > 0
    row = jnp.where(has_route[:, None], tables.waypoints[stage, route], -1)
    has_area = orders.area >= 0
    walks = (orders.posture == POSTURE_AGGRESSIVE) | (orders.posture == POSTURE_CAUTIOUS)
    holds = (orders.posture == POSTURE_HOLD) | (orders.posture == POSTURE_OVERWATCH)
    kind = jnp.select(
        [
            walks & has_route & (orders.posture == POSTURE_AGGRESSIVE),
            walks & has_route,
            walks & has_area,
            holds & has_area,
        ],
        [FOLLOW_ROUTE, CLEAR_ROOM, MOVE_TO, HOLD_ANGLE],
        NO_GOAL,
    ).astype(jnp.int32)
    # What an overwatch watches: the goal of the group it is synced with, else of the nearest bot of another group.
    goal_at = _center(where, orders.area)
    ordered = orders.posture != POSTURE_NONE
    other = ordered[None, :] & (orders.group[None, :] != orders.group[:, None]) & has_area[None, :]
    distance = jnp.where(other, jnp.linalg.norm(goal_at[None, :] - goal_at[:, None], axis=-1), jnp.inf)
    distance = jnp.where(jnp.isnan(distance), jnp.inf, distance)
    named = ordered[None, :] & (orders.group[None, :] == orders.sync_with[:, None]) & has_area[None, :]
    nearest = jnp.argmin(distance, axis=1)
    watched = jnp.where(named.any(axis=1), jnp.argmax(named, axis=1), nearest)
    can_watch = named.any(axis=1) | other.any(axis=1)
    default = jnp.broadcast_to(looks[stage], (players, 3))
    watching = jnp.where((orders.posture == POSTURE_OVERWATCH)[:, None] & can_watch[:, None], goal_at[watched], default)
    point = jnp.where(jnp.isnan(watching), 0.0, watching)
    centers = jnp.where(
        (kind == CLEAR_ROOM)[:, None, None],
        jnp.where(jnp.isnan(_center(where, row)), 0.0, _center(where, row)),
        0.0,
    )
    # Bots of a group that hold the same area take the areas near it in turn, nearest first.
    same = (
        holds[None, :]
        & holds[:, None]
        & (orders.group[None, :] == orders.group[:, None])
        & (orders.area[None, :] == orders.area[:, None])
    )
    rank = jnp.tril(same, -1).sum(axis=1)
    gap = jnp.linalg.norm(where.centers[None, :, :] - goal_at[:, None, :], axis=-1)
    gap = jnp.where(jnp.isnan(gap), jnp.inf, gap)
    near = gap <= HOLD_SPREAD
    closest = jnp.argsort(gap, axis=1)
    spot = jnp.take_along_axis(closest, (rank % jnp.maximum(near.sum(axis=1), 1))[:, None], axis=1)[:, 0]
    hold_area = jnp.where(holds & has_area & near.any(axis=1), where.ids[spot], orders.area)
    return no_goals(players, width)._replace(
        kind=kind,
        area=jnp.where(kind == MOVE_TO, orders.area, jnp.where(kind == HOLD_ANGLE, hold_area, -1)).astype(jnp.int32),
        point=point.astype(jnp.float32),
        waypoints=jnp.where(((kind == FOLLOW_ROUTE) | (kind == CLEAR_ROOM))[:, None], row, -1).astype(jnp.int32),
        count=jnp.where((kind == FOLLOW_ROUTE) | (kind == CLEAR_ROOM), count, 0).astype(jnp.int32),
        depart_at=depart_at.astype(jnp.float32),
        centers=centers.astype(jnp.float32),
    )


def depart_times(
    orders: Orders,
    travel: np.ndarray[Any, Any],
    now: float,
    jitter: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    """When each bot of one round leaves (game seconds, P): `now` plus its start delay, and for a bot that
    syncs with a group, late enough that it arrives with the last bot of that group, give or take its `jitter`
    (P, seconds; never before `now`).

    `travel` (P) is how many seconds each bot walks to its goal area."""
    delay = np.asarray(orders.start_delay, np.float64)
    group, sync = np.asarray(orders.group), np.asarray(orders.sync_with)
    ordered = np.asarray(orders.posture) != POSTURE_NONE
    walk = np.asarray(travel, np.float64)
    leave = now + delay
    arrive = leave + walk
    out = leave.copy()
    shake = np.zeros(len(leave)) if jitter is None else np.asarray(jitter, np.float64)
    for b in range(len(leave)):
        members = ordered & (group == sync[b])
        if ordered[b] and sync[b] >= 0 and members.any():
            out[b] = max(leave[b], arrive[members].max() - walk[b] + shake[b], now)
    return out


class CommandedState(NamedTuple):
    """The commanded attackers' state: the standing orders and their start times (first, so the environment
    can set them), then the skills'."""

    orders: Orders
    depart_at: Any
    skills: SkillState


def _stage(obs: TeamObservations) -> jax.Array:
    return jnp.where(obs.objective_index >= 0, obs.objective_index, 0)


def _commanded_attack(
    bound: tuple[AttackTables, Any, AreaCenters, bool],
    obs: TeamObservations,
    state: CommandedState,
    params: LayeredParams,
    key: jax.Array,
) -> tuple[Any, CommandedState]:
    tables, looks, where, throws = bound
    width = tables.waypoints.shape[2]
    goals = goals_of(state.orders, state.depart_at, tables, looks, where, _stage(obs), width)
    live = obs.alive & obs.active
    goals = goals._replace(kind=jnp.where(live, goals.kind, NO_GOAL).astype(jnp.int32))
    intents, skill = skills(obs, goals, state.skills, params.skills, key)
    orders = command(intents)
    if not throws:
        return orders, CommandedState(state.orders, state.depart_at, skill)
    # A utility order is carried out once: the bot asks for its throw at this decision and the order is spent.
    asked = live & (state.orders.utility > UTILITY_NONE) & (state.orders.utility_area >= 0)
    orders = orders._replace(
        throw_kind=jnp.where(asked, state.orders.utility - 1, -1).astype(jnp.int32),
        throw_area=jnp.where(asked, state.orders.utility_area, -1).astype(jnp.int32),
    )
    spent = state.orders._replace(
        utility=jnp.where(asked, UTILITY_NONE, state.orders.utility).astype(jnp.int32),
        utility_area=jnp.where(asked, -1, state.orders.utility_area).astype(jnp.int32),
    )
    return orders, CommandedState(spent, state.depart_at, skill)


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

    def one(key: jax.Array, stage: jax.Array, knobs: jax.Array, players: int) -> Orders:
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
        objective = jnp.where(tables.zone_counts[stage] > 0, tables.zone[stage, 0], -1)
        has = (routes > 0) | (objective >= 0)
        return Orders(
            group.astype(jnp.int32),
            jnp.full(players, objective, jnp.int32),
            jnp.where(routes > 0, picks[group], -1).astype(jnp.int32),
            jnp.full(players, jnp.where(has, POSTURE_AGGRESSIVE, POSTURE_NONE), jnp.int32),
            ((rank % group_size) * params.spacing_seconds).astype(jnp.float32),
            jnp.full(players, -1, jnp.int32),
            jnp.full(players, UTILITY_NONE, jnp.int32),
            jnp.full(players, -1, jnp.int32),
        )

    def policy(obs: CommanderObs) -> Orders:
        players = obs.alive.shape[1]
        return jax.vmap(lambda k, s, kn: one(k, s, kn, players))(obs.key, obs.stage, obs.knobs)

    return jax.jit(policy)


class Level2Env:
    """A batch of level-2 episodes: build one to reset, then `step` it with a commander policy."""

    def __init__(
        self,
        sim_map: SimMap,
        config: Level2Config,
        seed: int,
        *,
        first_round: int = 0,
        explosive_tables: ExplosiveTables | None = None,
        episode: Episode | None = None,
    ) -> None:
        features = config.stage.features
        if sim_map.attacking_team is None:
            raise Level2EnvError(f"map {sim_map.map_name!r} has no attacking team")
        self.config = config
        self.seed = seed
        self.sim_map = features.play_map(sim_map)
        # An exam passes the episode it wants; training lets the seed draw one.
        self.episode = episode or sample_episode(config, seed)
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
        self.explosives = features.explosives
        self._throws = any(self.explosives.enabled())
        if self._throws and explosive_tables is None:
            raise Level2EnvError("a stage with explosives on needs the explosive tables of the map")
        self.policies = self._policies(len(agents))
        engage = JaxEngagement(["rifle"] * len(agents), reactions=[reaction_of(s) for s in self.episode.skill])
        self.batch = JaxBatch(
            self.sim_map,
            agents,
            seed=seed,
            rounds=config.rounds,
            first_round=first_round,
            time_limit=self.rules.time_limit if config.time_limit is None else config.time_limit,
            hooks=(self.policies, *self._explosive_hooks(explosive_tables, len(agents)), engage, self.rules),
            ends_on_arrival=False,
        )
        self._keys = jax.random.split(jax.random.key(seed), config.rounds)
        self._decisions = 0
        self._next_replan = 0.0
        self._ordered_stage = np.full(config.rounds, -1, np.int32)
        self._area_index = {a.id: i for i, a in enumerate(self.sim_map.areas)}
        self._walk_seconds: dict[int, np.ndarray[Any, Any]] = {}
        self._walk_graph = walk_graph(self.sim_map, "human")
        self._objectives = sum(st.objective is not None for st in self.sim_map.stages)
        self._reward = np.zeros((2, config.rounds), np.float64)
        self._last_stage = np.full(config.rounds, -1, np.int32)
        self._stage_began = np.zeros(config.rounds, np.float32)
        # Orders waiting out the latency: (due time, orders, decision index), oldest first.
        self._pending: list[tuple[float, Orders, int]] = []
        # What the bots' reports said at each tick: (time, alive, sees_enemy), and what the commander last got.
        self._snapshots: list[tuple[float, np.ndarray[Any, Any], np.ndarray[Any, Any]]] = []
        self._reported: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]] | None = None
        self._snapshot()

    def _snapshot(self) -> None:
        """Remember what the attackers' reports say now, for `report_delay`."""
        state, players = self.batch.state, self._players()
        alive = np.asarray(state["alive"])[:, players]
        sees = np.asarray(state["seen_enemy"])[:, players] >= 0
        self._snapshots.append((self.time, alive.copy(), sees.copy()))
        # Nothing older than the longest delay a report can have is read again.
        horizon = self.time - max(KNOB_RANGES["report_delay"][1], self.episode.knobs.report_delay) - 1.0
        while len(self._snapshots) > 2 and self._snapshots[1][0] <= horizon:
            self._snapshots.pop(0)

    def _reports(self) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """The commander's picture of its bots' losses and sightings (R x P each): the reports as they were
        `report_delay` seconds ago, where each report is lost with the chance `report_drop` (the commander
        then keeps the last one it got)."""
        knobs = self.episode.knobs
        if knobs.report_delay <= 0.0 and knobs.report_drop <= 0.0:
            return self._snapshots[-1][1], self._snapshots[-1][2]
        wanted = self.time - knobs.report_delay
        old = next((snap for snap in reversed(self._snapshots) if snap[0] <= wanted + 1e-6), self._snapshots[0])
        alive, sees = old[1], old[2]
        if self._reported is None:
            self._reported = (np.ones_like(alive), np.zeros_like(sees))
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 4, self._decisions]))
        lost = rng.random(alive.shape) < knobs.report_drop
        self._reported = (np.where(lost, self._reported[0], alive), np.where(lost, self._reported[1], sees))
        return self._reported

    def _explosive_hooks(self, tables: ExplosiveTables | None, agents: int) -> tuple[JaxExplosives, ...]:
        """The explosives hook, with the fixed kit for every agent; none when no kind is on."""
        if not self._throws or tables is None:
            return ()
        kit = dict(self.config.kit)
        return (JaxExplosives(tables, [kit] * agents, features=self.explosives, policy_throws=True),)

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
            return CommandedState(
                no_orders(players), jnp.zeros(players, jnp.float32), skill_state(players, agents, width)
            )

        def defend_init(players: int) -> LayeredState:
            return LayeredState(defend_state(players), skill_state(players, agents, 1))

        teams = {
            self.attack_team: JaxTeam(
                functools.partial(_commanded_attack, (attack, looks, area_centers(sim), self._throws)),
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
        alive, sees = self._reports()
        keys = jax.vmap(lambda k: jax.random.fold_in(k, self._decisions))(self._keys)
        return CommanderObs(
            time=jnp.full(rounds, self.time, jnp.float32),
            stage=jnp.asarray(stage),
            stage_time=jnp.asarray(np.float32(self.time) - self._stage_began),
            alive=jnp.asarray(alive),
            area=jnp.asarray(batch.area_ids[:, players].astype(np.int32)),
            position=jnp.asarray(np.asarray(state["positions"])[:, players]),
            sees_enemy=jnp.asarray(sees),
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

    def set_orders(self, orders: Orders, *, decision: int | None = None) -> None:
        """Give the attackers these orders (R x P arrays). The level-1 skills play them from the next tick.
        `decision` is the index of the decision that made them (the current one by default); it seeds the jitter.

        A bot whose order is the same as its standing one keeps its start time, unless the stage changed.
        Any other bot leaves at `depart_times` of the new orders."""
        own = self.batch.hook_state[0]
        team, rounds, players = self.attack_team, self.config.rounds, self._players()
        names = Orders._fields
        old = [own[f"state.{team}.{k}"] for k in range(len(names))]
        new = [np.asarray(v) for v in orders]
        for name, leaf, value in zip(names, old, new, strict=True):
            if value.shape != leaf.shape:
                raise Level2EnvError(f"orders.{name} must have shape {leaf.shape}, not {value.shape}")
        stage = np.asarray(self.batch.state["stage"], np.int32)
        fresh = stage != self._ordered_stage
        self._ordered_stage = stage
        # A spent or new utility order is no change of the walk.
        walk = len(names) - 2
        changed = fresh[:, None] | np.any([n != o for n, o in zip(new[:walk], old[:walk], strict=True)], axis=0)
        depart = own[f"state.{team}.{len(names)}"].copy()
        areas = self.batch.area_ids[:, players]
        spread = self.episode.knobs.sync_jitter
        for r in range(rounds):
            if not changed[r].any():
                continue
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, 3, (self._decisions if decision is None else decision), r])
            )
            jitter = rng.uniform(-spread, spread, len(players))
            travel = self._travel(new[1][r], areas[r])
            leave = depart_times(Orders(*(n[r] for n in new)), travel, self.time, jitter)
            depart[r] = np.where(changed[r], leave, depart[r])
        allowed = self._allowed_utility(new[names.index("utility")], new[names.index("utility_area")], players)
        new[names.index("utility")] = np.where(allowed, new[names.index("utility")], UTILITY_NONE)
        new[names.index("utility_area")] = np.where(allowed, new[names.index("utility_area")], -1)
        for k, value in enumerate(new):
            own[f"state.{team}.{k}"] = value.astype(old[k].dtype)
        own[f"state.{team}.{len(names)}"] = depart.astype(np.float32)

    def _allowed_utility(
        self, utility: np.ndarray[Any, Any], area: np.ndarray[Any, Any], players: np.ndarray[Any, Any]
    ) -> np.ndarray[Any, Any]:
        """R x P: whether each bot's utility order stands. It stands when the stage has that kind of
        explosive on, the bot still carries one and the order names an area of the map."""
        allowed = np.zeros(np.shape(utility), dtype=bool)
        if not self._throws:
            return allowed
        on = np.asarray(self.explosives.enabled())
        kind = np.clip(utility.astype(np.int64) - 1, 0, len(KINDS) - 1)
        carried = np.asarray(self.batch.hook_state[1]["count"])[:, players, :]
        held = np.take_along_axis(carried, kind[..., None], axis=2)[..., 0] > 0
        known = np.isin(area, np.asarray(sorted(self._area_index)))
        stands: np.ndarray[Any, Any] = (utility > UTILITY_NONE) & (utility <= len(KINDS)) & on[kind] & held & known
        return stands

    def _walk_to(self, goal: int) -> np.ndarray[Any, Any]:
        """The seconds of the walk from each area (by index) to the goal area `goal` (an id); inf with none."""
        if goal not in self._walk_seconds:
            graph, count = self._walk_graph, len(self.sim_map.areas)
            if goal in self._area_index and count:
                back = csr_matrix((graph.seconds, (graph.target, graph.source)), shape=(count, count))
                self._walk_seconds[goal] = dijkstra(back, directed=True, indices=self._area_index[goal])
            else:
                self._walk_seconds[goal] = np.full(count, np.inf)
        return self._walk_seconds[goal]

    def _travel(self, goals: np.ndarray[Any, Any], areas: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """The seconds each bot (at `areas`, nav ids) walks to its goal area; 0 for a bot with none or no walk."""
        out = np.zeros(len(goals))
        for b, (goal, here) in enumerate(zip(goals, areas, strict=True)):
            seconds = self._walk_to(int(goal))
            at = self._area_index.get(int(here))
            if at is not None and np.isfinite(seconds[at]):
                out[b] = seconds[at]
        return out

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
        """One level-1 step (a decision step of the policies). Its outcomes go to the step's reward."""
        state = self.batch.state
        alive, done = np.asarray(state["alive"]).copy(), np.asarray(state["stages_done"]).copy()
        counter = np.asarray(state["counterattack"]).copy()
        self.batch.step()
        self._snapshot()
        self.score_outcomes(alive, done, counter)

    def _give_due_orders(self) -> None:
        """Give the orders whose latency has passed."""
        while self._pending and self._pending[0][0] <= self.time + 1e-6:
            _, orders, decision = self._pending.pop(0)
            self.set_orders(orders, decision=decision)

    def score_outcomes(
        self, alive: np.ndarray[Any, Any], done: np.ndarray[Any, Any], counter: np.ndarray[Any, Any] | None = None
    ) -> None:
        """Add the reward of what changed since `alive` (R x A), `done` (stages taken, R) and `counter` (a
        counterattack was on, R) were read."""
        state = self.batch.state
        died = alive & ~np.asarray(state["alive"])
        attackers = self.batch.team == self.attack_team
        taken = died[:, ~attackers].sum(axis=1)
        lost = died[:, attackers].sum(axis=1)
        now = np.asarray(state["stages_done"])
        objectives = np.maximum(now - done, 0)
        won = (now >= self._objectives) & (done < self._objectives) & (self._objectives > 0)
        w = self.config.reward
        kept = np.zeros(len(done), bool)
        if counter is not None:
            # A counterattack that ended without the defenders retaking the objective.
            retaken = np.asarray(self.batch.hook_state[self.batch.hooks.index(self.rules)]["outcome"]) == _RETAKEN
            kept = counter & ~np.asarray(state["counterattack"]) & ~retaken
        attack = w.objective * objectives + w.kept * kept + w.win * won + w.life * (taken - lost)
        self._reward += np.stack([attack, -attack])

    def step(self, commander: CommanderPolicy | None = None) -> StepReward:
        """Ask the commander when its re-plan is due (its `replan_interval` knob), then play one second.

        The reward is the outcomes of that second, the attackers' and the defenders' (the opposite)."""
        if commander is not None and self.time + 1e-6 >= self._next_replan:
            orders = commander(self.observation())
            if self.episode.knobs.latency <= 0.0:
                self.set_orders(orders)
            else:
                self._pending.append((self.time + self.episode.knobs.latency, orders, self._decisions))
            self._decisions += 1
            self._next_replan = self.time + max(self.episode.knobs.replan_interval, COMMANDER_STEP)
        self._reward[:] = 0.0
        for _ in range(max(1, round(COMMANDER_STEP / max(TICK, DECISION_STEP)))):
            if self.done:
                break
            self._give_due_orders()
            self.tick()
        return StepReward(self._reward[0].copy(), self._reward[1].copy())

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
    "HOLD_SPREAD",
    "KNOB_NAMES",
    "LEVEL2_STAGES",
    "POSTURE_AGGRESSIVE",
    "POSTURE_CAUTIOUS",
    "POSTURE_HOLD",
    "POSTURE_NONE",
    "POSTURE_OVERWATCH",
    "SETTING_NAMES",
    "UTILITY_NONE",
    "CommanderKnobs",
    "CommanderObs",
    "CommanderPolicy",
    "Episode",
    "Level2Config",
    "Level2Env",
    "Level2EnvError",
    "Orders",
    "RewardWeights",
    "StepReward",
    "area_centers",
    "depart_times",
    "goals_of",
    "no_orders",
    "reaction_of",
    "sample_episode",
    "scripted_commander",
]
