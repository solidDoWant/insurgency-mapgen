"""The stock-defender policy: a model of the game's stock Insurgent bots, as a pure JAX function.

In the engine the defenders of a calibration round are the stock bots, so calibration and the ranking
test play this policy for the defenders. The scripted and evolved defenders stay for training and the
exploit search. The policy has the shape of the other JAX policies (`mapgen.sim.jaxscripted`): a
function `(TeamObservations, state, params, key) -> (TeamOrders, state)` for one team in one round,
`jax.vmap`ped over rounds, with its tables built once per map before play.

Rules, per defender:

- hold: it walks to a hold area of the active stage. The candidates are the nav areas within `HOLD_MAX`
  units (x-y) of the objective that the stage's defender spawn reaches on the nav graph. The bots pick in
  agent order, each with the weight `exp(-d / hold_scale)`, and never an area a living teammate holds or
  walks to while another candidate is free. It stays an exponential time with the mean `hold_seconds`
  after it arrives, then picks again without its current area.
- hunt: when the team comes to know an attacker (`SHARE_DELAY` after the first sighting) or attackers
  enter the active objective's zone, each living defender that holds and sees no attacker hunts with the
  chance `hunt_chance`: it walks to the last known attacker (the candidate area nearest to it) or to the
  objective. The hunt ends when it got there and saw no attacker for `calm_seconds`, or after
  `HUNT_LIMIT` seconds; then it picks a hold area.
- hurry: a bot that sees no attacker sprints while its goal is more than `HURRY_OVER` units away, and runs the rest.
- next stage: when the active stage changes, every defender picks a hold area of the new stage.

The stock bots follow the nav only: the policy is marked as a stock-bot policy
(`mapgen.sim.climbs.movement_of`), so its team walks the stock bots' graph, without the ladders and
surfaces the nav leaves out, and its hold areas are those that graph reaches.

The capture cue reads the attackers' positions against the objective's nav areas (x-y rectangles): the
game announces a capture to the whole team, so it needs no sight. Every draw comes from the key.
"""

from __future__ import annotations

import functools
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np

from mapgen.sim.climbs import stock_bot_policy
from mapgen.sim.jaxbatch import JaxPolicies, JaxTeam
from mapgen.sim.jaxmotor import scripted_reload
from mapgen.sim.jaxscripted import (
    AttackTables,
    JaxTeamPolicy,
    PolicyFn,
    attack_state,
    attack_tables,
    jax_params,
    scripted_attackers,
)
from mapgen.sim.limits import MIN_REACTION, SHARE_DELAY
from mapgen.sim.map import SimMap
from mapgen.sim.policy import STANCES, Policy, StageState, TeamObservations, TeamOrders, new_lives
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams
from mapgen.sim.settings import EngagementParams

# Units (x-y) from the objective within which a stock bot holds; above the farthest the engine showed.
HOLD_MAX: Final = 4000.0
# Game seconds after which a hunt ends.
HUNT_LIMIT: Final = 30.0
# A stock bot sprints while the end of its path is farther than this in a straight line
# (`CINSBotActionCheckpoint::ShouldHurry`, a static read of the server library). A bot that investigates also sprints
# while more than 1440 units of path are left, which is nearly the same rule. The rules for a retake (1500), a chase
# (2600) and a retreat (always) have no part here, as this policy plays none of the three.
HURRY_OVER: Final = 1400.0
# Seconds a team still counts an attacker as known after its last sighting.
SIGHT_MEMORY: Final = 10.0

_CROUCH = STANCES.index("crouch")
_SLACK = 1e-3
_HOLD, _HUNT = 1, 2


class StockParams(NamedTuple):
    """The fitted numbers of the stock-defender policy, as a pytree of scalars (traced inputs)."""

    hold_scale: Any
    hold_seconds: Any
    hunt_chance: Any
    calm_seconds: Any


@dataclass(frozen=True)
class StockValues:
    """The numbers of the stock defenders that training and the exams play. They are placeholders: no fit of them to the
    game is kept, so a win against them says nothing about the game's own bots yet."""

    hold_scale: float = 1000.0
    hold_seconds: float = 30.0
    hunt_chance: float = 0.3
    calm_seconds: float = DEFAULT_PARAMS.calm_seconds

    def params(self) -> StockParams:
        return stock_params(self.hold_scale, self.hold_seconds, self.hunt_chance, self.calm_seconds)


STOCK_VALUES: Final = StockValues()


def stock_params(
    hold_scale: float = STOCK_VALUES.hold_scale,
    hold_seconds: float = STOCK_VALUES.hold_seconds,
    hunt_chance: float = STOCK_VALUES.hunt_chance,
    calm_seconds: float = STOCK_VALUES.calm_seconds,
) -> StockParams:
    """The pytree form of the stock-defender parameters."""
    return StockParams(
        jnp.float32(hold_scale), jnp.float32(hold_seconds), jnp.float32(hunt_chance), jnp.float32(calm_seconds)
    )


class StockTables(NamedTuple):
    """Per stage S: the candidate hold areas (S x C, -1 padded), their x-y distance from the objective
    (S x C), their counts (S), the objective's first area (S, -1 for none) and the objective's nav-area
    rectangles (S x Z x 4: min x, min y, max x, max y; empty rows have min above max). `hunt_areas` (H) and
    `hunt_xy` (H x 2) are every candidate of any stage, where a hunt for a known attacker goes."""

    areas: Any
    distance: Any
    counts: Any
    objective: Any
    zone: Any
    hunt_areas: Any
    hunt_xy: Any

    def padded(self, pad: Callable[[Any, Any, Sequence[int]], Any]) -> StockTables:
        """The tables with their candidates, zone rectangles and hunt areas padded by `pad` (`JaxBatch.padded`).
        Padded candidates lie past each stage's count, padded rectangles are empty (min above max), and padded
        hunt areas are infinitely far, so none is picked."""
        zone = np.asarray(self.zone)
        tables = (
            pad(self.areas, -1, (1,)),
            pad(self.distance, 0.0, (1,)),
            self.counts,
            self.objective,
            np.concatenate([pad(zone[..., :2], np.inf, (1,)), pad(zone[..., 2:], -np.inf, (1,))], axis=-1),
            pad(self.hunt_areas, -1, (0,)),
            pad(self.hunt_xy, np.inf, (0,)),
        )
        return StockTables(*(jnp.asarray(t) for t in tables))


class StockState(NamedTuple):
    """What the stock defenders keep between calls: P each, then the team's sighting memory."""

    mode: Any  # 0 none, 1 hold, 2 hunt
    area: Any  # the area it holds or hunts to, -1 for none
    stage: Any  # the stage it picked for
    leave_at: Any  # when it moves on from its hold, inf before it arrives
    hunt_start: Any
    last_seen: Any  # when it last saw an attacker
    team_first: Any  # scalar: when the current team sighting began, NaN for none
    team_last: Any  # scalar: when any defender last saw an attacker
    last_xy: Any  # 2: where an attacker was last seen
    known: Any  # scalar bool: the team knew an attacker at the last call
    capturing: Any  # scalar bool: attackers were in the zone at the last call


def stock_state(players: int) -> StockState:
    """The stock defenders' state before their first call."""
    return StockState(
        mode=jnp.zeros(players, jnp.int32),
        area=jnp.full(players, -1, jnp.int32),
        stage=jnp.full(players, -1, jnp.int32),
        leave_at=jnp.full(players, jnp.inf, jnp.float32),
        hunt_start=jnp.zeros(players, jnp.float32),
        last_seen=jnp.full(players, -jnp.inf, jnp.float32),
        team_first=jnp.float32(jnp.nan),
        team_last=jnp.float32(-jnp.inf),
        last_xy=jnp.zeros(2, jnp.float32),
        known=jnp.bool_(False),
        capturing=jnp.bool_(False),
    )


def hold_candidates(sim_map: SimMap, stage: int) -> list[tuple[int, float]]:
    """The candidate hold areas of a stage and their x-y distance from the objective, in area-id order."""
    st = sim_map.stages[stage]
    if st.objective is None or st.defender_spawn is None:
        return []
    graph = sim_map.graph("stock_bot")
    spawn = [a for a in st.defender_spawn.nav_areas if a in graph]
    reached: set[int] = set()
    for source in spawn:
        if source not in reached:
            reached |= set(nx.descendants(graph, source)) | {source}
    ox, oy = st.objective.position[0], st.objective.position[1]
    found = []
    for area in sim_map.areas:
        d = float(np.hypot(area.center[0] - ox, area.center[1] - oy))
        if d <= HOLD_MAX and area.id in reached:
            found.append((area.id, d))
    return sorted(found)


def stock_tables(sim_map: SimMap) -> StockTables:
    stages = len(sim_map.stages)
    found = [hold_candidates(sim_map, s) for s in range(stages)]
    width = max([len(f) for f in found] + [1])
    areas = np.full((max(stages, 1), width), -1, np.int32)
    distance = np.zeros((max(stages, 1), width), np.float32)
    for s, rows in enumerate(found):
        for c, (area, d) in enumerate(rows):
            areas[s, c], distance[s, c] = area, d
    by_id = {a.id: a for a in sim_map.areas}
    objective = [st.objective.nav_areas[0] if st.objective and st.objective.nav_areas else -1 for st in sim_map.stages]
    zones = [list(st.objective_areas) for st in sim_map.stages]
    zone = np.zeros((max(stages, 1), max([len(z) for z in zones] + [1]), 4), np.float32)
    zone[:, :, 0:2], zone[:, :, 2:4] = np.inf, -np.inf
    for s, ids in enumerate(zones):
        for z, area_id in enumerate(ids):
            corners = np.asarray(by_id[area_id].corners, np.float32)[:, :2]
            zone[s, z, 0:2], zone[s, z, 2:4] = corners.min(axis=0), corners.max(axis=0)
    union = sorted({a for rows in found for a, _ in rows})
    hunt_xy = np.array([by_id[a].center[:2] for a in union] or [(0.0, 0.0)], np.float32)
    return StockTables(
        jnp.asarray(areas),
        jnp.asarray(distance),
        jnp.asarray(np.array([len(f) for f in found] or [0], np.int32)),
        jnp.asarray(np.array(objective or [-1], np.int32)),
        jnp.asarray(zone),
        jnp.asarray(np.array(union or [-1], np.int32)),
        jnp.asarray(hunt_xy),
    )


def _nearest_enemy(obs: TeamObservations) -> jax.Array:
    nearest = jnp.argmin(jnp.where(obs.enemies, obs.squared_distance, jnp.inf), axis=1)
    return jnp.where(obs.enemies.any(axis=1), nearest, -1).astype(jnp.int32)


def _pick(
    tables: StockTables,
    stage: Any,
    *,
    pick: Any,
    live: Any,
    area: Any,
    avoid: Any,
    scale: Any,
    draw: jax.Array,
) -> jax.Array:
    """The hold areas after the bots in `pick` choose, one after another in agent order.

    A bot draws from the weights of the free candidates with one uniform number (`draw`, P). The weights'
    running sum is built once per call. A bot's draw is scaled to the free weight and then moved past each
    excluded area (its teammates' and, when it moves on, its own) in index order, so the cost of a pick does
    not grow with the number of candidates."""
    # The weights of every stage depend on the tables and the params alone, not on the round, so they are
    # built for all stages and then indexed: under `vmap` that work runs once per tick, not once per round.
    size = tables.areas.shape[1]
    every = jnp.arange(size)[None, :] < tables.counts[:, None]
    nearest_all = jnp.min(jnp.where(every, tables.distance, jnp.inf), axis=1)
    weights = jnp.where(every, jnp.exp(-(tables.distance - nearest_all[:, None]) / jnp.maximum(scale, 1e-3)), 0.0)
    cdfs = jnp.cumsum(weights, axis=1)
    candidates = tables.areas[stage]
    count = tables.counts[stage]
    ordered = jnp.where(every, tables.areas, 2**31 - 1)[stage]
    weight = weights[stage]
    cdf = cdfs[stage]
    start = cdf - weight
    players = area.shape[0]

    def choose(i: int, held: jax.Array) -> jax.Array:
        others = live & (jnp.arange(players) != i) & (held >= 0)
        ids = jnp.concatenate([jnp.where(others, held, -1), avoid[i][None]])
        pos = jnp.clip(jnp.searchsorted(ordered, ids), 0, size - 1)
        hit = (ids >= 0) & (ordered[pos] == ids)
        # One entry per excluded area, in index order; repeats count once.
        pos = jnp.sort(jnp.where(hit, pos, size))
        hit = pos < size
        hit = hit & jnp.concatenate([jnp.ones(1, bool), pos[1:] != pos[:-1]])
        own = hit & (pos == jnp.searchsorted(ordered, avoid[i])) & (avoid[i] >= 0)
        safe = jnp.clip(pos, 0, size - 1)
        # Exclude the teammates' areas and its own while any candidate stays free, then only its own.
        use = jnp.where(hit.sum() < count, hit, jnp.where(own.sum() < count, own, False))
        w = jnp.where(use, weight[safe], 0.0)
        x = draw[i] * (cdf[-1] - w.sum())

        def skip(k: int, x: jax.Array) -> jax.Array:
            moved: jax.Array = jnp.where(use[k] & (start[safe[k]] <= x), x + w[k], x)
            return moved

        x = jax.lax.fori_loop(0, pos.shape[0], skip, x, unroll=True)
        index = jnp.clip(jnp.searchsorted(cdf, x, side="right"), 0, jnp.maximum(count - 1, 0))
        new = jnp.where(count > 0, candidates[index], -1)
        return held.at[i].set(jnp.where(pick[i], new, held[i]))

    chosen: jax.Array = jax.lax.fori_loop(0, players, choose, area, unroll=True)
    return chosen


def _capturing(tables: StockTables, obs: TeamObservations, stage: Any) -> jax.Array:
    """Whether an attacker (any agent not of the team) stands inside the active objective's areas."""
    xy = obs.positions[:, :2]
    box = tables.zone[stage]
    inside = (
        (xy[:, None, 0] >= box[None, :, 0])
        & (xy[:, None, 1] >= box[None, :, 1])
        & (xy[:, None, 0] <= box[None, :, 2])
        & (xy[:, None, 1] <= box[None, :, 3])
    ).any(axis=1)
    mine = (jnp.arange(xy.shape[0])[:, None] == obs.players[None, :]).any(axis=1)
    capturing: jax.Array = (inside & ~mine).any() & (obs.objective_index >= 0) & obs.active
    return capturing


def stock_defenders(tables: StockTables) -> PolicyFn:
    """The stock-defender policy on a map's tables."""
    return functools.partial(_stock_defend, tables)


@stock_bot_policy
def _stock_defend(
    tables: StockTables, obs: TeamObservations, state: StockState, params: StockParams, key: jax.Array
) -> tuple[TeamOrders, StockState]:
    now = obs.time
    count = obs.alive.shape[0]
    live = obs.alive & obs.active
    stage = jnp.where(obs.objective_index >= 0, obs.objective_index, 0)
    # One draw of uniform numbers per call: the hunt draw, the hold time and the hold pick.
    uniform = jax.random.uniform(key, (count, 3), minval=1e-30, maxval=1.0)

    # A dead bot forgets its order; it picks again when it respawns.
    same_life = obs.alive & ~new_lives(obs)
    mode = jnp.where(same_life, state.mode, 0)
    area = jnp.where(same_life, state.area, -1)
    leave_at = jnp.where(same_life, state.leave_at, jnp.inf)

    # The team's sighting: known `SHARE_DELAY` after it began, forgotten `SIGHT_MEMORY` after the last one.
    seen = obs.enemies.any(axis=1) & live
    last_seen = jnp.where(seen, now, state.last_seen)
    any_seen = seen.any()
    recent = now - state.team_last <= SIGHT_MEMORY + _SLACK
    team_first = jnp.where(any_seen & ~(recent & ~jnp.isnan(state.team_first)), now, state.team_first)
    team_last = jnp.where(any_seen, now, state.team_last)
    target = _nearest_enemy(obs)
    spotted = jnp.maximum(target[jnp.argmax(seen)], 0)
    last_xy = jnp.where(any_seen, obs.positions[spotted, :2], state.last_xy)
    shared = (now - team_first >= SHARE_DELAY - _SLACK) & ~jnp.isnan(team_first)
    known = (now - team_last <= SIGHT_MEMORY + _SLACK) & shared

    capturing = _capturing(tables, obs, stage)

    # A new stage: every bot picks a hold area of it.
    restage = live & (state.stage != stage)
    mode = jnp.where(restage, 0, mode)

    # Hunt events: one draw for each bot that holds and sees no attacker.
    sighting = known & ~state.known
    capture = capturing & ~state.capturing
    event = sighting | capture
    start_hunt = event & live & (mode == _HOLD) & ~seen & (uniform[:, 0] < params.hunt_chance)
    nearest_hunt = jnp.argmin(((tables.hunt_xy - last_xy[None, :]) ** 2).sum(axis=1))
    hunt_area = jnp.where(sighting, tables.hunt_areas[nearest_hunt], tables.objective[stage])
    mode = jnp.where(start_hunt, _HUNT, mode)
    area = jnp.where(start_hunt, hunt_area, area)
    hunt_start = jnp.where(start_hunt, now, state.hunt_start)

    # A hunt ends at its area with no attacker seen for `calm_seconds` since the hunt began, or after
    # `HUNT_LIMIT`.
    quiet_since = jnp.maximum(last_seen, hunt_start)
    calm = (obs.nav_area == area) & (now - quiet_since >= params.calm_seconds - _SLACK)
    over = (mode == _HUNT) & (calm | (now - hunt_start >= HUNT_LIMIT - _SLACK))
    # A hold ends after its drawn time.
    moved_on = (mode == _HOLD) & (now >= leave_at - _SLACK)
    pick = live & ((mode == 0) | over | moved_on) & (tables.counts[stage] > 0)
    avoid = jnp.where(moved_on, area, -1)
    holding_area = jnp.where(mode == _HUNT, -1, jnp.where(pick, -1, area))
    chosen = _pick(
        tables,
        stage,
        pick=pick,
        live=live,
        area=holding_area,
        avoid=avoid,
        scale=params.hold_scale,
        draw=uniform[:, 2],
    )
    area = jnp.where(pick, chosen, area)
    mode = jnp.where(pick, _HOLD, mode)
    leave_at = jnp.where(pick, jnp.inf, leave_at)
    picked_stage = jnp.where(pick | restage, stage, state.stage)

    # Arrival at a hold starts its exponential wait.
    wait = -jnp.log(uniform[:, 1]) * params.hold_seconds
    arrived = live & (mode == _HOLD) & (obs.nav_area == area) & jnp.isinf(leave_at)
    leave_at = jnp.where(arrived, now + wait, leave_at)

    holds = live & (mode == _HOLD)
    orders = TeamOrders(
        move_area=jnp.where(live & (mode > 0), area, -1).astype(jnp.int32),
        stance=jnp.where(holds & seen, _CROUCH, 0).astype(jnp.int32),
        aim_agent=target,
        fire=seen,
        reload=scripted_reload(obs, share=0.0),
        hurry_over=jnp.where(seen, jnp.inf, HURRY_OVER),
    )
    new = StockState(
        mode.astype(jnp.int32),
        area.astype(jnp.int32),
        picked_stage.astype(jnp.int32),
        leave_at,
        hunt_start,
        last_seen,
        team_first,
        team_last,
        last_xy,
        known,
        capturing,
    )
    return orders, new


# The routes and hold tables depend on the map and on the route limits alone, never on a fit candidate, and
# building them (node-disjoint paths over the walk graph) takes seconds on a real map. A fit builds the policies
# of many candidates of one map, so the tables are kept for the last maps built. The entry holds the map, so
# its `id` is not reused while it is kept.
_TABLE_MAPS: Final = 16
_tables_kept: OrderedDict[tuple[int, int, float], tuple[SimMap, tuple[AttackTables, StockTables, list[int]]]] = (
    OrderedDict()
)
_tables_lock = threading.Lock()


def _map_tables_of(sim_map: SimMap, attack: ScriptedParams) -> tuple[AttackTables, StockTables, list[int]]:
    """The attack routes, the stock hold tables and the sorted nav areas they name, for the map and the route
    limits of `attack`; built once and kept."""
    key = (id(sim_map), attack.max_routes, attack.detour_limit)
    with _tables_lock:
        held = _tables_kept.get(key)
        if held is not None and held[0] is sim_map:
            _tables_kept.move_to_end(key)
            return held[1]
        attack_table = attack_tables(sim_map, RouteBook(attack))
        tables = stock_tables(sim_map)
        named = np.concatenate(
            [np.asarray(t).ravel() for t in (attack_table.waypoints, tables.areas, tables.objective, tables.hunt_areas)]
        )
        value = (attack_table, tables, sorted({int(a) for a in named if a >= 0}))
        _tables_kept[key] = (sim_map, value)
        while len(_tables_kept) > _TABLE_MAPS:
            _tables_kept.popitem(last=False)
        return value


def stock_policies(
    sim_map: SimMap,
    *,
    attackers: int,
    defenders: int,
    attack: ScriptedParams = DEFAULT_PARAMS,
    defend: StockParams | None = None,
) -> JaxPolicies:
    """The scripted attackers and the stock defenders as the JAX core's policy hook."""
    attack_table, tables, named = _map_tables_of(sim_map, attack)
    stages = len(sim_map.stages)
    teams = {
        attackers: JaxTeam(
            scripted_attackers(attack_table), lambda players: attack_state(players, stages), jax_params(attack)
        ),
        defenders: JaxTeam(stock_defenders(tables), stock_state, defend if defend is not None else stock_params()),
    }
    return JaxPolicies(sim_map, teams, named)


@stock_bot_policy
class StockDefenderFactory:
    """The stock defenders, batch form only; tables are built once per map."""

    def __init__(self, params: StockParams | None = None) -> None:
        self.params = params if params is not None else stock_params()

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        raise NotImplementedError("the JAX policies play one round as a batch of one")

    def tables(self, sim_map: SimMap) -> StockTables:
        return stock_tables(sim_map)

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        fn = stock_defenders(self.tables(sim_map))
        return JaxTeamPolicy(fn, lambda players, _: stock_state(players), self.params, seeds)


# The calibration fit vector with the stock defenders: (name, low, high), in vector order. The defender
# bounds wait on the engine rerun with working puppets, except `hold_scale`, which the engine's defender
# distances from the objective support. The physics are fixed inputs (the stock theater values), and the
# attackers play as the engine's puppets were set up, so neither is fitted.
FIT_PARAMETERS: Final = (
    ("engagement_correction", 0.5, 2.0),  # multiplies every weapon's kill rate, both sides
    ("defender_reaction", 0.1, 1.5),  # defenders' reaction, seconds
    ("defender_rate_scale", 0.2, 5.0),  # multiplies the defenders' kill rate on top of engagement_correction
    ("hold_scale", 100.0, 4000.0),  # units: the weight exp(-d / hold_scale) of a hold area
    ("hold_seconds", 5.0, 180.0),  # mean seconds a defender holds an area
    ("hunt_chance", 0.0, 1.0),  # chance a defender hunts at a hunt event
)
# The range a fitted value is expected in; the calibration report flags a value outside it. A correction far
# from 1 says the engagement model, not the theater, is off.
EXPECTED_RANGES: Final = {"engagement_correction": (0.8, 1.25)}
# The attackers' reaction: the puppets' configured reaction time (`mapgen.build.puppet_level0.AimKnobs`
# uses the same limit). Their route spread and aggression stay at the scripted defaults.
ATTACKER_REACTION: Final = MIN_REACTION


class FitInputs(NamedTuple):
    """What one fit vector sets: the engagement params, the attackers' params, the stock defenders'
    params (traced), and each side's reaction and kill-rate multiplier for `JaxEngagement`."""

    engagement: EngagementParams
    attack: ScriptedParams
    defend: StockParams
    attacker_reaction: float
    defender_reaction: float
    defender_rate_scale: float

    def reactions(self, teams: Sequence[int], defenders: int) -> list[float]:
        return [self.defender_reaction if t == defenders else self.attacker_reaction for t in teams]

    def rate_scales(self, teams: Sequence[int], defenders: int) -> list[float]:
        return [self.defender_rate_scale if t == defenders else 1.0 for t in teams]


def fit_inputs(vector: Sequence[float]) -> FitInputs:
    """The inputs of a fit vector in `FIT_PARAMETERS` order."""
    if len(vector) != len(FIT_PARAMETERS):
        raise ValueError(f"a fit vector has {len(FIT_PARAMETERS)} values, not {len(vector)}")
    correction, d_reaction, d_rate, hold_scale, hold_seconds, hunt = (float(v) for v in vector)
    base = EngagementParams()
    engagement = EngagementParams(
        base_rate=tuple((w, v * correction) for w, v in base.base_rate),
        reaction_time=ATTACKER_REACTION,
    )
    attack = replace(DEFAULT_PARAMS, reaction=ATTACKER_REACTION)
    return FitInputs(
        engagement, attack, stock_params(hold_scale, hold_seconds, hunt), ATTACKER_REACTION, d_reaction, d_rate
    )


__all__ = [
    "ATTACKER_REACTION",
    "EXPECTED_RANGES",
    "FIT_PARAMETERS",
    "HOLD_MAX",
    "HUNT_LIMIT",
    "SIGHT_MEMORY",
    "FitInputs",
    "StockDefenderFactory",
    "StockParams",
    "StockState",
    "StockTables",
    "fit_inputs",
    "hold_candidates",
    "stock_defenders",
    "stock_params",
    "stock_policies",
    "stock_state",
    "stock_tables",
]
