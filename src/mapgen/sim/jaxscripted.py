"""The scripted attacker and defender policies as pure JAX functions.

Each policy is a function `(TeamObservations, state, params, key) -> (TeamOrders, state)` for one team in
one round (`mapgen.sim.policy`); `jax.vmap` plays it over rounds. It is the team commander, the skill and
motor control of `mapgen.sim.scripted` in one function, with the same rules (`mapgen.sim.commander`,
`mapgen.sim.skills`). The routes and the hold positions of every stage are found once per map, before
play, by the code the Python classes use (networkx in `mapgen.sim.routes`), and closed over as tables.

Every random draw comes from the key: the route a group takes when its first member starts a stage, the
aggression draw of an engaged attacker, and a defender's hold position and the time until it moves on.
The draws are JAX's, not NumPy's, so the same seed plays other rounds than the Python classes; where no
draw changes anything (spread 0, aggression 0 or 1, one hold position) the commands are the same.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim._jaxmotor_kinematics import IntentArrays, armed_orders, command, scripted_reload
from mapgen.sim.commander import DefendCommander
from mapgen.sim.intent import LightOrders
from mapgen.sim.map import SimMap
from mapgen.sim.policy import (
    DECISION_STEP,
    STANCES,
    Policy,
    StageState,
    TeamCommands,
    TeamObservations,
    TeamOrders,
    TeamStep,
    new_lives,
    team_commands,
    team_observations,
)
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams, waypoints

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxPolicies

_CROUCH = STANCES.index("crouch")
# Times are float32 game seconds on decision steps: 5.2 - 2.2 comes out just under 3. A wait counts as
# over when it is within this many seconds of its length, far below one decision step.
_SLACK = 1e-3
# Attackers that stand at the end of their route this long without the stage being taken start to sweep the
# objective's areas, each for this long before the next.
SWEEP_DELAY = 10.0
SWEEP_PERIOD = 5.0

PolicyFn = Callable[[TeamObservations, Any, Any, jax.Array], tuple[TeamOrders, Any]]


class JaxScriptedParams(NamedTuple):
    """The numbers of `ScriptedParams` a decision reads, as a pytree of scalars."""

    spread: Any
    aggression: Any
    reaction: Any
    group_size: Any
    spacing_seconds: Any
    calm_seconds: Any
    rotate_seconds: Any


def jax_params(params: ScriptedParams) -> JaxScriptedParams:
    """The pytree form of scripted params."""
    return JaxScriptedParams(
        spread=jnp.float32(params.spread),
        aggression=jnp.float32(params.aggression),
        reaction=jnp.float32(params.reaction),
        group_size=jnp.int32(max(params.group_size, 1)),
        spacing_seconds=jnp.float32(params.spacing_seconds),
        calm_seconds=jnp.float32(params.calm_seconds),
        rotate_seconds=jnp.float32(params.rotate_seconds),
    )


class AttackState(NamedTuple):
    """What the attackers keep between calls, P each unless said."""

    stage: Any  # the stage the bot's order is for, -1 for none
    route: Any  # the route index of that stage, -1 for none
    depart_at: Any
    pointer: Any  # the waypoint the bot walks to
    first_seen: Any  # when it first saw an enemy, NaN when it sees none
    last_seen: Any
    stopped: Any
    arrived_at: Any  # when the bot reached the end of its route, inf before
    group_route: Any  # S x P: the route of (stage, group), -1 before the group's first member asks


class DefendState(NamedTuple):
    """What the defenders keep between calls, P each."""

    hold: Any  # the hold position's area, -1 for none
    next_move: Any


def _nearest_enemy(obs: TeamObservations) -> jax.Array:
    """P: each player's nearest seen enemy (ties to the lower id), or -1."""
    nearest = jnp.argmin(jnp.where(obs.enemies, obs.squared_distance, jnp.inf), axis=1)
    return jnp.where(obs.enemies.any(axis=1), nearest, -1).astype(jnp.int32)


def _stage(obs: TeamObservations) -> jax.Array:
    return jnp.where(obs.objective_index >= 0, obs.objective_index, 0)


def _racking(obs: TeamObservations) -> jax.Array:
    """P: who waits for its gun's rack (none where the observation does not say)."""
    if obs.racking is None:
        return jnp.zeros(obs.alive.shape, bool)
    return jnp.asarray(obs.racking)


def _pad(rows: Sequence[Sequence[int]], width: int) -> np.ndarray[Any, np.dtype[np.int32]]:
    table = np.full((len(rows), max(width, 1)), -1, dtype=np.int32)
    for i, row in enumerate(rows):
        table[i, : len(row)] = row
    return table


# The most areas of a stage that a commander's orders can name besides the slots with a meaning of their own
# (`Choices`): the objective's areas and the hold positions around it. The stock maps have up to 229.
PLACES: Final = 320
# The columns of the features of one choice: its place from the objective (3), the distance to it, and whether it lies
# outside the objective; lengths in units of `CHOICE_SCALE`.
CHOICE_FEATURES: Final = 5
CHOICE_SCALE: Final = 4096.0


class Choices(NamedTuple):
    """The areas that a commander's order can go to, for each stage (S), with the features of each."""

    places: Any  # S x PLACES: the objective's areas, then the hold positions that are not among them; -1 pads
    features: Any  # S x PLACES x CHOICE_FEATURES
    back: Any  # S x 2 x CHOICE_FEATURES: of the place for a new kit of each side (`AttackTables.resupply`)
    shelter: Any  # S x CHOICE_FEATURES: of `AttackTables.shelter`
    objective: Any  # S x 3: the objective's position


def choice_features(at: Any, objective: Any, outside: Any) -> jax.Array:
    """The features (... x CHOICE_FEATURES) of places `at` (... x 3) around `objective`; `outside` says which lie
    outside the objective's areas."""
    rel = (jnp.asarray(at, jnp.float32) - objective) / CHOICE_SCALE
    flag = jnp.broadcast_to(jnp.asarray(outside, jnp.float32)[..., None], (*rel.shape[:-1], 1))
    return jnp.concatenate([rel, jnp.linalg.norm(rel, axis=-1, keepdims=True), flag], axis=-1)


def choice_tables(sim_map: SimMap, params: ScriptedParams, tables: AttackTables) -> Choices:
    """The choices of every stage of `sim_map`, with the places of `tables` for a new kit and away from a charge."""
    finder = DefendCommander(sim_map, params, np.random.default_rng(0))
    centers = {a.id: a.center for a in sim_map.areas}
    stages = len(sim_map.stages)
    places = np.full((stages, PLACES), -1, np.int32)
    at, back_at = np.zeros((stages, PLACES, 3), np.float32), np.zeros((stages, 2, 3), np.float32)
    shelter_at, objective = np.zeros((stages, 3), np.float32), np.zeros((stages, 3), np.float32)
    outside = np.zeros((stages, PLACES), bool)
    back = np.full((stages, 2), -1) if tables.resupply is None else np.asarray(tables.resupply)
    shelter = np.full(stages, -1) if tables.shelter is None else np.asarray(tables.shelter)
    back_outside, shelter_outside = np.zeros((stages, 2), bool), np.zeros(stages, bool)
    for s, stage in enumerate(sim_map.stages):
        zone = list(stage.objective_areas)
        row = list(dict.fromkeys([*zone, *finder.holds(s)]))
        if len(row) > PLACES:
            raise ValueError(f"stage {s} of the map has {len(row)} places around its objective, over {PLACES}")
        places[s, : len(row)] = row
        if row:
            at[s, : len(row)] = [centers[a] for a in row]
            outside[s, : len(row)] = [a not in zone for a in row]
        if stage.objective is not None:
            objective[s] = stage.objective.position
        for side in range(2):
            if back[s, side] >= 0:
                back_at[s, side] = centers[int(back[s, side])]
                back_outside[s, side] = int(back[s, side]) not in zone
        if shelter[s] >= 0:
            shelter_at[s] = centers[int(shelter[s])]
            shelter_outside[s] = int(shelter[s]) not in zone
    where = jnp.asarray(objective)
    return Choices(
        jnp.asarray(places),
        choice_features(at, where[:, None, :], outside),
        choice_features(back_at, where[:, None, :], back_outside),
        choice_features(shelter_at, where, shelter_outside),
        where,
    )


class AttackTables(NamedTuple):
    """The waypoints of every route of every stage: S x R x W padded with -1, and their counts S x R, and the
    nav areas of each stage's objective, which attackers that arrived sweep when the capture does not finish."""

    waypoints: Any
    lengths: Any
    zone: Any  # S x Z: the objective's nav areas padded with -1
    zone_counts: Any  # S
    # The nav area where a bot of each side gets a new kit (S x 2, attackers first; -1: none): of its spawn zone, the
    # area nearest the objective. None: nobody resupplies.
    resupply: Any = None
    # The nav area where an attacker goes from the charge it laid at the cache (S; -1: none). None: no explosives.
    shelter: Any = None
    # The kinds (`kitreport.REPORTED_KINDS`) that take the cache of a stage from an area: S x A x K, and the ids of the
    # A areas in ascending order. None: the stages play no explosives.
    cache_reach: Any = None
    area_ids: Any = None
    # Where the attackers of each stage throw by hand at its cache (S; `cacheattack.cache_aim`; -1: no cache). None: the
    # stages play no explosives.
    cache_aim: Any = None
    # What a learned commander can name (`choice_tables`); None where no commander reads these tables.
    choices: Choices | None = None

    def padded(self, pad: Callable[[Any, Any, Sequence[int]], Any]) -> AttackTables:
        """The tables with their routes, waypoints and zone areas padded by `pad` (`JaxBatch.padded`): padded
        routes have no waypoints and lie past the stage's routes, so they are never picked or read."""
        return self._replace(
            waypoints=jnp.asarray(pad(self.waypoints, -1, (1, 2))),
            lengths=jnp.asarray(pad(self.lengths, 0, (1,))),
            zone=jnp.asarray(pad(self.zone, -1, (1,))),
            zone_counts=jnp.asarray(self.zone_counts),
        )


class DefendTables(NamedTuple):
    """The hold positions of every stage (S x H, padded with -1), their counts (S) and the objective's
    first nav area (S, -1 for none)."""

    holds: Any
    counts: Any
    objective: Any

    def padded(self, pad: Callable[[Any, Any, Sequence[int]], Any]) -> DefendTables:
        """The tables with their holds padded by `pad` (`JaxBatch.padded`), past each stage's count."""
        return DefendTables(jnp.asarray(pad(self.holds, -1, (1,))), self.counts, self.objective)


def attack_tables(sim_map: SimMap, book: RouteBook) -> AttackTables:
    stages = [[waypoints(sim_map, route) for route in book.routes(sim_map, s)] for s in range(len(sim_map.stages))]
    routes = max((len(s) for s in stages), default=0)
    width = max((len(w) for s in stages for w in s), default=0)
    table = np.full((len(stages), max(routes, 1), max(width, 1)), -1, dtype=np.int32)
    lengths = np.zeros((len(stages), max(routes, 1)), dtype=np.int32)
    for s, rows in enumerate(stages):
        if rows:
            table[s, : len(rows)] = _pad(rows, table.shape[2])
            lengths[s, : len(rows)] = [len(w) for w in rows]
    zones = [list(st.objective_areas) for st in sim_map.stages]
    return AttackTables(
        jnp.asarray(table),
        jnp.asarray(lengths),
        jnp.asarray(_pad(zones, max((len(z) for z in zones), default=0))),
        jnp.asarray(np.array([len(z) for z in zones], dtype=np.int32)),
    )


def defend_tables(sim_map: SimMap, params: ScriptedParams) -> DefendTables:
    finder = DefendCommander(sim_map, params, np.random.default_rng(0))
    holds = [finder.holds(s) for s in range(len(sim_map.stages))]
    objective = [st.objective.nav_areas[0] if st.objective is not None else -1 for st in sim_map.stages]
    return DefendTables(
        jnp.asarray(_pad(holds, max((len(h) for h in holds), default=0))),
        jnp.asarray(np.array([len(h) for h in holds], dtype=np.int32)),
        jnp.asarray(np.array(objective, dtype=np.int32)),
    )


def attack_state(players: int, stages: int) -> AttackState:
    """The attackers' state before their first call."""
    return AttackState(
        stage=jnp.full(players, -1, jnp.int32),
        route=jnp.full(players, -1, jnp.int32),
        depart_at=jnp.zeros(players, jnp.float32),
        pointer=jnp.zeros(players, jnp.int32),
        first_seen=jnp.full(players, jnp.nan, jnp.float32),
        last_seen=jnp.full(players, -jnp.inf, jnp.float32),
        stopped=jnp.zeros(players, jnp.bool_),
        arrived_at=jnp.full(players, jnp.inf, jnp.float32),
        group_route=jnp.full((max(stages, 1), players), -1, jnp.int32),
    )


def defend_state(players: int) -> DefendState:
    """The defenders' state before their first call."""
    return DefendState(hold=jnp.full(players, -1, jnp.int32), next_move=jnp.zeros(players, jnp.float32))


class AttackOrders(NamedTuple):
    """What the attack commander decides in one call, P each (`group_route` is S x P)."""

    begin: Any  # the bot starts a stage now
    stage_of: Any  # the stage of the bot's order, -1 for none
    route: Any
    depart_at: Any
    group_route: Any


def pick_weighted(key: jax.Array, weights: jax.Array, count: int) -> jax.Array:
    """`count` indexes into `weights`, each drawn with chance in proportion to its weight. One uniform number
    a pick, read against the cumulative weights, in place of a Gumbel number for every weight of every pick."""
    cumulative = jnp.cumsum(weights)
    u = jax.random.uniform(key, (count,)) * cumulative[-1]
    return jnp.argmax(cumulative[None, :] > u[:, None], axis=1).astype(jnp.int32)


def attack_commander(
    tables: AttackTables, obs: TeamObservations, st: AttackState, params: JaxScriptedParams, key: jax.Array
) -> AttackOrders:
    """The attack commander: a bot whose stage changed starts it, leaving with its group's spacing and on its
    group's route, which the first member of the group that starts the stage picks. `st` is the state after
    a dead player's reset."""
    now = obs.time
    count = obs.alive.shape[0]
    live = obs.alive & obs.active
    rank = jnp.cumsum(live) - 1
    stage = _stage(obs)
    begin = live & (st.stage != stage)
    depart_at = jnp.where(begin, now + (rank % params.group_size) * params.spacing_seconds, st.depart_at)
    stage_of = jnp.where(begin, stage, st.stage)
    routes = (tables.lengths[stage] > 0).sum()
    k = jnp.arange(tables.lengths.shape[1])
    weights = jnp.where(k < routes, params.spread / jnp.maximum(routes, 1), 0.0) + jnp.where(
        k == 0, 1.0 - params.spread, 0.0
    )
    picks = pick_weighted(key, weights, count)
    group = rank // params.group_size
    same = begin[None, :] & (group[None, :] == group[:, None])
    leader = jnp.argmax(same, axis=1)
    known = st.group_route[stage, group]
    chosen = jnp.where(known >= 0, known, picks[leader]).astype(jnp.int32)
    chosen = jnp.where(routes > 0, chosen, -1)
    route = jnp.where(begin, chosen, st.route)
    rows = jnp.where(begin, group, count)
    group_route = st.group_route.at[stage, rows].set(chosen, mode="drop")
    return AttackOrders(begin, stage_of, route, depart_at, group_route)


def reset_dead_attackers(obs: TeamObservations, state: AttackState) -> AttackState:
    """A player that died starts over when it respawns."""
    dead = new_lives(obs)
    return state._replace(
        stage=jnp.where(dead, -1, state.stage),
        route=jnp.where(dead, -1, state.route),
        depart_at=jnp.where(dead, 0.0, state.depart_at),
        pointer=jnp.where(dead, 0, state.pointer),
        first_seen=jnp.where(dead, jnp.nan, state.first_seen),
        last_seen=jnp.where(dead, -jnp.inf, state.last_seen),
        stopped=jnp.where(dead, False, state.stopped),
        arrived_at=jnp.where(dead, jnp.inf, state.arrived_at),
    )


def scripted_attackers(tables: AttackTables) -> PolicyFn:
    """The scripted attackers' policy on a map's routes."""
    return functools.partial(_scripted_attack, tables)


def _scripted_attack(
    tables: AttackTables, obs: TeamObservations, state: AttackState, params: JaxScriptedParams, key: jax.Array
) -> tuple[TeamOrders, AttackState]:
    now = obs.time
    count = obs.alive.shape[0]
    live = obs.alive & obs.active
    st = reset_dead_attackers(obs, state)
    route_key, react_key = jax.random.split(key)
    commanded = attack_commander(tables, obs, st, params, route_key)
    begin, stage_of, route, depart_at, group_route = commanded
    pointer = jnp.where(begin, 0, st.pointer)
    stopped = jnp.where(begin, False, st.stopped)
    # Skill: who has seen an enemy for the reaction time.
    seen = obs.enemies.any(axis=1)
    first_seen = jnp.where(seen, jnp.where(jnp.isnan(st.first_seen), now, st.first_seen), jnp.nan)
    last_seen = jnp.where(seen, now, st.last_seen)
    engaged = ~jnp.isnan(first_seen) & (now - first_seen >= params.reaction - _SLACK)
    draw = live & engaged & ~stopped
    # Skill: an engaged, walking bot stops unless the aggression draw keeps it walking.
    keep = jax.random.uniform(react_key, (count,)) < params.aggression
    stopped = stopped | (draw & ~keep)
    stopped = stopped & ~(now - last_seen >= params.calm_seconds - _SLACK)
    safe_stage = jnp.maximum(stage_of, 0)
    safe_route = jnp.maximum(route, 0)
    has_route = live & (route >= 0) & (stage_of >= 0)
    lengths = jnp.where(has_route, tables.lengths[safe_stage, safe_route], 0)
    row = jnp.where(has_route[:, None], tables.waypoints[safe_stage, safe_route], -1)
    # A bot moves out only once its gun is racked, as the puppets rack after each spawn and resupply.
    walking = live & ~stopped & (now >= depart_at - _SLACK) & (lengths > 0) & ~_racking(obs)
    width = row.shape[1]

    # A bot passes every waypoint it stands in, one after another, up to its route's last: its pointer moves to
    # the first waypoint from it on that is another area, or to the last. One pass over the row, no loop.
    k = jnp.arange(width)
    stops = (k[None, :] >= pointer[:, None]) & ((row != obs.nav_area[:, None]) | (k[None, :] >= lengths[:, None] - 1))
    pointer = jnp.where(walking, jnp.where(stops, k, width).min(axis=1).astype(jnp.int32), pointer)
    current = jnp.take_along_axis(row, jnp.minimum(pointer, width - 1)[:, None], axis=1)[:, 0]
    # At the end of the route: after a wait, sweep the objective's areas so that a defender who stands in
    # the zone out of sight, and so stops the capture, is found. Each bot starts at its own area.
    at_end = walking & (pointer == lengths - 1) & (obs.nav_area == current)
    arrived_at = jnp.where(begin | ~at_end, jnp.inf, jnp.minimum(st.arrived_at, now))
    zone_count = tables.zone_counts[safe_stage]
    turn = jnp.floor((now - arrived_at - SWEEP_DELAY) / SWEEP_PERIOD).astype(jnp.int32)
    sweep_index = (turn + obs.players) % jnp.maximum(zone_count, 1)
    sweep_area = tables.zone[safe_stage, sweep_index]
    sweeping = walking & (now - arrived_at >= SWEEP_DELAY - _SLACK) & (zone_count > 1)
    goal_area = jnp.where(sweeping, sweep_area, current)
    orders = TeamOrders(
        move_area=jnp.where(walking, goal_area, obs.nav_area).astype(jnp.int32),
        stance=jnp.where(live & stopped, _CROUCH, 0).astype(jnp.int32),
        aim_agent=_nearest_enemy(obs),
        # The engagement model holds the first shot back for the reaction time, for both teams.
        fire=seen & live,
        reload=scripted_reload(obs),
    )
    new = AttackState(stage_of, route, depart_at, pointer, first_seen, last_seen, stopped, arrived_at, group_route)
    return armed_orders(obs, orders), new


class DefendOrders(NamedTuple):
    """What the defend commander decides in one call, P each: the area to hold or to counterattack to (-1
    for none), and which of the two it is."""

    area: Any
    holding: Any
    counter: Any
    state: DefendState


def defend_commander(
    tables: DefendTables, obs: TeamObservations, state: DefendState, params: JaxScriptedParams, key: jax.Array
) -> DefendOrders:
    """The defend commander: each defender holds one hold position and rotates; in a counterattack all go
    to the objective."""
    now = obs.time
    count = obs.alive.shape[0]
    live = obs.alive & obs.active
    gone = new_lives(obs)
    hold = jnp.where(gone, -1, state.hold)
    next_move = jnp.where(gone, 0.0, state.next_move)
    stage = _stage(obs)
    holds = tables.counts[stage]
    here = live & obs.active & (holds > 0)
    counter = here & obs.counterattack & (obs.objective_index >= 0)
    holding = here & ~counter
    # A hold position of the stage before is no hold of this one: the bot picks again at once.
    stale = ~(tables.holds[stage] == hold[:, None]).any(axis=1)
    pick = holding & ((hold < 0) | stale | (now >= next_move - _SLACK))
    # One draw a player for both choices: the hold position and the wait.
    draw = jax.random.uniform(key, (2, count))
    index = jnp.minimum(jnp.floor(draw[0] * holds), jnp.maximum(holds, 1) - 1).astype(jnp.int32)
    wait = draw[1]
    hold = jnp.where(pick, tables.holds[stage, index], hold)
    next_move = jnp.where(pick, now + params.rotate_seconds * (0.5 + wait), next_move)
    area = jnp.where(counter, tables.objective[stage], jnp.where(holding, hold, -1))
    return DefendOrders(area.astype(jnp.int32), holding, counter, DefendState(hold, next_move))


def scripted_defenders(tables: DefendTables) -> PolicyFn:
    """The scripted defenders' policy on a map's hold positions."""
    return functools.partial(_scripted_defend, tables)


def _scripted_defend(
    tables: DefendTables, obs: TeamObservations, state: DefendState, params: JaxScriptedParams, key: jax.Array
) -> tuple[TeamOrders, DefendState]:
    live = obs.alive & obs.active
    decided = defend_commander(tables, obs, state, params, key)
    seen = obs.enemies.any(axis=1)
    orders = TeamOrders(
        # A bot stays where it is until its gun is racked, as the puppets rack after each spawn and resupply.
        move_area=jnp.where(_racking(obs), obs.nav_area, decided.area).astype(jnp.int32),
        stance=jnp.where(decided.holding & seen, _CROUCH, 0).astype(jnp.int32),
        aim_agent=_nearest_enemy(obs),
        fire=seen & live,
        reload=scripted_reload(obs),
    )
    return armed_orders(obs, orders), decided.state


def round_keys(seeds: Sequence[int]) -> jax.Array:
    """One JAX key per 64-bit round seed: the low 32 bits seed it, and the high 32 bits are folded in."""
    values = np.asarray([int(seed) % 2**64 for seed in seeds], dtype=np.uint64)
    low = jnp.asarray((values & 0xFFFFFFFF).astype(np.uint32))
    high = jnp.asarray((values >> np.uint64(32)).astype(np.uint32))
    return jax.vmap(lambda lo, hi: jax.random.fold_in(jax.random.key(lo), hi))(low, high)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_batched_call(
    fn: Callable[[TeamObservations, Any, Any, jax.Array], tuple[Any, Any]],
    obs: TeamObservations,
    state: Any,
    params: Any,
    keys: jax.Array,
) -> tuple[Any, Any]:
    return jax.vmap(fn, in_axes=(0, 0, None, 0))(obs, state, params, keys)


class _BoundCall:
    """Binds a static policy function to the module-level batched `jax.jit` helper."""

    __slots__ = ("_fn", "_prefix")

    def __init__(self, fn: Any, *prefix: Any) -> None:
        self._fn = fn
        self._prefix = prefix

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*self._prefix, *args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.lower(*self._prefix, *args, **kwargs)

    def trace(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.trace(*self._prefix, *args, **kwargs)


class JaxTeamPolicy:
    """A JAX policy as a `TeamPolicy`, over NumPy observations: one jitted call per decision step over every round.

    Each round has its own key from its seed; a step's key folds in the decision step's number, so a round
    plays the same in a batch of any size. The state is built on the first call, from the team's size and
    the number of agents. With `intents`, the function gives level-1 intents (`IntentArrays`); the commands
    are level 0's for them, and `intents` holds the last step's intents (R x P). A function that also orders the lights
    of its bots gives the pair of its intents and `mapgen.sim.intent.LightOrders`, which `lights` then holds.
    """

    def __init__(
        self,
        fn: Callable[[TeamObservations, Any, Any, jax.Array], tuple[Any, Any]],
        init: Callable[..., Any],
        params: Any,
        seeds: Sequence[int],
        *,
        intents: bool = False,
    ) -> None:
        self.params = params
        self.init = init
        self.state: Any = None
        self.intents: IntentArrays | None = None
        self.lights: LightOrders | None = None
        self._intent_form = intents
        self._call = _BoundCall(_jit_batched_call, fn)
        self.restart(seeds)

    def restart(self, seeds: Sequence[int]) -> None:
        """Play new rounds from these seeds with the same compiled function: the state starts afresh."""
        self.keys = round_keys(seeds)
        self.state = None
        self.intents = None
        self.lights = None
        self._rounds = len(seeds)

    def act_batch(self, step: TeamStep) -> TeamCommands:
        if self.state is None:
            one = self.init(len(step.players), step.positions.shape[1])
            self.state = jax.tree_util.tree_map(lambda leaf: jnp.broadcast_to(leaf, (self._rounds, *leaf.shape)), one)
        number = round(step.time / DECISION_STEP)
        keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(self.keys, number)
        out, self.state = self._call(team_observations(step), self.state, self.params, keys)
        if self._intent_form:
            if not isinstance(out, IntentArrays):
                out, lights = out
                self.lights = jax.tree_util.tree_map(np.asarray, lights)
            self.intents = jax.tree_util.tree_map(np.asarray, out)
            out = command(out)._replace(reload=out.reload)
        return team_commands(out)


class JaxScriptedAttackerFactory:
    """The JAX scripted attackers, batch form only; routes are found once per map."""

    def __init__(self, params: ScriptedParams = DEFAULT_PARAMS) -> None:
        self.book = RouteBook(params)
        self.params = params

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        raise NotImplementedError("the JAX policies play one round as a batch of one")

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        stages = len(sim_map.stages)
        fn = scripted_attackers(attack_tables(sim_map, self.book))
        return JaxTeamPolicy(fn, lambda players, _: attack_state(players, stages), jax_params(self.params), seeds)


class JaxScriptedDefenderFactory:
    """The JAX scripted defenders, batch form only."""

    def __init__(self, params: ScriptedParams = DEFAULT_PARAMS) -> None:
        self.params = params

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        raise NotImplementedError("the JAX policies play one round as a batch of one")

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        fn = scripted_defenders(defend_tables(sim_map, self.params))
        return JaxTeamPolicy(fn, lambda players, _: defend_state(players), jax_params(self.params), seeds)


def scripted_policies(
    sim_map: SimMap,
    *,
    attackers: int,
    defenders: int,
    attack: ScriptedParams = DEFAULT_PARAMS,
    defend: ScriptedParams = DEFAULT_PARAMS,
) -> JaxPolicies:
    """The scripted attackers and defenders as the JAX core's policy hook, with a walk to every area they name."""
    # Imported here: only the old match needs them, and the live puppets must not load it.
    from mapgen.sim.jaxbatch import JaxPolicies, JaxTeam  # noqa: PLC0415

    attack_table = attack_tables(sim_map, RouteBook(attack))
    defend_table = defend_tables(sim_map, defend)
    named = np.concatenate(
        [np.asarray(t).ravel() for t in (attack_table.waypoints, defend_table.holds, defend_table.objective)]
    )
    stages = len(sim_map.stages)
    teams = {
        attackers: JaxTeam(
            scripted_attackers(attack_table), lambda players: attack_state(players, stages), jax_params(attack)
        ),
        defenders: JaxTeam(scripted_defenders(defend_table), defend_state, jax_params(defend)),
    }
    return JaxPolicies(sim_map, teams, sorted({int(a) for a in named if a >= 0}))


__all__ = [
    "CHOICE_FEATURES",
    "CHOICE_SCALE",
    "PLACES",
    "AttackState",
    "AttackTables",
    "Choices",
    "DefendState",
    "DefendTables",
    "JaxScriptedAttackerFactory",
    "JaxScriptedDefenderFactory",
    "JaxScriptedParams",
    "JaxTeamPolicy",
    "attack_state",
    "attack_tables",
    "choice_features",
    "choice_tables",
    "defend_state",
    "defend_tables",
    "jax_params",
    "round_keys",
    "scripted_attackers",
    "scripted_defenders",
    "scripted_policies",
]
