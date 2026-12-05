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
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
from scipy.sparse.csgraph import dijkstra

from mapgen.sim.commander import DefendCommander
from mapgen.sim.jaxbatch import JaxPolicies, JaxTeam
from mapgen.sim.jaxmotor import IntentArrays, command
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
    team_commands,
    team_observations,
)
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams, waypoints

_CROUCH = STANCES.index("crouch")
# Times are float32 game seconds on decision steps: 5.2 - 2.2 comes out just under 3. A wait counts as
# over when it is within this many seconds of its length, far below one decision step.
_SLACK = 1e-3
# Attackers that stand at the end of their route this long without the stage being taken start to sweep the
# objective's areas: each walks to the nearest zone area no attacker has seen yet, one bot to an area, and when
# every area has been seen, to the one seen longest ago.
SWEEP_DELAY = 10.0
# Passes in which bots that want the same area settle it by walking distance before the rest take areas by turn.
SWEEP_PASSES = 2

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
    zone_seen_at: Any  # S x Z: when an attacker last saw each zone area of the stage, -inf before (team-wide)
    sweep_target: Any  # the zone slot the bot sweeps to, -1 for none
    sweep_picked: Any  # when that slot was last seen at the moment the bot picked it, -inf for unseen
    sweep_from: Any  # the zone slot the bot last stood in, -1 before (its route's end counts)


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


def _pad(rows: Sequence[Sequence[int]], width: int) -> np.ndarray[Any, np.dtype[np.int32]]:
    table = np.full((len(rows), max(width, 1)), -1, dtype=np.int32)
    for i, row in enumerate(rows):
        table[i, : len(row)] = row
    return table


class AttackTables(NamedTuple):
    """The waypoints of every route of every stage: S x R x W padded with -1, and their counts S x R, and the
    nav areas of each stage's objective, which attackers that arrived sweep when the capture does not finish,
    with what the sweep reads: which zone areas each nav area sees, and the walking costs to them."""

    waypoints: Any
    lengths: Any
    zone: Any  # S x Z: the objective's nav areas, ascending, padded with -1
    zone_counts: Any  # S
    area_ids: Any  # N: the map's area ids, ascending (padded with the largest int32)
    sees_zone: Any  # S x N x Z: the nav visibility says area n sees zone area z, or n is z
    zone_cost: Any  # S x Z x Z: walking distance from zone area to zone area, inf with no walk
    end_cost: Any  # S x R x Z: walking distance from each route's last area to each zone area

    def padded(self, pad: Callable[[Any, Any, Sequence[int]], Any]) -> AttackTables:
        """The tables with their routes, waypoints and zone areas padded by `pad` (`JaxBatch.padded`): padded
        routes have no waypoints and lie past the stage's routes, so they are never picked or read; padded
        zone areas are -1 and never picked."""
        tables = (
            pad(self.waypoints, -1, (1, 2)),
            pad(self.lengths, 0, (1,)),
            pad(self.zone, -1, (1,)),
            self.zone_counts,
            pad(self.area_ids, np.iinfo(np.int32).max, (0,)),
            pad(self.sees_zone, False, (1, 2)),
            pad(self.zone_cost, np.inf, (1, 2)),
            pad(self.end_cost, np.inf, (1, 2)),
        )
        return AttackTables(*(jnp.asarray(t) for t in tables))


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
    stages = [[waypoints(route) for route in book.routes(sim_map, s)] for s in range(len(sim_map.stages))]
    routes = max((len(s) for s in stages), default=0)
    width = max((len(w) for s in stages for w in s), default=0)
    table = np.full((len(stages), max(routes, 1), max(width, 1)), -1, dtype=np.int32)
    lengths = np.zeros((len(stages), max(routes, 1)), dtype=np.int32)
    for s, rows in enumerate(stages):
        if rows:
            table[s, : len(rows)] = _pad(rows, table.shape[2])
            lengths[s, : len(rows)] = [len(w) for w in rows]
    zones = [sorted(set(st.objective_areas)) for st in sim_map.stages]
    zone = _pad(zones, max((len(z) for z in zones), default=0))
    sees, zone_cost, end_cost = _sweep_tables(sim_map, zone, table, lengths)
    return AttackTables(
        jnp.asarray(table),
        jnp.asarray(lengths),
        jnp.asarray(zone),
        jnp.asarray(np.array([len(z) for z in zones], dtype=np.int32)),
        jnp.asarray(np.array(sorted(a.id for a in sim_map.areas) or [-1], dtype=np.int32)),
        jnp.asarray(sees),
        jnp.asarray(zone_cost, jnp.float32),
        jnp.asarray(end_cost, jnp.float32),
    )


def _sweep_tables(
    sim_map: SimMap, zone: np.ndarray[Any, Any], table: np.ndarray[Any, Any], lengths: np.ndarray[Any, Any]
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """For the zone areas (S x Z, -1 padded): which areas see each (S x N x Z, areas by ascending id, from the
    nav's visibility matrix), and the walking distances to each from every zone area (S x Z x Z) and from the
    last waypoint of every route (S x R x Z); inf where there is no walk."""
    ids = sorted(a.id for a in sim_map.areas)
    position = {a.id: i for i, a in enumerate(sim_map.areas)}
    order = np.array([position[i] for i in ids], dtype=np.int64)
    stages, width = zone.shape
    sees = np.zeros((stages, max(len(ids), 1), width), dtype=bool)
    zone_cost = np.full((stages, width, width), np.inf)
    end_cost = np.full((stages, table.shape[1], width), np.inf)
    if not ids or not (zone >= 0).any():
        return sees, zone_cost, end_cost
    graph = nx.to_scipy_sparse_array(sim_map.graph(), nodelist=ids, weight="distance", format="csr")
    # A zero-length edge must stay an edge.
    graph.data = np.maximum(graph.data, 1e-6)
    sorted_index = {a: i for i, a in enumerate(ids)}
    for s in range(stages):
        slots = [(z, int(a)) for z, a in enumerate(zone[s]) if a in sorted_index]
        if not slots:
            continue
        columns = np.array([position[a] for _, a in slots])
        bits = (sim_map.visibility[:, columns >> 3] & (0x80 >> (columns & 7)).astype(np.uint8)) != 0
        zs = np.array([z for z, _ in slots])
        sees[s][:, zs] = bits[order]
        sees[s][[sorted_index[a] for _, a in slots], zs] = True
        targets = [sorted_index[a] for _, a in slots]
        ends = [int(table[s, r, lengths[s, r] - 1]) for r in range(table.shape[1]) if lengths[s, r] > 0]
        sources = targets + [sorted_index[a] for a in ends if a in sorted_index]
        found = np.asarray(dijkstra(graph, directed=True, indices=sources))[:, targets]
        zone_cost[s][np.ix_(zs, zs)] = found[: len(targets)]
        row = len(targets)
        for r in range(table.shape[1]):
            if lengths[s, r] > 0 and int(table[s, r, lengths[s, r] - 1]) in sorted_index:
                end_cost[s, r, zs] = found[row]
                row += 1
    return sees, zone_cost, end_cost


def defend_tables(sim_map: SimMap, params: ScriptedParams) -> DefendTables:
    finder = DefendCommander(sim_map, params, np.random.default_rng(0))
    holds = [finder.holds(s) for s in range(len(sim_map.stages))]
    objective = [st.objective.nav_areas[0] if st.objective is not None else -1 for st in sim_map.stages]
    return DefendTables(
        jnp.asarray(_pad(holds, max((len(h) for h in holds), default=0))),
        jnp.asarray(np.array([len(h) for h in holds], dtype=np.int32)),
        jnp.asarray(np.array(objective, dtype=np.int32)),
    )


def attack_state(players: int, stages: int, zone_width: int) -> AttackState:
    """The attackers' state before their first call; `zone_width` is the zone table's width (Z)."""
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
        zone_seen_at=jnp.full((max(stages, 1), max(zone_width, 1)), -jnp.inf, jnp.float32),
        sweep_target=jnp.full(players, -1, jnp.int32),
        sweep_picked=jnp.full(players, -jnp.inf, jnp.float32),
        sweep_from=jnp.full(players, -1, jnp.int32),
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
    live = obs.alive & obs.active
    dead = ~obs.alive & live.any()
    return state._replace(
        stage=jnp.where(dead, -1, state.stage),
        route=jnp.where(dead, -1, state.route),
        depart_at=jnp.where(dead, 0.0, state.depart_at),
        pointer=jnp.where(dead, 0, state.pointer),
        first_seen=jnp.where(dead, jnp.nan, state.first_seen),
        last_seen=jnp.where(dead, -jnp.inf, state.last_seen),
        stopped=jnp.where(dead, False, state.stopped),
        arrived_at=jnp.where(dead, jnp.inf, state.arrived_at),
        sweep_target=jnp.where(dead, -1, state.sweep_target),
        sweep_from=jnp.where(dead, -1, state.sweep_from),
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
    walking = live & ~stopped & (now >= depart_at - _SLACK) & (lengths > 0)
    width = row.shape[1]

    # A bot passes every waypoint it stands in, one after another, up to its route's last: its pointer moves to
    # the first waypoint from it on that is another area, or to the last. One pass over the row, no loop.
    k = jnp.arange(width)
    stops = (k[None, :] >= pointer[:, None]) & ((row != obs.nav_area[:, None]) | (k[None, :] >= lengths[:, None] - 1))
    pointer = jnp.where(walking, jnp.where(stops, k, width).min(axis=1).astype(jnp.int32), pointer)
    current = jnp.take_along_axis(row, jnp.minimum(pointer, width - 1)[:, None], axis=1)[:, 0]
    # At the end of the route: after a wait, sweep the objective's areas so that a defender who stands in
    # the zone out of sight, and so stops the capture, is found.
    at_end = walking & (pointer == lengths - 1) & (obs.nav_area == current)
    swept = st.arrived_at <= now  # a bot on its sweep walks away from its route's end and stays on it
    arrived_at = jnp.where(begin | ~(at_end | (walking & swept)), jnp.inf, jnp.minimum(st.arrived_at, now))
    zone_count = tables.zone_counts[safe_stage]
    sweeping = walking & (now - arrived_at >= SWEEP_DELAY - _SLACK) & (zone_count > 1)
    sweep = _sweep(tables, obs, st, begin=begin, sweeping=sweeping, route=route)
    goal_area = jnp.where(
        sweeping & (sweep.target >= 0), tables.zone[_stage(obs), jnp.maximum(sweep.target, 0)], current
    )
    orders = TeamOrders(
        move_area=jnp.where(walking, goal_area, obs.nav_area).astype(jnp.int32),
        stance=jnp.where(live & stopped, _CROUCH, 0).astype(jnp.int32),
        aim_agent=_nearest_enemy(obs),
        fire=engaged & live,
    )
    new = AttackState(
        stage_of,
        route,
        depart_at,
        pointer,
        first_seen,
        last_seen,
        stopped,
        arrived_at,
        group_route,
        sweep.seen_at,
        sweep.target,
        sweep.picked,
        sweep.source,
    )
    return orders, new


def _best_area(cand: Any, row: Any, cost: Any) -> Any:
    """Per bot (P x Z candidates), the candidate slot seen longest ago, then nearest, then lowest; -1 for none."""
    oldest = jnp.where(cand, row[None, :], jnp.inf).min(axis=1)
    cand = cand & (row[None, :] == oldest[:, None])
    nearest = jnp.where(cand, cost, jnp.inf).min(axis=1)
    cand = cand & (cost == nearest[:, None])
    return jnp.where(cand.any(axis=1), jnp.argmax(cand, axis=1), -1).astype(jnp.int32)


class Sweep(NamedTuple):
    """The sweep's part of the attack state after one call."""

    seen_at: Any  # S x Z
    target: Any  # P
    picked: Any  # P: the target's seen time at the pick
    source: Any  # P


def _sweep(
    tables: AttackTables, obs: TeamObservations, st: AttackState, *, begin: Any, sweeping: Any, route: Any
) -> Sweep:
    """The zone sweep: every living attacker marks the zone areas it sees; then each sweeping bot that has no
    target, stands in it, or whose unseen target was seen, picks the zone area seen longest ago (an area never
    seen first), nearest by walking distance, the lowest area id on a tie, among the areas it can walk to that
    no other bot is heading for (any area when all are taken). Two bots that want the same area: the nearer
    gets it, the lower player on a tie, and the other picks again; after two such passes, the bots still left
    take the free areas in turn by player, the area seen longest ago and the lowest area id first."""
    now = obs.time
    live = obs.alive & obs.active
    stage = _stage(obs)
    # The state is as wide as the map's zone table; a batch's padding only adds -1 slots past it.
    width = st.zone_seen_at.shape[1]
    zone = tables.zone[stage, :width]
    valid = zone >= 0
    ids = tables.area_ids
    index = jnp.clip(jnp.searchsorted(ids, obs.nav_area, method="compare_all"), 0, ids.shape[0] - 1)
    known = ids[index] == obs.nav_area
    sees = (
        tables.sees_zone[stage, index, :width] & (known & live & (obs.objective_index >= 0))[:, None] & valid[None, :]
    )
    row = jnp.where(sees.any(axis=0), now, st.zone_seen_at[stage])
    seen_at = st.zone_seen_at.at[stage].set(row)

    standing = (obs.nav_area[:, None] == zone[None, :]) & valid[None, :]
    source = jnp.where(begin, -1, st.sweep_from)
    source = jnp.where(standing.any(axis=1), jnp.argmax(standing, axis=1), source).astype(jnp.int32)
    from_zone = tables.zone_cost[stage, jnp.maximum(source, 0), :width]
    from_end = tables.end_cost[stage, jnp.maximum(route, 0), :width]
    cost = jnp.where((source >= 0)[:, None], from_zone, from_end)

    target = jnp.where(begin | ~sweeping, -1, st.sweep_target)
    safe = jnp.maximum(target, 0)
    # A bot picks again when it stands in its target, or when its target was unseen and now is seen.
    reached = obs.nav_area == zone[safe]
    found = jnp.isneginf(st.sweep_picked) & (row[safe] > -jnp.inf)
    need = sweeping & ((target < 0) | reached | found)
    reach = valid[None, :] & jnp.isfinite(cost)
    players = jnp.arange(target.shape[0])
    slots = jnp.arange(width)
    target = jnp.where(need, -1, target).astype(jnp.int32)
    claimed = ((target[:, None] == slots[None, :]) & (target >= 0)[:, None]).any(axis=0)
    pending = need
    # Twice, every bot still to pick names its best free area, and each named area goes to the nearest of the
    # bots that named it (the lowest player on a tie). A fixed number of passes keeps the play loop the same
    # size for any team and any zone; bots are rarely left after two.
    for _ in range(SWEEP_PASSES):
        best = _best_area(reach & ~claimed[None, :] & pending[:, None], row, cost)
        named = (best[:, None] == slots[None, :]) & (best >= 0)[:, None]
        closest = jnp.where(named, cost, jnp.inf).min(axis=0)
        winners = named & (cost == closest[None, :])
        winner = jnp.argmax(winners, axis=0)
        won = (best >= 0) & (winner[jnp.maximum(best, 0)] == players)
        target = jnp.where(won, best, target)
        pending = pending & ~won
        claimed = claimed | winners.any(axis=0)
    # The bots still left take the free areas in turn, by player: the area seen longest ago, the lowest area
    # id first. A bot that cannot walk to its area, or finds none free, shares its best area with another bot.
    free = valid & ~claimed
    order = jnp.argsort(jnp.where(free, row, jnp.inf), stable=True)
    rank = jnp.cumsum(pending) - 1
    turn = order[jnp.clip(rank, 0, width - 1)]
    given = pending & (rank < free.sum()) & reach[players, turn]
    target = jnp.where(given, turn, target)
    pending = pending & ~given
    target = jnp.where(pending, _best_area(reach, row, cost), target).astype(jnp.int32)
    picked = jnp.where(need, row[jnp.maximum(target, 0)], st.sweep_picked)
    return Sweep(seen_at, target, picked, source)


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
    gone = ~obs.alive & live.any()
    hold = jnp.where(gone, -1, state.hold)
    next_move = jnp.where(gone, 0.0, state.next_move)
    stage = _stage(obs)
    holds = tables.counts[stage]
    here = live & obs.active & (holds > 0)
    counter = here & obs.counterattack & (obs.objective_index >= 0)
    holding = here & ~counter
    pick = holding & ((hold < 0) | (now >= next_move - _SLACK))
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
        move_area=decided.area,
        stance=jnp.where(decided.holding & seen, _CROUCH, 0).astype(jnp.int32),
        aim_agent=_nearest_enemy(obs),
        fire=seen & live,
    )
    return orders, decided.state


def round_keys(seeds: Sequence[int]) -> jax.Array:
    """One JAX key per 64-bit round seed: the low 32 bits seed it, and the high 32 bits are folded in."""
    values = np.asarray([int(seed) % 2**64 for seed in seeds], dtype=np.uint64)
    low = jnp.asarray((values & 0xFFFFFFFF).astype(np.uint32))
    high = jnp.asarray((values >> np.uint64(32)).astype(np.uint32))
    return jax.vmap(lambda lo, hi: jax.random.fold_in(jax.random.key(lo), hi))(low, high)


class JaxTeamPolicy:
    """A JAX policy as a `TeamPolicy` for the NumPy batch: one jitted call per decision step over every round.

    Each round has its own key from its seed; a step's key folds in the decision step's number, so a round
    plays the same in a batch of any size. The state is built on the first call, from the team's size and
    the number of agents. With `intents`, the function gives level-1 intents (`IntentArrays`); the commands
    are level 0's for them, and `intents` holds the last step's intents (R x P).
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
        self._intent_form = intents
        self._call = jax.jit(jax.vmap(fn, in_axes=(0, 0, None, 0)))
        self.restart(seeds)

    def restart(self, seeds: Sequence[int]) -> None:
        """Play new rounds from these seeds with the same compiled function: the state starts afresh."""
        self.keys = round_keys(seeds)
        self.state = None
        self.intents = None
        self._rounds = len(seeds)

    def act_batch(self, step: TeamStep) -> TeamCommands:
        if self.state is None:
            one = self.init(len(step.players), step.positions.shape[1])
            self.state = jax.tree_util.tree_map(lambda leaf: jnp.broadcast_to(leaf, (self._rounds, *leaf.shape)), one)
        number = round(step.time / DECISION_STEP)
        keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(self.keys, number)
        out, self.state = self._call(team_observations(step), self.state, self.params, keys)
        if self._intent_form:
            self.intents = jax.tree_util.tree_map(np.asarray, out)
            out = command(out)
        return team_commands(out)


class JaxScriptedAttackerFactory:
    """The JAX scripted attackers for `PolicyDriver`, batch form only; routes are found once per map."""

    def __init__(self, params: ScriptedParams = DEFAULT_PARAMS) -> None:
        self.book = RouteBook(params)
        self.params = params

    def __call__(self, sim_map: SimMap, stage: StageState, seed: int, team: int) -> Policy:
        raise NotImplementedError("the JAX policies play one round as a batch of one")

    def batch(self, sim_map: SimMap, stage: StageState, seeds: Sequence[int], team: int) -> JaxTeamPolicy:
        stages = len(sim_map.stages)
        tables = attack_tables(sim_map, self.book)
        fn, width = scripted_attackers(tables), tables.zone.shape[1]
        return JaxTeamPolicy(
            fn, lambda players, _: attack_state(players, stages, width), jax_params(self.params), seeds
        )


class JaxScriptedDefenderFactory:
    """The JAX scripted defenders for `PolicyDriver`, batch form only."""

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
    attack_table = attack_tables(sim_map, RouteBook(attack))
    defend_table = defend_tables(sim_map, defend)
    named = np.concatenate(
        [
            np.asarray(t).ravel()
            for t in (attack_table.waypoints, attack_table.zone, defend_table.holds, defend_table.objective)
        ]
    )
    stages = len(sim_map.stages)
    teams = {
        attackers: JaxTeam(
            scripted_attackers(attack_table),
            lambda players: attack_state(players, stages, attack_table.zone.shape[1]),
            jax_params(attack),
        ),
        defenders: JaxTeam(scripted_defenders(defend_table), defend_state, jax_params(defend)),
    }
    return JaxPolicies(sim_map, teams, sorted({int(a) for a in named if a >= 0}))


__all__ = [
    "AttackState",
    "AttackTables",
    "DefendState",
    "DefendTables",
    "JaxScriptedAttackerFactory",
    "JaxScriptedDefenderFactory",
    "JaxScriptedParams",
    "JaxTeamPolicy",
    "attack_state",
    "attack_tables",
    "defend_state",
    "defend_tables",
    "jax_params",
    "round_keys",
    "scripted_attackers",
    "scripted_defenders",
    "scripted_policies",
]
