"""Team policy driver, perception, hearing, lighting and `JaxPolicies` for `mapgen.sim.jaxbatch`."""

from __future__ import annotations

import functools
import math
from collections.abc import (
    Callable,
    Hashable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
)

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    botpath,
    deafness,
    fireperception,
    habits,
    silhouettes,
    soundevents,
    stepperception,
    turning,
    weapon_stats,
    weaponlights,
)
from mapgen.sim import (
    glare as glare_module,
)
from mapgen.sim._jaxbatch_engagement import JaxEngagement
from mapgen.sim._jaxbatch_runtime import (
    _CHARGE_ASKS,
    _THROW_FIELDS,
    _TO_THE_CORE,
    LONGEST_SHOT,
    State,
    _facade_attr,
    _is_device_tree,
    _per_viewer,
    _with_ask,
    agent_squared_distances,
    shared_table,
    walk_units,
)
from mapgen.sim.agentspec import SimCoreError
from mapgen.sim.climbs import movement_of
from mapgen.sim.concealment import (
    cover_volumes,
    depth_through,
)
from mapgen.sim.constants import TICK
from mapgen.sim.countedareas import counted_in
from mapgen.sim.explosive_use import (
    DANGERS,
    DEFAULT_SMOKE_LIFE_TICKS,
    EYE_HEIGHT,
    VIEW_MEMORY,
    body_behind,
    driven_yaw,
    remembered_view_point,
    stand_in_yaw,
    turned_view,
)
from mapgen.sim.grenadeenv import REST_HEIGHT as CHARGE_REST_HEIGHT
from mapgen.sim.healthbit import health_bit
from mapgen.sim.jaxbullets import once
from mapgen.sim.jaxmotor import (
    HEAD_TICKS,
    scripted_reload,
)
from mapgen.sim.jaxresupply import (
    in_own_spawn_zone,
    spawn_zone_table,
)
from mapgen.sim.joined import (
    most_rows,
    rows_of,
    whole,
)
from mapgen.sim.limits import SPRINT_ABOVE
from mapgen.sim.map import (
    Movement,
    SimMap,
    crouch_only,
)
from mapgen.sim.mapshare import room
from mapgen.sim.policy import (
    DECISION_STEP,
    EVENT_HISTORY,
    EVENT_KINDS,
    STANCES,
    VIEW_AHEAD,
    LoadoutArrays,
    StockFacts,
    TeamObservations,
    TeamOrders,
    device_loadout,
    loadout_arrays,
)
from mapgen.sim.settings import (
    Darkness,
    PositionNoise,
)
from mapgen.sim.sightfield import walled_ahead

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch


def _padded_bound(batch: JaxBatch, arg: Any) -> Any:
    """A policy's bound table padded to the batch's buckets when it knows how (a `padded` method taking the
    batch's `padded`), else as it is."""
    method = getattr(arg, "padded", None)
    return arg if method is None else jax.tree_util.tree_map(jnp.asarray, method(batch.padded))


def _unbind(fn: Callable[..., Any]) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """A policy function and the device arrays bound to it as leading arguments (none for other functions)."""
    if isinstance(fn, functools.partial) and not fn.keywords and all(_is_device_tree(a) for a in fn.args):
        return fn.func, tuple(fn.args)
    return fn, ()


@dataclass(frozen=True)
class JaxTeam:
    """One team's JAX policy (`mapgen.sim.policy`): the function, its state for P players, and its params."""

    fn: Callable[[TeamObservations, Any, Any, Any], tuple[TeamOrders, Any]]
    init: Callable[..., Any]
    params: Any


# The prefix of the fire-perception state in `JaxPolicies`'s own state, and its random stream.
_FIRE = "perceived."


_STOCK = "stock."


_FIRE_STREAM = 1000


# The prefix of the heard steps in `JaxPolicies`'s own state, and their random stream.
_STEPS = "steps."


_STEP_STREAM = 3000


_POSITION_STREAM = 2000


# The prefix of the teammate hits each player has seen, in `JaxPolicies`'s own state.
_MATES = "teammates."


# The prefix of each team's recent fire per area (A), in `JaxPolicies`'s own state.
_AREA_FIRE = "area_fire."


# How often a team's bots were sent to an area without a row in the walk table, in `JaxPolicies`'s own state.
IGNORED_GOALS: Final = "ignored_goals"


# The same for the rounds that passed close to its players and for the enemy steps they heard.
_AREA_PASS = "area_pass."


_AREA_STEP = "area_step."


_AREA_SOUND = "area_sound."  # the class of the last sound of a player heard in an area (`stepperception.SOUND_CLASSES`)


# What an enemy whose steps were heard adds to its area, once per this many seconds, where a shot adds 1: fire matters
# more. Both are choices.
_STEP_AMOUNT = 0.2


_STEP_WINDOW = 1.0


class JaxPolicies:
    """The policies of every team as a JAX hook: the policies' observation and command loop on the device.

    Every decision step each team's policy gets its players' observations, built from the core state, the
    sight matrix and the stage the checkpoint rules publish, and its `PathToArea` moves are applied: a new
    target sends the agent on the quickest walk from its area. Stance, aim and fire are kept in the hook's
    state (with each team's policy state) but not applied: the engagement model decides shooting. The walks
    are looked up in a table built before play with networkx, one shortest-path tree into each of
    `targets`, so a move to an area outside `targets` changes nothing: it is counted (`IGNORED_GOALS`).
    `stock_targets` are further areas that only stock bots go to. Each team walks the graph of its
    movement class, which its policy decides (`mapgen.sim.climbs.movement_of`): when a stock-bot team
    plays a map with edges stock bots do not use, the table holds the stock bots' walks after the
    human-like ones. A team's key is the hook's tick key
    folded with the team. Put the hook before the checkpoint rules; create one for each batch.

    A team function that is a `functools.partial` of device arrays (a policy bound to its map's tables)
    gets those arrays as loop inputs, with its params, so another table or param value reuses the loop.

    With `fire_perception` on, each player also perceives the gunfire the engagement model publishes
    (``fired_at`` in the core state), every tick, in the fields of `mapgen.sim.fireperception`: heard within
    the hearing range of the shot (shorter for a gun with a silencer), and seen when the round's
    end, at its target, is in the player's view and its area sees the target's area. The view is the one the
    bot's motor turns, and for a bot without a motor the flash's stand-in (`mapgen.sim.explosive_use.stand_in_yaw`).

    With `footsteps` on (it needs fire perception), each player also keeps the last step it heard of every other agent
    (`mapgen.sim.stepperception`), every tick.

    With the engagement model's suppression on, each player also sees the suppression level of the teammates
    it sees and, every tick, takes in the hits they take (`teammate_suppression` and `teammate_hit_time`).
    """

    def __init__(
        self,
        sim_map: SimMap,
        teams: Mapping[int, JaxTeam],
        targets: Sequence[int],
        *,
        stock_targets: Sequence[int] = (),
        fire_perception: bool = False,
        recent_fire: bool = False,
        position_noise: PositionNoise | None = None,
        footsteps: bool = False,
    ) -> None:
        if (recent_fire or footsteps) and not fire_perception:
            raise ValueError("the recent-fire summary and the footsteps need fire perception")
        self.fire_perception = fire_perception
        self.footsteps = footsteps
        # The position-reading switch: seen enemies and seen fire are observed with an error.
        self.position_noise = position_noise
        # The batch's low light (`Darkness`), which adds to the error; set when the batch is known.
        self._low_light: Darkness | None = None
        # Whether any gun has a flashlight or a laser, and whether any has rounds that draw a line; set when the batch
        # is known.
        self._lights = self._tracers = False
        self.recent_fire = recent_fire
        self.sim_map = sim_map
        self.teams = dict(sorted(teams.items()))
        # The areas that human-like bots go to, and those of all bots.
        self._human_targets = tuple(sorted({int(t) for t in targets}))
        self.targets = tuple(sorted({*self._human_targets, *(int(t) for t in stock_targets)}))
        move_fn = _facade_attr("movement_of", movement_of)
        self.movements: dict[int, Movement] = {team: move_fn(spec.fn) for team, spec in self.teams.items()}
        self._fns = {team: _unbind(spec.fn) for team, spec in self.teams.items()}
        self._team_inputs = {
            team: jax.tree_util.tree_map(jnp.asarray, (self._fns[team][1], spec.params))
            for team, spec in self.teams.items()
        }

    def trace_key(self) -> Hashable:
        return (
            self._every,
            self._by_class,
            self._stock_teams,
            self._loadout is not None,
            tuple((team, tuple(int(p) for p in players)) for team, players in self._players.items()),
            tuple((team, fn) for team, (fn, _) in self._fns.items()),
            self.fire_perception,
            self._tracers,
            self.footsteps,
            self._mates_under_fire,
            self._reloads_on_order,
            self.recent_fire,
            *(() if self.position_noise is None else (self.position_noise, self._low_light)),
        )

    def _movement_classes(self) -> list[Movement]:
        return ["human", "stock_bot"] if self._by_class else ["human"]

    def _padded_walks(self, batch: JaxBatch) -> tuple[Any, ...]:
        """The walk tables: the first edge from each area towards each target (-1 at the target or with no
        walk) and the edges of the walk (-1 with no walk), then for each stage and movement class one row of
        the walks to the area nearest the objective (`SimMap.objective_walks`), and those walks' edge counts and
        end areas. The first-edge table holds both kinds of rows, the edge-count table only the target rows.

        The target rows come in blocks, one for each set of areas that stages have lost (`broken_areas`) and links
        that they have won (`opened_links`), the map's own walks first; within a block each movement class's rows are
        padded to the bucket of the targets. Every table's areas are padded to their bucket; padded entries hold -1, no
        walk. Also returned: the block's first row for each stage, the rows of a block and the first objective row."""
        g = batch.geometry
        unknown = [t for t in self.targets if t not in g.index]
        if unknown:
            raise SimCoreError(f"policy targets {unknown} are not areas of the map")
        sim = batch.sim_map
        if len(g.ids) > np.iinfo(np.int16).max:
            raise SimCoreError(f"{len(g.ids)} areas: a walk can have more edges than its two bytes hold")
        stages = len(sim.stages)
        classes = self._movement_classes()

        def pad(table: np.ndarray[Any, Any], axes: tuple[int, ...] = (0, 1)) -> np.ndarray[Any, Any]:
            return table if batch.bucket is None else batch.padded(table, -1, axes)

        # A stock bot on a surface outside the nav, or on its way to one, walks as from and to the nav area there.
        everywhere = np.arange(len(g.ids))
        under = {m: botpath.nav_areas_under(sim) if m == "stock_bot" else everywhere for m in classes}

        def block(stage: int | None) -> list[np.ndarray[Any, Any]]:
            parts = []
            for m in classes:
                goals = self._human_targets if self._by_class and m == "human" else self.targets
                if goals:
                    goals = [int(g.ids[under[m][g.index[t]]]) for t in goals]
                    walks = sim.next_hops(goals, m) if stage is None else sim.stage_next_hops(goals, stage, m)
                    parts.append((walks[0][:, under[m]], walks[1][:, under[m]]))
                else:
                    parts.append((np.full((1, len(g.ids)), -1, np.int32),) * 2)
            # Two bytes hold the edges of any walk, which passes each area once.
            return [
                np.concatenate([pad(p[0]) for p in parts]),
                np.concatenate([pad(p[1]) for p in parts]).astype(np.int16),
            ]

        blocks = [block(None)]
        changes: list[tuple[frozenset[int], frozenset[tuple[int, int]]]] = [(frozenset(), frozenset())]
        stage_block = np.zeros(max(1, stages), dtype=np.int32)
        for stage in range(stages):
            change = frozenset(sim.stages[stage].broken_areas), sim.stages[stage].opened_links
            if change not in changes:
                changes.append(change)
                blocks.append(block(stage))
            stage_block[stage] = changes.index(change)
        none = np.full((1, len(g.ids)), -1, dtype=np.int32)
        objective: list[tuple[np.ndarray[Any, Any], ...]] = []
        for stage in range(max(1, stages)):
            for m in classes:
                walks = sim.objective_walks(stage, m) if stage < stages else None
                objective.append((none[0],) * 3 if walks is None else tuple(w[under[m]] for w in walks))
        rows = blocks[0][0].shape[0]
        toward = [pad(np.stack([w[k] for w in objective]).astype(np.int32), (1,)) for k in range(3)]
        first = np.concatenate([*(b[0] for b in blocks), toward[0]])
        hops = np.concatenate([b[1] for b in blocks])
        start = rows * len(blocks)
        stage_rows = (stage_block * rows).astype(np.int32)
        return first, hops, toward[1], toward[2], stage_rows, np.int32(rows), np.int32(start)

    def setup(self, batch: JaxBatch) -> State:  # noqa: PLR0915
        g = batch.geometry
        rounds = batch.alive.shape[0]
        self._players = {team: np.flatnonzero(batch.team == team).astype(np.int32) for team in self.teams}
        self._loadout = self._observed_loadout(batch)
        # The walks are split by movement class only when a stock-bot team plays edges stock bots do not use.
        stock_teams = [team for team, movement in self.movements.items() if movement == "stock_bot"]
        self._stock_teams = tuple(stock_teams)
        if stock_teams:
            # The distance to its goal beyond which each agent sprints (`TeamOrders.hurry_over`).
            batch.state["hurry_over"] = np.full(batch.alive.shape, np.inf, np.float32)
            # The game killed this bot for its idle time and brings it back: 1 until it is dead, 2 then, and the rules
            # respawn it in the next tick, after all hooks saw its death.
            batch.state["instant_spawn"] = np.zeros(batch.alive.shape, np.int8)
            # The way each stock bot goes: the edges at its start, last one first, its areas, and when it asks for
            # another one (`mapgen.sim.botpath`).
            shape = batch.alive.shape
            batch.state["path_edges"] = np.full((*shape, botpath.ROUNDS), -1, np.int32)
            batch.state["path_areas"] = np.full((*shape, botpath.ROUNDS + botpath.AFTER), -1, np.int32)
            batch.state["path_due"] = np.zeros(shape, np.float32)
            # A flash stops a stock bot, but does not dim its sight or its aim.
            batch.state["sees_in_flash"] = np.broadcast_to(np.isin(batch.team, stock_teams), batch.alive.shape).copy()
        closed = room(batch.hull_field, "closed", sum(not e.stock_bots for e in batch.sim_map.edges))
        self._by_class = bool(stock_teams and self.targets and closed)
        targets = batch.size(len(self.targets) or 1)
        if self._by_class:
            # Each target's row in the walks of each movement class, -1 for none. The stock bots' rows start after
            # the padded rows of the others.
            rows = np.full((2, len(self.targets)), -1, np.int32)
            human = np.isin(self.targets, self._human_targets)
            rows[0, human] = np.arange(human.sum())
            rows[1] = batch.size(len(self._human_targets) or 1) + np.arange(len(self.targets))
            self._class_rows = jnp.asarray(batch.padded(rows, -1, (1,)))
            self._class_index = jnp.asarray(np.isin(batch.team, stock_teams).astype(np.int32))
        first, hops, objective_hops, ends, stage_rows, block_rows, objective_row = shared_table(
            batch.sim_map,
            ("walks", self.targets, self._human_targets, self._by_class, targets, batch.size(len(g.ids))),
            lambda: self._padded_walks(batch),
        )
        batch.use_walks(first)
        self._hops = hops
        # How long each walk to a target is, which only the stock bots ask for.
        self._walk_units: Any = (
            shared_table(
                batch.sim_map,
                ("walk_units", self.targets, self._human_targets, self._by_class, targets, batch.size(len(g.ids))),
                lambda: walk_units(np.asarray(first)[: hops.shape[0]], counted_in(batch.sim_map)[g.target], g.distance),
            )
            if stock_teams
            else None
        )
        self._paths: Any = (
            shared_table(
                batch.sim_map,
                ("bot_paths", batch.size(len(g.ids)), batch.size(max(1, len(g.seconds)))),
                lambda: botpath.path_tables(batch.sim_map, batch.padded),
            )
            if stock_teams
            else None
        )
        self._objective_hops = objective_hops
        self._objective_ends = ends
        self._stage_rows = stage_rows
        self._block_rows = block_rows
        self._objective_row = objective_row
        # Padded targets have the largest id, which keeps the ids sorted and matches no area.
        ids = np.array(self.targets or (-1,), dtype=np.int32)
        self._target_ids = jnp.asarray(batch.padded(ids, np.iinfo(np.int32).max, (0,)))
        index = np.array([g.index[t] for t in self.targets] or [0], dtype=np.int32)
        under = botpath.nav_areas_under(batch.sim_map) if self._by_class else np.arange(len(g.ids))
        if self._by_class:
            # Where the walk of each movement class to each target ends.
            index = np.stack([index, under[index].astype(np.int32)])
        self._target_index = jnp.asarray(batch.padded(index, 0, (index.ndim - 1,)))
        self._ids = jnp.asarray(batch.padded(g.ids.astype(np.int32), -1, (0,)))
        # The id of the area that the stock bots count each area as.
        self._nav_ids = jnp.asarray(batch.padded(g.ids[under].astype(np.int32), -1, (0,)))
        self._low_light = batch.low_light
        self._light = jnp.asarray(batch.padded(np.array([a.light for a in self.sim_map.areas], np.float32), 0.0, (0,)))
        if batch.bucket is not None:
            self._team_inputs = {
                team: (tuple(_padded_bound(batch, arg) for arg in self._fns[team][1]), params)
                for team, (_, params) in self._team_inputs.items()
            }
        self._has_objective = jnp.asarray([st.objective is not None for st in self.sim_map.stages] or [False])
        self._every = max(1, round(DECISION_STEP / TICK))
        order = np.concatenate([np.zeros(0, np.int32), *self._players.values()])
        slot = np.full(batch.alive.shape[1], len(order), dtype=np.int32)
        slot[order] = np.arange(len(order), dtype=np.int32)
        self._slot = jnp.asarray(slot)
        self._in_team = jnp.asarray(slot < len(order))
        self._tree: dict[int, Any] = {}
        # The respawn counts at the last decision, so the next one tells each player's policy of its new life.
        own: State = {"lives": np.asarray(batch.state["respawns"]).copy()}
        for team, players in self._players.items():
            # The stock bots keep what they know of every agent.
            sizes = (len(players), batch.alive.shape[1]) if team in stock_teams else (len(players),)
            leaves, self._tree[team] = jax.tree_util.tree_flatten(self.teams[team].init(*sizes))
            for k, leaf in enumerate(leaves):
                value = np.asarray(leaf)
                own[f"state.{team}.{k}"] = np.broadcast_to(value, (rounds, *value.shape)).copy()
            p = len(players)
            own[f"move_area.{team}"] = np.full((rounds, p), -1, dtype=np.int32)
            own[f"{IGNORED_GOALS}.{team}"] = np.zeros(rounds, dtype=np.int32)
            own[f"stance.{team}"] = np.zeros((rounds, p), dtype=np.int32)
            own[f"aim_agent.{team}"] = np.full((rounds, p), -1, dtype=np.int32)
            own[f"fire.{team}"] = np.zeros((rounds, p), dtype=bool)
            own[f"reload.{team}"] = np.zeros((rounds, p), dtype=bool)
            own[f"aim_group.{team}"] = np.full((rounds, p), -1, dtype=np.int32)
            if team in stock_teams:
                own[f"aim_error.{team}"] = np.zeros((rounds, p, 2), dtype=np.float32)
                own[f"aim_path.{team}"] = np.zeros((rounds, p, HEAD_TICKS, 2), dtype=np.float32)
                own[f"turn_rate.{team}"] = np.zeros((rounds, p), dtype=np.float32)
                own[f"hip.{team}"] = np.zeros((rounds, p), dtype=bool)
                own[f"look.{team}"] = np.zeros((rounds, p, 4), dtype=np.float32)
                own[f"suppress_at.{team}"] = np.full((rounds, p, 3), np.nan, dtype=np.float32)
                own[f"throw_at.{team}"] = np.full((rounds, p, 4), np.nan, dtype=np.float32)
            own.update({f"{name}.{team}": np.full((rounds, p), -1, dtype=np.int32) for name in _THROW_FIELDS})
            own[f"event_kind.{team}"] = np.full((rounds, p, EVENT_HISTORY), -1, dtype=np.int32)
            own[f"event_time.{team}"] = np.zeros((rounds, p, EVENT_HISTORY), dtype=np.float32)
            own[f"event_position.{team}"] = np.full((rounds, p, EVENT_HISTORY, 3), np.nan, dtype=np.float32)
            own[f"event_source.{team}"] = np.full((rounds, p, EVENT_HISTORY), -1, dtype=np.int32)
        # No gun reloads by itself: scripted teams order their reloads and read the size of a magazine for it.
        self._reloads_on_order = any(isinstance(h, JaxEngagement) and h.guns is not None for h in batch.hooks)
        self._publish_requests(batch, rounds)
        if self._stock_teams:
            batch.state["throw_request_at"] = np.full((*batch.alive.shape, 4), np.nan, dtype=np.float32)
        if self.fire_perception and self.position_noise is not None:
            # Nobody has heard fire yet (`_heard_points`).
            batch.state["view_heard_point"] = np.zeros((*batch.alive.shape, 3), np.float32)
            batch.state["view_heard_tick"] = np.full(batch.alive.shape, -1, np.int32)
        self._setup_lights(batch, rounds)
        return {
            **own,
            **self._fire_state(rounds, batch.alive.shape[1]),
            **self._mates_state(batch, rounds),
            **self._area_fire_state(batch, rounds),
            **self._stock_facts_state(batch, rounds),
        }

    def _gun_facts(self, weapons: Sequence[str | None]) -> None:
        """How far a stock bot hears a shot of each weapon, from where it fires each one from the hip at the place of a
        lost enemy (NaN for a weapon it does not use that way), and the ranges by which and how it attacks with each."""
        self._gun_range, self._gun_suppresses, self._gun_attacks, self._gun_moves = once(
            weapons, "stock facts", lambda: self._weapon_facts(weapons)
        )

    @staticmethod
    def _weapon_facts(weapons: Sequence[str | None]) -> tuple[Any, Any, Any, Any]:
        table = weapon_stats.load()["weapons"]
        classes = [table.get(w or "", {}).get("class") or "" for w in weapons]
        other = fireperception.BOT_SHOT_RADIUS["rifle_automatic_fire"]
        reach = jnp.asarray([fireperception.BOT_SHOT_RADIUS.get(c, other) for c in classes], jnp.float32)
        suppresses = jnp.asarray([fireperception.BOT_SUPPRESSES.get(c, np.nan) for c in classes], jnp.float32)
        ranges = fireperception.BOT_ATTACK_RANGES
        # "none" is the row of an empty hand, which fires nothing.
        unknown = sorted({w for w, c in zip(weapons, classes, strict=True) if w and w != "none" and c not in ranges})
        if unknown:
            raise ValueError(f"the game's bots have no attack ranges for {unknown}: their class is not known")
        # A bot does not attack with a launcher or a knife this way.
        moves = fireperception.BOT_ATTACK_MOVES
        moving = jnp.asarray([moves.get(c, moves["rifle_controlled_fire"]) for c in classes], jnp.float32)
        attacks = jnp.asarray([ranges[c or "rifle_controlled_fire"] for c in classes], jnp.float32)
        return reach, suppresses, attacks, moving

    def refill(self, weapons: Sequence[str]) -> None:
        """The guns of the catalogue changed (`JaxEngagement.refill`)."""
        if self._stock_teams:
            self._gun_facts(weapons)

    def _stock_facts_state(self, batch: JaxBatch, rounds: int) -> State:
        """No shot yet of any agent, and the loudness of each gun of the catalogue to a stock bot; none without stock
        bots."""
        if not self._stock_teams:
            return {}
        agents = batch.alive.shape[1]
        engagement = next((h for h in batch.hooks if isinstance(h, JaxEngagement)), None)
        weapons = engagement.gun_names if engagement is not None else ()
        light = np.array([np.mean(a.corner_light) for a in self.sim_map.areas], np.float32)
        self._nav_light = jnp.asarray(batch.padded(light, 1.0, (0,)))
        corners = np.array([a.corners for a in self.sim_map.areas], np.float32).reshape(-1, 4, 3)[:, :, :2]
        shade = np.array([a.corner_light for a in self.sim_map.areas], np.float32).reshape(-1, 4)
        self._shade = jnp.asarray(batch.padded(shade, 1.0, (0,)))
        self._shade_low = jnp.asarray(batch.padded(corners.min(axis=1), 0.0, (0,)))
        self._shade_high = jnp.asarray(batch.padded(corners.max(axis=1), 1.0, (0,)))
        self._low = jnp.asarray(batch.padded(crouch_only(self.sim_map), False, (0,)))
        self._gun_facts(weapons or [None] * agents)
        # A stock bot asks for the line to an enemy it does not look at.
        batch.state["clear_sight"] = np.zeros((rounds, agents, agents), dtype=bool)
        # `JaxEngagement` writes it, for a bot that names the place of its killer.
        batch.state["killed_by"] = np.full((rounds, agents), -1, dtype=np.int32)
        self._home = spawn_zone_table(batch)
        return {
            f"{_STOCK}shot_time": np.full((rounds, agents), -np.inf, dtype=np.float32),
            f"{_STOCK}shot_target": np.full((rounds, agents), -1, dtype=np.int32),
            f"{_STOCK}view": np.zeros((rounds, agents), dtype=np.float32),
            f"{_STOCK}body": np.zeros((rounds, agents), dtype=np.float32),
            f"{_STOCK}stood": np.full((rounds, agents, 3), np.inf, dtype=np.float32),
            f"{_STOCK}sprints": np.zeros((rounds, agents), dtype=bool),
        }

    def _stock_bodies(self, core: State, own: State, sight: Any) -> State:
        """The way every agent looks and the way its body faces, radians, and who sprints, under their
        `own` names. An agent with no view of its own looks at the nearest enemy it sees, else the way it last moved."""
        at, last = core["positions"], own[f"{_STOCK}stood"]
        first = jnp.isinf(last[:, 0])
        came = jnp.where(first[:, None], at, last)
        view = driven_yaw(jnp, core.get("view"), stand_in_yaw(jnp, own[f"{_STOCK}view"], came, at, sight))
        # On its first tick an agent's body faces the way it looks.
        speed = jnp.where(first, jnp.inf, jnp.linalg.norm((at - came)[:, :2], axis=1) / TICK)
        body = body_behind(jnp, own[f"{_STOCK}body"], view, speed)
        sprints = ~first & (speed > SPRINT_ABOVE)
        return {f"{_STOCK}view": view, f"{_STOCK}body": body, f"{_STOCK}stood": at, f"{_STOCK}sprints": sprints}

    def _stock_shots(self, core: State, own: State, tick: Any) -> State:
        """Every agent's last shot after the engagement's shots of the last tick, under their `own` names."""
        fired = core["fired_at"] >= 0
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        return {
            f"{_STOCK}shot_time": jnp.where(fired, now, own[f"{_STOCK}shot_time"]),
            f"{_STOCK}shot_target": jnp.where(fired, core["fired_at"], own[f"{_STOCK}shot_target"]),
        }

    def _path_left(self, core: State) -> Any:
        """The units of walk from each agent's area to the end of its walk, NaN without a walk to a target."""
        walk = core["walk"]
        known = (walk >= 0) & (walk < self._objective_row)
        units = self._walk_units[jnp.where(known, walk, 0), core["area_index"]]
        return jnp.where(known, units.astype(jnp.float32), jnp.nan)

    @staticmethod
    def _leaps(batch: JaxBatch, core: State) -> Any:
        """Whether each agent's walk leaves the area it is in with a jump."""
        walk = core["walk"]
        edge = batch.walk_edge(core, jnp.arange(walk.shape[0]), core["area_index"])
        return (walk >= 0) & (edge >= 0) & batch._jump[jnp.maximum(edge, 0)]

    def _stock_facts(  # noqa: PLR0917 - the pieces of one tick
        self, batch: JaxBatch, core: State, own: State, mates: Any, team: int, tick: Any
    ) -> StockFacts | None:
        """What the engine tells the bots of `team`; None for a team of ours."""
        if team not in self._stock_teams:
            return None
        players = jnp.asarray(self._players[team])
        never = jnp.full(core["alive"].shape[0], -1, jnp.int32)
        here = self._nav_ids[core["area_index"]]
        return StockFacts(
            agent_alive=core["alive"],
            agent_spawns=core["respawns"],
            agent_sprints=own[f"{_STOCK}sprints"],
            agent_home=in_own_spawn_zone(*self._home, core),
            killed_by=core["killed_by"][players],
            walls=batch._solid_grid,
            agent_eyes=batch._eyes(core),
            agent_area=here,
            health=core["health"][players],
            shot_time=own[f"{_STOCK}shot_time"],
            shot_target=own[f"{_STOCK}shot_target"],
            gun_range=self._gun_range[core["gun_row"]] if "gun_row" in core else self._gun_range,
            gun_silenced=core.get("shot_silenced", jnp.zeros(core["alive"].shape[0], jnp.bool_)),
            agent_ahead=batch.ahead(core)[players],
            agent_open=core["clear_sight"][players],
            sees_teammate=mates[players][:, players],
            agent_light=self._nav_light[core["area_index"]],
            agent_shade=silhouettes.light_at(
                self._shade[core["area_index"]],
                self._shade_low[core["area_index"]],
                self._shade_high[core["area_index"]],
                core["positions"],
            ),
            agent_stance=jnp.where(
                core.get("prone", False),
                STANCES.index("prone"),
                core.get("crouched", False) | self._low[core["area_index"]],
            ).astype(jnp.int32),
            agent_body=own[f"{_STOCK}body"],
            lit_time=core.get("light_noticed_tick", never)[players] * jnp.float32(TICK),
            lit_user=core.get("light_noticed_user", never)[players],
            flashed=core["flashed_until"][players] > tick if "flashed_until" in core else None,
            halt=jnp.where(core.get("motor_driven", False), -1, here)[players],
            kit_class=core.get("kit_class", never)[players],
            path_left=self._path_left(core)[players],
            leaps=self._leaps(batch, core)[players],
            gun_suppresses=self._gun_suppresses[core["gun_row"]] if "gun_row" in core else self._gun_suppresses,
            gun_attacks=self._gun_attacks[core["gun_row"]] if "gun_row" in core else self._gun_attacks,
            gun_moves=self._gun_moves[core["gun_row"]] if "gun_row" in core else self._gun_moves,
            view=core["view"][players] if "view" in core else None,
            view_walled=self._view_walled(batch, core, players),
            aim_punch=core["aim_punch"][players] if "aim_punch" in core else None,
            view_climb=core["view_climb"][players] if "view_climb" in core else None,
            round_key=core["sight_key"],
            **self._dangers(core, players),
        )

    @staticmethod
    def _view_walled(batch: JaxBatch, core: State, players: Any) -> Any:
        """`StockFacts.view_walled` of the `players`; None without a view or without walls."""
        if "view" not in core or batch._sight_grid is None:
            return None
        return _facade_attr("walled_ahead", walled_ahead)(
            batch._sight_grid, batch._eyes(core)[players], core["view"][players], VIEW_AHEAD
        )

    @staticmethod
    def _dangers(core: State, players: Any) -> dict[str, Any]:
        """`StockFacts.danger_seen` and `danger_away`: what lies on the ground near each of the `players`."""
        if "danger_at" not in core:
            shape = (players.shape[0], DANGERS * core["alive"].shape[0])
            return {"danger_seen": jnp.zeros(shape, jnp.bool_), "danger_away": jnp.full(shape, jnp.inf, jnp.float32)}
        line = core["danger_at"][None] - core["positions"][players][:, None]
        yaw = jnp.degrees(jnp.arctan2(line[..., 1], line[..., 0]))
        off = jnp.abs((yaw - core["view"][players, :1] + 180.0) % 360.0 - 180.0)
        lies = ~jnp.isnan(core["danger_at"][:, 0])
        away = jnp.linalg.norm(line, axis=-1) / jnp.maximum(core["danger_radius"], 1.0)
        return {
            "danger_seen": lies & core["danger_open"][players] & (off <= core["view_cone"][players, None] / 2.0),
            "danger_away": jnp.where(lies, away, jnp.inf),
        }

    def _area_fire_state(self, batch: JaxBatch, rounds: int) -> State:
        """Each team's empty recent fire per area; none with the summary off."""
        if not self.recent_fire:
            return {}
        # An attribute, so it is an input of the program: maps with as many areas share one program.
        # Beside a larger map the areas that this one lacks are nowhere, so nothing is ever heard in them.
        areas = len(batch.geometry.ids)
        rows = room(batch.hull_field, "areas", areas)
        centers = np.pad(np.asarray(batch.geometry.centers), [(0, rows - areas), (0, 0)], constant_values=np.inf)
        self._area_centers = jnp.asarray(centers, jnp.float32)
        empty = np.asarray(fireperception.empty_area_fire(rows))
        kinds = [_AREA_FIRE, _AREA_PASS] + ([_AREA_STEP] if self.footsteps else [])
        names = [f"{kind}{team}" for kind in kinds for team in self._players]
        heard = {name: np.broadcast_to(empty, (rounds, *empty.shape)).copy() for name in names}
        if self.footsteps:
            blank = np.zeros((rounds, rows), np.int8)
            heard |= {f"{_AREA_SOUND}{team}": blank.copy() for team in self._players}
        return heard | {
            f"{name}.{team}": np.zeros((rounds, *np.shape(value)), np.float32)
            for team in self._players
            for name, value in self._loudest_areas({n: v[0] for n, v in heard.items()}, team).items()
        }

    def _loudest_areas(self, heard: Mapping[str, Any], team: int) -> State:
        """The loudest of the areas in which `team` heard something (one round of `mapgen.sim.soundreport.loudest`). The
        host reads these few numbers every tick, and not every area of the map."""
        from mapgen.sim import soundreport  # noqa: PLC0415 - it imports this module

        last = heard.get(f"{_AREA_SOUND}{team}")
        sounds = soundreport.loudest(
            soundreport.all_kinds(heard, team)[None], self._area_centers, None if last is None else last[None]
        )
        return {name: value[0] for name, value in zip(soundreport.LOUDEST, sounds, strict=True)}

    def _mates_state(self, batch: JaxBatch, rounds: int) -> State:
        """Each team's empty buffers of seen teammate hits; none where teammates under fire are not observed."""
        # Teammates under fire are observed only where the engagement model has suppression.
        self._mates_under_fire = any(isinstance(h, JaxEngagement) and h.suppression for h in batch.hooks)
        own: State = {}
        if self._mates_under_fire:
            for team, players in self._players.items():
                empty = np.asarray(fireperception.empty_teammate_hits(len(players)))
                own[f"{_MATES}hit_time.{team}"] = np.broadcast_to(empty, (rounds, *empty.shape)).copy()
        return own

    @staticmethod
    def _observed_loadout(batch: JaxBatch) -> LoadoutArrays | None:
        """Every agent's kit as it observes it; None when no agent has a known kit."""
        views = [spec.loadout for spec in batch.agents]
        if all(v is None for v in views):
            return None
        return LoadoutArrays(*(jnp.asarray(f) for f in device_loadout(loadout_arrays(views))))

    @staticmethod
    def _publish_requests(batch: JaxBatch, rounds: int) -> None:
        """Add to the core state what the hooks after this one read: the requests made at the last decision
        step, per agent."""
        agents = batch.alive.shape[1]
        batch.state["reload_request"] = np.zeros((rounds, agents), dtype=bool)
        batch.state["throw_request_kind"] = np.full((rounds, agents), -1, dtype=np.int32)
        batch.state["throw_request_area"] = np.full((rounds, agents), -1, dtype=np.int32)
        batch.state["switch_to"] = np.full((rounds, agents), -1, dtype=np.int32)
        if any(isinstance(h, JaxEngagement) and h._bullets is not None for h in batch.hooks):
            # The hit group each learned agent aims at, -1 for a scripted one (the engagement keeps its own).
            batch.state["aim_request"] = np.full((rounds, agents), -1, dtype=np.int32)

    def _events(self, core: State, own: State, tick: Any, team: int) -> State:
        """The team's event histories with this tick's events pushed on the front, as the one-round
        observation lists them: a counterattack, to every player alive while the round is played."""
        players = jnp.asarray(self._players[team])
        history = {
            name: own[f"{name}.{team}"] for name in ("event_kind", "event_time", "event_position", "event_source")
        }
        seen = core["counterattack"] & ~core["round_over"] & core["alive"][players]
        count = len(self._players[team])
        new = {
            "event_kind": jnp.full(count, EVENT_KINDS.index("counterattack"), jnp.int32),
            "event_time": jnp.full(count, jnp.asarray(tick, jnp.float32) * jnp.float32(TICK), jnp.float32),
            "event_position": jnp.full((count, 3), jnp.nan, jnp.float32),
            "event_source": jnp.full(count, -1, jnp.int32),
        }
        pushed = {name: jnp.concatenate([new[name][:, None], history[name][:, :-1]], axis=1) for name in history}
        return {
            name: jnp.where(seen.reshape(-1, *([1] * (history[name].ndim - 1))), pushed[name], history[name])
            for name in history
        }

    def _noisy_enemies(
        self,
        core: State,
        sight: Any,
        players: Any,
        squared: Any,
        key: Any,
        *,
        tick: Any,
        smoke_radius: float | None = None,
        smoke_life: int = DEFAULT_SMOKE_LIFE_TICKS,
    ) -> tuple[Any, Any]:
        """The team's positions of the agents it sees, with the error of `position_noise`, and the squared
        distance from each player to each agent as those positions give it. What hides an agent altogether is
        decided in the batch's sight (`JaxBatch._viewers`), before this. The error of an agent grows with
        its distance from the nearest player of the team that sees it; an agent no player sees, and the
        team's own players, keep their true positions (nothing reads an unseen position)."""
        noise = self.position_noise
        assert noise is not None
        positions = core["positions"]
        seen_by = sight[players]
        away = jnp.where(seen_by, jnp.sqrt(squared[players]), jnp.inf).min(axis=0)
        # The error is that of the player whose place for the agent is the best: with one habit, the nearest one's.
        off = (noise.near + noise.per_range * jnp.sqrt(squared[players])) * _per_viewer(core, "place_error", players)
        sd = jnp.where(jnp.isfinite(away), jnp.where(seen_by, off, jnp.inf).min(axis=0), 0.0)
        if noise.concealment is not None:
            depth = self._concealment_depth(core, players, smoke_radius, tick, smoke_life)
            nearest = jnp.argmin(jnp.where(seen_by, squared[players], jnp.inf), axis=0)
            sd = sd + noise.concealment.per_depth * depth[nearest, jnp.arange(depth.shape[1])]
        dark = self._low_light
        if dark is not None:
            light = self._light[core["area_index"]]
            if self._lights:
                light = light + dark.full_light * core["beam_light"][players]
            if noise.glare is not None and noise.glare.lit:
                # A lit flashlight shows its bearer.
                lit = jnp.zeros(light.shape, jnp.bool_).at[jnp.asarray(noise.glare.lit)].set(True)
                light = glare_module.lit_light(noise.glare, light, lit, dark.full_light, jnp)
            shows = core["light_shows"][players] if self._lights else jnp.zeros(seen_by.shape, jnp.bool_)
            goggles = core["night_vision_order"] & core["night_vision_gear"]
            share = weaponlights.dark_share(light, dark.full_light, shows, goggles[players])
            # The team places a target as well as the player that sees it best in the dark.
            strength = core["low_light_strength"] * dark.per_dark
            share = share * _per_viewer(core, "poor_light", players)
            sd = sd + jnp.where(jnp.isfinite(away), strength * jnp.where(seen_by, share, jnp.inf).min(axis=0), 0.0)
        noisy = positions + sd[:, None] * jax.random.normal(key, positions.shape, jnp.float32)
        mine = jnp.zeros(positions.shape[0], jnp.bool_).at[players].set(True)
        shown = jnp.where(mine[:, None], positions, noisy)
        delta = shown[None, :, :] - positions[players][:, None, :]
        return shown, jnp.where(seen_by, (delta * delta).sum(axis=-1), squared[players])

    def _concealment_depth(
        self, core: State, players: Any, smoke_radius: float | None, tick: Any, smoke_life: int
    ) -> Any:
        """P x A: the depth of cover (`mapgen.sim.concealment`) from each player's eye to each agent's body, the
        smoke clouds still up plus the foliage, less for an agent that is moving."""
        noise = self.position_noise
        assert noise is not None
        assert noise.concealment is not None
        cover = noise.concealment
        eye = jnp.array([0.0, 0.0, EYE_HEIGHT], jnp.float32)
        volumes = cover_volumes(
            jnp,
            cover.foliage,
            smoke_center=core.get("smoke_center"),
            smoke_until=core.get("smoke_until"),
            smoke_radius=smoke_radius,
            smoke_life=smoke_life,
            smoke_density=cover.smoke_density,
            dust=core.get("dust"),
            tick=tick,
        )
        depth = depth_through(jnp, core["positions"][players] + eye, core["positions"] + eye, **volumes)
        still = core["holding"]
        return depth * jnp.where(still, 1.0, cover.moving_scale)[None, :]

    def observations(
        self,
        core: State,
        sight: Any,
        tick: Any,
        team: int,
        squared: Any,
        *,
        events: State | None = None,
        fire: State | None = None,
        mates: State | None = None,
        key: Any = None,
        smoke_radius: float | None = None,
        smoke_life: int = DEFAULT_SMOKE_LIFE_TICKS,
        lives: Any = None,
    ) -> TeamObservations:
        """What one team's players observe in one round; `squared` is `agent_squared_distances` of the
        positions. `lives` (A) is the respawn counts at the last decision. `mates` holds the teammate sight
        (A x A) and the team's seen hits, when observed."""
        players = jnp.asarray(self._players[team])
        positions, squared_seen = core["positions"], squared[players]
        enemies = sight[players]
        if self.position_noise is not None and key is not None:
            positions, squared_seen = self._noisy_enemies(
                core, sight, players, squared, key, tick=tick, smoke_radius=smoke_radius, smoke_life=smoke_life
            )
        stage = core["stage"]
        events = events or {}
        under_fire: dict[str, Any] = {}
        if mates is not None:
            sees = mates["sight"][players][:, players]
            level = core["suppression"][players]
            under_fire = {
                "teammate_suppression": jnp.where(sees, level[None, :], jnp.nan),
                "teammate_hit_time": mates[f"{_MATES}hit_time.{team}"],
            }
        return TeamObservations(
            time=jnp.asarray(tick, jnp.float32) * jnp.float32(TICK),
            players=players,
            active=~core["round_over"],
            alive=core["alive"][players],
            health=health_bit(jnp, core["health"][players], core["alive"][players]),
            positions=positions,
            nav_area=(self._nav_ids if team in self._stock_teams else self._ids)[core["area_index"][players]],
            enemies=enemies,
            squared_distance=squared_seen,
            objective_index=jnp.where(self._has_objective[stage], stage, -1).astype(jnp.int32),
            counterattack=core["counterattack"],
            ammo_estimate=core["ammo_estimate"][players],
            magazines=core["magazines"][players],
            # A bot that respawns in this tick knows its new gun only from the next one on.
            magazine_size=jnp.where(core["respawned"], 0, core["magazine_size"])[players]
            if self._reloads_on_order
            else None,
            reloading=core["reloading"][players] if self._reloads_on_order else None,
            racking=core["racking"][players],
            best_gun=core["best_gun"][players] if "best_gun" in core else None,
            swing_reach=core["swing_reach"][players] if "best_gun" in core else None,
            agent_area=self._ids[core["area_index"]] if "best_gun" in core else None,
            suppression=core["suppression"][players] if "suppression" in core else None,
            event_kind=events.get("event_kind"),
            event_time=events.get("event_time"),
            event_position=events.get("event_position"),
            event_source=events.get("event_source"),
            loadout=None if self._loadout is None else LoadoutArrays(*(f[players] for f in self._loadout)),
            explosives=core["explosive_count"][players] if "explosive_count" in core else None,
            respawned=None if lives is None else (core["respawns"] != lives)[players],
            own_charge=core["charge_lies"][players] if "charge_lies" in core else None,
            own_charge_at=core["charge_point"][players] - jnp.asarray([0.0, 0.0, CHARGE_REST_HEIGHT])
            if "charge_lies" in core
            else None,
            **(fire or {}),
            **under_fire,
        )

    def _walk(self, core: State, move: Any) -> tuple[State, Any]:
        """Send every agent towards its area id in `move`, as `JaxBatch.set_route` does. A bot that a motor moves
        stops where it is told to stay (`_stay`); any other agent walks on with -1. Also returned: whose goal has
        no row in the table, so that it does not go there.

        The walk is a row of the batch's next-hop table, read one edge at a time as the agent moves. The
        search over the targets is unrolled: a loop inside the tick costs the GPU a host round trip a pass."""
        ids = whole(self._target_ids, np.iinfo(np.int32).max)
        searched = jnp.clip(jnp.searchsorted(ids, move, method="scan_unrolled"), 0, len(ids) - 1)
        start = core["area_index"]
        found = ids[searched] == move
        row = self._class_rows[self._class_index, searched] if self._by_class else searched
        found &= row >= 0
        row = jnp.maximum(row, 0)
        # The rows of the round's stage: its walks leave out the areas the stage has lost.
        stage = jnp.clip(core["stage"], 0, self._stage_rows.shape[0] - 1)
        row = row + self._stage_rows[stage]
        length = self._hops[row, start].astype(jnp.int32)
        # No walk to the goal: the walk to the area nearest the objective instead.
        classes = 2 if self._by_class else 1
        objective = stage * classes + (self._class_index if self._by_class else 0)
        lost = length < 0
        row = jnp.where(lost, self._objective_row + objective, row)
        length = jnp.where(lost, self._objective_hops[objective, start], length)
        ends = self._target_index[self._class_index, searched] if self._by_class else self._target_index[searched]
        target = jnp.where(lost, self._objective_ends[objective, start], ends)
        live = core["alive"] & ~core["round_over"]
        change = live & (move >= 0) & found & (length >= 0)
        ignored = live & (move >= 0) & ~found & (move != self._stands_in(start))
        # A walk read from another stage's rows is picked again from the agent's area, so a stage that loses
        # an area turns aside an agent already walking towards the same goal.
        walk = core["walk"]
        on_objective = walk >= self._objective_row
        walk_stage = (walk - self._objective_row) // classes
        moved_on = jnp.where(
            on_objective, walk_stage != stage, walk // self._block_rows != self._stage_rows[stage] // self._block_rows
        )
        change &= (target != core["goal"]) | ((walk >= 0) & moved_on)

        def put(name: str, value: Any) -> Any:
            return jnp.where(change, value, core[name])

        count = move.shape[0]
        walked = {
            **core,
            "walk": put("walk", row.astype(jnp.int32)),
            "walk_from": put("walk_from", start),
            "route_length": put("route_length", length),
            "goal": put("goal", target),
            "step_index": put("step_index", jnp.zeros(count, jnp.int32)),
            "progress": put("progress", jnp.zeros(count, jnp.float32)),
        }
        return (self._stay(core, walked, move) if "motor_driven" in core else walked), ignored

    def _stands_in(self, area: Any) -> Any:
        """The id of the area that each agent counts as standing in, from the one under it (`area`)."""
        ids = self._ids[area]
        return jnp.where(self._class_index == 1, self._nav_ids[area], ids) if self._by_class else ids

    def _choose_paths(self, batch: JaxBatch, before: State, core: State, kinds: Any, tick: Any) -> State:
        """`core` with the paths of the stock bots that ask for one now (`mapgen.sim.botpath`): each bot at the start
        of a walk, then again in its time. The bots of a team that wait longest come first, as many in one decision as
        keep up with a team of guards."""
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        walk, every = core["walk"], self._every * TICK
        for team in self._stock_teams:
            p = jnp.asarray(self._players[team])
            count = p.shape[0]
            going = (kinds[p] > 0) & (walk[p] >= 0) & (walk[p] < self._objective_row)
            going &= core["alive"][p] & core["motor_driven"][p] & ~core["round_over"]
            starts = (core["goal"][p] != before["goal"][p]) | (walk[p] != before["walk"][p])
            due = jnp.where(starts | ~going, now, core["path_due"][p])
            keeps = (going & ~starts)[:, None]
            edges = jnp.where(keeps, core["path_edges"][p], -1)
            areas = jnp.where(keeps, core["path_areas"][p], -1)
            most = min(count, math.ceil(count * every / botpath.GUARD_EVERY) + 1)
            late, chosen = jax.lax.top_k(-jnp.where(going & (due <= now), due, jnp.inf), most)
            size = most_rows(self._paths.edges)
            here = core["area_index"][p]
            mates = jnp.zeros(size, jnp.int32).at[here].add(core["alive"][p].astype(jnp.int32))
            paths = jnp.zeros(size + 1, jnp.int32).at[jnp.where(areas >= 0, areas, size).ravel()].add(1)

            def search(  # noqa: PLR0917 - the values of this team
                k: Any, p: Any = p, here: Any = here, mates: Any = mates, paths: Any = paths, areas: Any = areas
            ) -> Any:
                row = jnp.maximum(walk[p[k]], 0)

                def left(area: Any) -> Any:
                    units = self._walk_units[row, area].astype(jnp.float32)
                    return jnp.where(self._hops[row, area] >= 0, units, jnp.inf)

                def others(area: Any) -> Any:
                    return paths[area] - (area[..., None] == areas[k]).any(axis=-1)

                return botpath.first_edges(
                    self._paths,
                    left,
                    lambda area: batch.next_edge(row, area),
                    here[k],
                    kinds[p[k]],
                    p[k] + 1,
                    now,
                    lambda area: mates[area],
                    others,
                )

            found, through = jax.vmap(search)(chosen)
            works = jnp.isfinite(late)
            again = jnp.where(
                (kinds[p] == botpath.DEFAULT) | (kinds[p] == botpath.HELD), botpath.GUARD_EVERY, botpath.PATH_FOR
            )
            edges = edges.at[chosen].set(jnp.where(works[:, None], found, edges[chosen]))
            areas = areas.at[chosen].set(jnp.where(works[:, None], through, areas[chosen]))
            due = due.at[chosen].set(jnp.where(works, now + again[chosen], due[chosen]))
            core = {
                **core,
                "path_edges": core["path_edges"].at[p].set(edges),
                "path_areas": core["path_areas"].at[p].set(areas),
                "path_due": core["path_due"].at[p].set(due),
            }
        return core

    def _count_ignored(self, own: State, ignored: Any) -> State:
        """Each team's count of ignored goals with the bots of `ignored` added."""
        names = {f"{IGNORED_GOALS}.{team}": jnp.asarray(players) for team, players in self._players.items()}
        return {name: own[name] + ignored[players].sum().astype(jnp.int32) for name, players in names.items()}

    def _stay(self, core: State, walked: State, move: Any) -> State:
        """`walked` with the walk of each bot that is told to stay ended where the bot stands: a move to the area it
        stands in, or no move (-1) while on a walk. A bot whose walk goes to the area it stands in keeps it, so it
        ends at the area's centre. A route the host set goes on with -1."""
        here = core["area_index"]
        stays = (move == self._stands_in(here)) & (core["goal"] != here)
        stops = (move < 0) & (core["walk"] >= 0)
        ends = core["motor_driven"] & core["alive"] & ~core["round_over"] & (stays | stops)
        still = {"walk": -1, "walk_from": here, "route_length": 0, "goal": here, "step_index": 0, "progress": 0.0}
        return {**walked, **{name: jnp.where(ends, value, walked[name]) for name, value in still.items()}}

    def _fire_state(self, rounds: int, agents: int) -> State:
        """The empty fire buffers of each team and the stand-in views of every agent; none with fire perception
        off."""
        if not self.fire_perception:
            return {}
        own: State = {
            f"{_FIRE}view_yaw": np.zeros((rounds, agents), dtype=np.float32),
            f"{_FIRE}view_from": np.full((rounds, agents, 3), np.nan, dtype=np.float32),
        }
        for team, players in self._players.items():
            for name, value in fireperception.empty_buffers(len(players))._asdict().items():
                own[f"{_FIRE}{name}.{team}"] = np.broadcast_to(np.asarray(value), (rounds, *value.shape)).copy()
        if self.footsteps:
            own[f"{_STEPS}left"] = np.zeros((rounds, agents), dtype=np.float32)
            own[f"{_STEPS}airborne"] = np.zeros((rounds, agents), dtype=bool)
            own[f"{_STEPS}walked"] = np.zeros((rounds, agents), dtype=bool)
            for name, value in soundevents.STATES.items():
                own[f"{_STEPS}was.{name}"] = np.full((rounds, agents), value, dtype=np.float32)
            for team, players in self._players.items():
                for name, value in stepperception.empty_buffers(len(players), agents)._asdict().items():
                    own[f"{_STEPS}{name}.{team}"] = np.broadcast_to(np.asarray(value), (rounds, *value.shape)).copy()
        return own

    def _hear_steps(self, core: State, own: State, *, walled: Any, hearing: Any, key: Any, now: Any) -> State:
        """Each team's heard steps after this tick, and the pause of every walker, under their `own` names."""
        positions = core["positions"]
        # The first tick has no place before it.
        velocity = jnp.nan_to_num((positions - own[f"{_FIRE}view_from"]) / TICK)
        still = jnp.zeros(positions.shape[0], jnp.bool_)
        climbing = core["climbing"]
        volume = stepperception.step_volume(
            velocity,
            crouched=core.get("crouched", still),
            prone=core.get("prone", still),
            climbing=climbing,
            aims=core["sights"] > 0.0 if "sights" in core else still,
            airborne=core.get("airborne", still),
        )
        walks = core["alive"] & ~core["round_over"]
        made, left = stepperception.steps_made(own[f"{_STEPS}left"], volume, walks)
        airborne = core.get("airborne", still) & walks
        jump = stepperception.jump_volume(own[f"{_STEPS}airborne"], airborne, velocity[:, 2] > 0.0)
        # A step in the same tick drowns the landing. The sounds of a jump have the level of a ladder step.
        jumps = walks & ~made & (jump > 0.0)
        made, volume, quiet = made | jumps, jnp.where(jumps, jump, volume), climbing | jumps
        # Every sound as a share of a step's gain; of two in a tick the louder one is heard.
        volume = volume * jnp.where(quiet, 10.0 ** ((stepperception.LADDER_DB - stepperception.STEP_DB) / 20.0), 1.0)
        event, sound, was = soundevents.made(
            core,
            {name: own[f"{_STEPS}was.{name}"] for name in soundevents.STATES},
            walks & own[f"{_STEPS}walked"],
            dying=own[f"{_STEPS}walked"] & ~core["round_over"],
        )
        volume = jnp.where(made, volume, 0.0)
        sound = jnp.where(event > volume, sound, stepperception.STEP_CLASS)
        volume = jnp.maximum(volume, event)
        made = made | (event > 0.0)
        out: State = {f"{_STEPS}left": left, f"{_STEPS}airborne": airborne, f"{_STEPS}walked": walks}
        out.update({f"{_STEPS}was.{name}": value for name, value in was.items()})
        for team, players in self._players.items():
            p = jnp.asarray(players)
            heard = stepperception.hear_steps(
                stepperception.StepBuffers(
                    *(own[f"{_STEPS}{name}.{team}"] for name in stepperception.StepBuffers._fields)
                ),
                made=made,
                volume=volume,
                sound=sound,
                climbing=still,
                now=now,
                players=p,
                positions=positions,
                alive=walks[p],
                walled=walled[p],
                place_error=_per_viewer(core, "place_error", p),
                key=jax.random.fold_in(key, _STEP_STREAM + team),
                hearing=None if hearing is None else hearing[p],
            )
            out.update({f"{_STEPS}{name}.{team}": value for name, value in heard._asdict().items()})
        return out

    def _heard_points(self, core: State, own: State) -> tuple[Any, Any]:
        """The newest heard shot of every agent as a point (A x 3, at its noisy bearing and distance) and the
        tick it was heard (A); -1 for an agent that heard nothing or is on no team."""
        agents = core["alive"].shape[0]
        point = jnp.zeros((agents, 3), jnp.float32)
        heard_tick = jnp.full(agents, -1, jnp.int32)
        for team, players in self._players.items():
            p = jnp.asarray(players)
            time = own[f"{_FIRE}heard_time.{team}"][:, 0]
            yaw = jnp.radians(own[f"{_FIRE}heard_yaw.{team}"][:, 0])
            reach = own[f"{_FIRE}heard_distance.{team}"][:, 0, None]
            toward = jnp.stack([jnp.cos(yaw), jnp.sin(yaw), jnp.zeros_like(yaw)], axis=-1)
            point = point.at[p].set(jnp.nan_to_num(core["positions"][p] + reach * toward))
            heard_tick = heard_tick.at[p].set(jnp.where(jnp.isnan(time), -1, jnp.round(time / TICK)).astype(jnp.int32))
        return point, heard_tick

    def _perceive_fire(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> State:
        """Each team's fire buffers after this tick's shots, and the views, under their `own` names."""
        positions = core["positions"]
        if self.position_noise is not None and "view_memory_tick" in core:
            # The view of the explosives hook: toward the nearest seen enemy, else where an enemy was last seen or
            # heard, else the move, at the motor's turn limit.
            heard_point, heard_tick = self._heard_points(core, own)
            point, remembered = remembered_view_point(
                jnp,
                tick,
                VIEW_MEMORY,
                seen_tick=core["view_memory_tick"],
                seen_point=core["view_memory_point"],
                heard_tick=heard_tick,
                heard_point=heard_point,
            )
            yaw = turned_view(
                jnp,
                own[f"{_FIRE}view_yaw"],
                own[f"{_FIRE}view_from"],
                positions,
                sight,
                point=point,
                remembered=remembered,
                max_turn=jnp.radians(turning.turn_limit("stand").yaw) * TICK,
            )
        else:
            yaw = stand_in_yaw(jnp, own[f"{_FIRE}view_yaw"], own[f"{_FIRE}view_from"], positions, sight)
        yaw = driven_yaw(jnp, core.get("view"), yaw)
        fired, line = core["fired_at"] >= 0, core["shot_tracer"]
        aimed = positions[jnp.maximum(core["fired_at"], 0)] - positions
        past = positions + LONGEST_SHOT * aimed / jnp.maximum(jnp.linalg.norm(aimed, axis=-1, keepdims=True), 1.0)
        shots = fireperception.shots_of(fired, positions, core["shot_end"], core["shot_db"], line, past=past)
        ends = core["shot_end"]
        end = fireperception.nearest_area(ends, batch._centers)
        seen_from = batch.point_sight(core, shots.impact, end, tick)
        walled = batch.muffled(core, batch._eyes(core), core["area_index"])
        # Who sees each gun, for the line of a tracer: by the walls that the sight of this tick has read.
        guns_seen = jnp.zeros_like(seen_from)
        if self._tracers:
            guns_seen = batch.through_smoke(core, batch._eyes(core), core["open_line"], tick)
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        hearing = deafness.hearing(jnp, core, tick)
        out: State = {f"{_FIRE}view_yaw": yaw, f"{_FIRE}view_from": positions}
        for team, players in self._players.items():
            p = jnp.asarray(players)
            names = fireperception.FireBuffers._fields
            buffers = fireperception.FireBuffers(*(own[f"{_FIRE}{name}.{team}"] for name in names))
            visible = seen_from[p]
            updated = fireperception.observe_fire(
                buffers,
                shots,
                now=now,
                players=p,
                positions=positions,
                yaw=jnp.degrees(yaw[p]),
                alive=core["alive"][p] & ~core["round_over"],
                impact_visible=visible,
                origin_visible=guns_seen[p],
                walled=walled[p],
                key=jax.random.fold_in(key, _FIRE_STREAM + team),
                noise=self.position_noise,
                hearing=None if hearing is None else hearing[p],
                place_error=jnp.broadcast_to(habits.of(core, "place_error"), core["alive"].shape)[p],
                memory=jnp.broadcast_to(habits.of(core, "fire_memory"), core["alive"].shape)[p],
            )
            out.update({f"{_FIRE}{name}.{team}": value for name, value in updated._asdict().items()})
        if self.footsteps:
            out.update(self._hear_steps(core, own, walled=walled, hearing=hearing, key=key, now=now))
        return out

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:  # noqa: PLR0912, PLR0915
        decide = tick % self._every == 0
        # Fire is perceived every tick, not only at a decision step, so a burst between two decisions counts.
        fire = self._perceive_fire(batch, core, own, sight=sight, key=key, tick=tick) if self.fire_perception else {}
        mates = self._watch_mates(batch, core, own, tick=tick) if self._mates_under_fire else {}
        stock = (
            {**self._stock_shots(core, own, tick), **self._stock_bodies(core, own, sight)} if self._stock_teams else {}
        )
        # The sight is for this tick alone: kept, it would change the shape of the state after the first tick.
        hits = {name: value for name, value in mates.items() if name != "sight"}
        own = {**own, **fire, **hits, **stock}
        if self._lights:
            core = {**core, **self._shine(batch, core, own, sight=sight, tick=tick)}
        goggles = core["night_vision_order"] & core["night_vision_gear"]
        core = {**core, "night_vision_worn": jnp.where(goggles, core["night_vision_worn"] + 1, 0)}
        area_fire = self._summarise_fire(batch, core, own, tick=tick) if self.recent_fire else {}
        new_own = {**own, "lives": core["respawns"]}
        moves: list[Any] = []
        stays: list[Any] = []
        agents = core["alive"].shape[0]
        reloads = jnp.zeros(agents, jnp.bool_)
        throw_kinds = jnp.full(agents, -1, jnp.int32)
        throw_areas = jnp.full(agents, -1, jnp.int32)
        throw_points = jnp.full((agents, 4), jnp.nan, jnp.float32)
        aims = jnp.full(agents, -1, jnp.int32)
        switches = jnp.full(agents, -1, jnp.int32)
        hurries = jnp.full(agents, jnp.inf, jnp.float32)
        route_kinds = jnp.zeros(agents, jnp.int32)
        view_kick = core.get("bot_view_kick")
        view_kicks = jnp.zeros(agents, jnp.float32) if view_kick is None else view_kick
        charge_asks = {name: jnp.zeros(agents, jnp.bool_) for name in _CHARGE_ASKS}
        idles_out = jnp.zeros(agents, jnp.bool_)
        squared = agent_squared_distances(core["positions"])
        seen_mates = (mates["sight"] if mates else batch.teammate_sight(core, tick)) if self._stock_teams else None
        team_keys = jax.random.split(key, len(self.teams))
        for t, team in enumerate(self.teams):
            names = [f"state.{team}.{k}" for k in range(self._tree[team].num_leaves)]
            state = jax.tree_util.tree_unflatten(self._tree[team], [own[n] for n in names])
            events = self._events(core, own, tick, team)
            observed = self.observations(
                core,
                sight,
                tick,
                team,
                squared,
                events=events,
                fire={name: fire[f"{_FIRE}{name}.{team}"] for name in fireperception.FireBuffers._fields}
                if fire
                else None,
                mates=mates or None,
                key=jax.random.fold_in(key, _POSITION_STREAM + team),
                smoke_radius=batch.smoke_radius,
                smoke_life=batch.smoke_life_ticks,
                lives=own["lives"],
            )
            observed = observed._replace(stock=self._stock_facts(batch, core, own, seen_mates, team, tick))
            for name, value in events.items():
                new_own[f"{name}.{team}"] = value
            bound, params = self._team_inputs[team]
            fn = self._fns[team][0]
            orders, state = fn(*bound, observed, state, params, team_keys[t])
            for n, leaf in zip(names, jax.tree_util.tree_leaves(state), strict=True):
                new_own[n] = leaf
            for field in TeamOrders._fields:
                value = getattr(orders, field)
                # A weapon switch or a trigger is a request of one tick: it lives in the core state only.
                if value is not None and field not in _TO_THE_CORE:
                    new_own[f"{field}.{team}"] = value.astype(own[f"{field}.{team}"].dtype)
            players = jnp.asarray(self._players[team])
            if orders.switch_to is not None:
                switches = switches.at[players].set(jnp.where(observed.alive, orders.switch_to, -1).astype(jnp.int32))
            charge_asks = {n: _with_ask(a, players, getattr(orders, n), observed) for n, a in charge_asks.items()}
            idles_out = _with_ask(idles_out, players, orders.suicide, observed)
            hurries = hurries if orders.hurry_over is None else hurries.at[players].set(orders.hurry_over)
            if orders.view_kick is not None:
                view_kicks = view_kicks.at[players].set(orders.view_kick)
            if orders.route_kind is not None:
                route_kinds = route_kinds.at[players].set(orders.route_kind.astype(jnp.int32))
            reload = scripted_reload(observed) if orders.reload is None else orders.reload
            if reload is not None:
                reloads = reloads.at[players].set(reload & observed.alive)
            if orders.throw_kind is not None and orders.throw_area is not None:
                throw_kinds = throw_kinds.at[players].set(orders.throw_kind.astype(jnp.int32))
                throw_areas = throw_areas.at[players].set(orders.throw_area.astype(jnp.int32))
                if orders.throw_at is not None:
                    throw_points = throw_points.at[players].set(orders.throw_at)
            if orders.aim_group is not None:
                aims = aims.at[players].set(orders.aim_group.astype(jnp.int32))
            moves.append(orders.move_area.astype(jnp.int32))
            stays.append((orders.move_area == observed.nav_area) & observed.alive)
        # The teams' orders in agent order, gathered once rather than scattered team by team; an agent of no
        # team keeps walking and keeps its holding flag.
        move = jnp.concatenate([*moves, jnp.full(1, -1, jnp.int32)])[self._slot]
        held = jnp.concatenate([*stays, jnp.zeros(1, jnp.bool_)])[self._slot]
        new_core, ignored = self._walk(core, move)
        if self._stock_teams and "motor_driven" in core:
            new_core = self._choose_paths(batch, core, new_core, route_kinds, tick)
        new_own |= self._count_ignored(own, ignored)
        new_core = {**new_core, "holding": jnp.where(self._in_team, held, core["holding"])}
        new_core = jax.tree_util.tree_map(lambda new, old: jnp.where(decide, new, old), new_core, core)
        # A request is made once, at the decision step, and is gone the next tick.
        new_core = {
            **new_core,
            "reload_request": decide & reloads,
            "throw_request_kind": jnp.where(decide, throw_kinds, -1),
            "throw_request_area": jnp.where(decide, throw_areas, -1),
            **({"throw_request_at": throw_points} if "throw_request_at" in core else {}),
            "switch_to": jnp.where(decide, switches, -1),
            # The hook of the explosives puts it into the state when charges are on.
            **({"detonate_request": decide & charge_asks["detonate"]} if "detonate_request" in core else {}),
            # These two are buttons that a bot holds down until its next decision.
            **{
                f"{name}_request": jnp.where(decide, charge_asks[name], core[f"{name}_request"])
                for name in ("plant", "take_back")
                if f"{name}_request" in core
            },
            **({"bot_view_kick": jnp.where(decide, view_kicks, view_kick)} if view_kick is not None else {}),
            **({"hurry_over": jnp.where(decide, hurries, core["hurry_over"])} if "hurry_over" in core else {}),
        }
        if self._stock_teams:
            kills = decide & idles_out
            new_core["suicide_order"] = core["suicide_order"] | kills
            new_core["instant_spawn"] = jnp.where(kills, 1, core["instant_spawn"]).astype(jnp.int8)
        if "aim_request" in core:
            # An aim stays until the next decision.
            new_core["aim_request"] = jnp.where(decide, aims, core["aim_request"])
        new_own = jax.tree_util.tree_map(lambda new, old: jnp.where(decide, new, old), new_own, own)
        # The way of a head within a step belongs to the step of its decision.
        paths = {name: value for name, value in new_own.items() if name.startswith("aim_path.")}
        new_own |= {name: jnp.where(decide, value, 0.0) for name, value in paths.items()}
        kept = {name: value for name, value in mates.items() if name.startswith(_MATES)}
        if self.fire_perception and self.position_noise is not None:
            # Where each agent last heard fire, for the view of the explosives hook.
            heard_point, heard_tick = self._heard_points(new_core, {**new_own, **fire})
            new_core = {**new_core, "view_heard_point": heard_point, "view_heard_tick": heard_tick}
        return {**new_core, **self._look(fire)}, {**new_own, **fire, **kept, **area_fire, **stock}

    @staticmethod
    def _look(fire: State) -> State:
        """The view yaw that the fire perception gave each agent in this tick, in degrees, for glare."""
        return {"look_yaw": jnp.degrees(fire[f"{_FIRE}view_yaw"]).astype(jnp.float32)} if fire else {}

    def _shine(self, batch: JaxBatch, core: State, own: State, *, sight: Any, tick: Any) -> State:
        """What the weapon lights and lasers that are on do in this tick: the light they throw on each agent for each
        viewer, who sees whose lamp, and which stock bots notice one (`mapgen.sim.weaponlights`)."""
        positions, kind, on = core["positions"], core["siderail_kind"], core["siderail_on"]
        yaw, pitch = jnp.degrees(own[f"{_FIRE}view_yaw"]), jnp.zeros(on.shape, jnp.float32)
        if "view" in core:
            known = jnp.isfinite(core["view"]).all(axis=-1)
            yaw = jnp.where(known, core["view"][:, 0], yaw)
            pitch = jnp.where(known, core["view"][:, 1], pitch)
        eyes = jnp.concatenate([positions[:, :2], core["eye_z"][:, None] + EYE_HEIGHT], axis=-1)
        out: State = {
            "beam_light": weaponlights.beam_light(
                eyes, yaw, pitch, sight=core["open_line"], lit=on & (kind == weaponlights.FLASHLIGHT)
            ),
            "light_shows": core["open_line"] & weaponlights.shows_to(eyes, yaw, pitch, kind, on),
        }
        centers, area = batch._centers, core["area_index"]
        spot = weaponlights.spot_area(positions, yaw, whole(centers, jnp.inf), rows_of(batch._vis, area, False), area)
        due = tick % max(1, round(weaponlights.NOTICE_SECONDS / TICK)) == 0
        user = weaponlights.noticed(
            kind=kind,
            on=on,
            positions=positions,
            enemy=self._enemies,
            user_in_view=sight & fireperception.in_view(yaw, positions, positions),
            spot_in_view=(batch._vis[area[:, None], spot] | (area[:, None] == spot[None, :]))
            & fireperception.in_view(yaw, positions, centers[spot]),
            bots=self._stock_bot & core["alive"],
        )
        seen = due & (user >= 0)
        out["light_noticed_tick"] = jnp.where(seen, jnp.asarray(tick, jnp.int32), core["light_noticed_tick"])
        out["light_noticed_user"] = jnp.where(seen, user, core["light_noticed_user"])
        return out

    def _setup_lights(self, batch: JaxBatch, rounds: int) -> None:
        """Whether any gun of the batch has a flashlight or a laser, and then the fields they publish. With none, no
        light is computed. In the same way, whether any gun has rounds that draw a line."""
        tables = [h._guns for h in batch.hooks if isinstance(h, JaxEngagement) and h._guns is not None]
        # A hook that changes kits during a round can bring in a gun that the batch did not have at first.
        changes = any(getattr(h, "changes", False) for h in batch.hooks)
        self._lights = self.fire_perception and (
            changes or any(bool(np.any(np.asarray(t.flashlight)) or np.any(np.asarray(t.laser))) for t in tables)
        )
        self._tracers = self.fire_perception and (changes or any(np.any(np.asarray(t.tracer)) for t in tables))
        if self._lights or self._tracers:
            # Lights, and the line of a tracer, are seen along open lines, whatever hides the body of their user.
            batch.state["open_line"] = np.zeros((rounds, len(batch.team), len(batch.team)), dtype=bool)
        if not self._lights:
            return
        team = np.asarray(batch.team)
        self._enemies = jnp.asarray(team[:, None] != team[None, :])
        self._stock_bot = jnp.asarray(np.isin(team, [t for t, m in self.movements.items() if m == "stock_bot"]))
        shape = (rounds, len(team))
        batch.state["beam_light"] = np.zeros((*shape, len(team)), dtype=np.float32)
        batch.state["light_shows"] = np.zeros((*shape, len(team)), dtype=bool)
        batch.state["light_noticed_tick"] = np.full(shape, -1, dtype=np.int32)
        batch.state["light_noticed_user"] = np.full(shape, -1, dtype=np.int32)

    def _summarise_fire(self, batch: JaxBatch, core: State, own: State, *, tick: Any) -> State:
        """Each team's recent fire per area after this tick, from the fire its players perceived this tick: the
        nearest heard shot (at its noisy bearing and distance from the player), the nearest seen fire (at its
        position) and each seen teammate hit (at the teammate). Nothing reaches it that no player perceived.
        Apart from it, the rounds that passed close (at the player, because the sound has no distance) and the heard
        steps of enemies (once a second, at their noisy place), with the class of the last sound in each area."""
        from mapgen.sim import soundreport  # noqa: PLC0415 - it imports this module

        centers = self._area_centers
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        out: State = {}
        for team, players in self._players.items():
            p = jnp.asarray(players)
            buffers = {name: own[f"{_FIRE}{name}.{team}"] for name in fireperception.FireBuffers._fields}
            fresh_heard = buffers["heard_time"][:, 0] == now
            yaw = jnp.radians(buffers["heard_yaw"][:, 0])
            at = core["positions"][p]
            heard = at + buffers["heard_distance"][:, 0, None] * jnp.stack(
                [jnp.cos(yaw), jnp.sin(yaw), jnp.zeros_like(yaw)], axis=-1
            )
            new = buffers["seen_fire_time"] == now
            passed = buffers["seen_fire_kind"] == fireperception.NEAR_MISS
            seen = jnp.argmax(new & ~passed, axis=1)  # the first one that is no passing round
            seen_at = jnp.take_along_axis(buffers["seen_fire_position"], seen[:, None, None], axis=1)[:, 0]
            areas = [
                jnp.where(fresh_heard, fireperception.nearest_area(heard, centers), -1),
                jnp.where((new & ~passed).any(axis=1), fireperception.nearest_area(seen_at, centers), -1),
            ]
            if self._mates_under_fire:
                # One entry for each teammate that a player saw take a hit this tick.
                struck = (own[f"{_MATES}hit_time.{team}"][..., 0] == now).any(axis=0)
                areas.append(jnp.where(struck, core["area_index"][p], -1))
            name = f"{_AREA_FIRE}{team}"
            out[name] = fireperception.observe_area_fire(own[name], dt=jnp.float32(TICK), areas=jnp.concatenate(areas))
            name = f"{_AREA_PASS}{team}"
            listeners = jnp.where((new & passed).any(axis=1), core["area_index"][p], -1)
            out[name] = fireperception.observe_area_fire(own[name], dt=jnp.float32(TICK), areas=listeners)
            if self.footsteps:
                name = f"{_AREA_STEP}{team}"
                steps = stepperception.StepBuffers(
                    *(own[f"{_STEPS}{n}.{team}"] for n in stepperception.StepBuffers._fields)
                )
                mates = jnp.zeros(core["alive"].shape[0], jnp.bool_).at[p].set(True)
                # Once per `_STEP_WINDOW`: the search over all areas of a map is too dear for every tick.
                last = own[f"{_AREA_SOUND}{team}"]

                def place(b: Any = steps, at: Any = at, mates: Any = mates, last: Any = last) -> tuple[Any, Any]:
                    places, sound = stepperception.heard_places(b, at, now=now, window=_STEP_WINDOW, skip=mates)
                    found = fireperception.nearest_area(places, centers)
                    return found, soundreport.last_sound(last, found, sound)

                areas, out[f"{_AREA_SOUND}{team}"] = jax.lax.cond(
                    tick % round(_STEP_WINDOW / TICK) == 0,
                    place,
                    lambda count=mates.shape[0], last=last: (jnp.full(count, -1, jnp.int32), last),
                )
                out[name] = fireperception.observe_area_fire(
                    own[name], dt=jnp.float32(TICK), areas=areas, adds=_STEP_AMOUNT
                )
        for team in self._players:
            out |= {f"{name}.{team}": value for name, value in self._loudest_areas(out, team).items()}
        return out

    def _watch_mates(self, batch: JaxBatch, core: State, own: State, *, tick: Any) -> State:
        """The teammate sight (under ``sight``) and each team's seen teammate hits after this tick, under their
        `own` names. A hit is the engagement model's of the last tick, seen if the teammate is in sight now; a
        teammate the hit killed is still seen where it fell."""
        hit = core["hit"]
        alive = core["alive"]
        # Sight depends on who is alive only through the living pairs, so one call serves both tests.
        seen_or_hit = batch.teammate_sight({**core, "alive": alive | hit}, tick)
        sight = seen_or_hit & alive[:, None] & alive[None, :]
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        out: State = {"sight": sight}
        for team, players in self._players.items():
            p = jnp.asarray(players)
            name = f"{_MATES}hit_time.{team}"
            out[name] = fireperception.observe_teammates(
                own[name],
                now=now,
                sees=seen_or_hit[p][:, p],
                hit=hit[p],
                alive=core["alive"][p] & ~core["round_over"],
            )
        return out
