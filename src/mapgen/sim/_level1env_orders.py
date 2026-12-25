"""Action, pickup, order, utility, item, and step helpers for `Level1Env`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    level1device,
    level1held,
    level1items,
    level1own,
    level1recall,
    level1sight,
    level1watch,
    weaponlights,
)
from mapgen.sim._level1env_types import (
    _CHARGE_ASKS,
    CORE_READS,
    GRENADE_READS,
    GUN_READS,
    ITEM_LOOK_STREAM,
    LEARNER_TEAM,
    OPPONENT_TEAM,
    SIGHTS_BY_RULE,
    TEAM_READS,
    Action,
    HeadOrders,
    Level1EnvError,
    Observation,
    StepInfo,
    StepStart,
    TickStart,
    _round_spares,
)
from mapgen.sim.bullet_damage import FULL_HEALTH
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import (
    ALL_KINDS,
    C4,
    FIRE_KINDS,
)
from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS
from mapgen.sim.guns import BURST, SEMI
from mapgen.sim.jaxbatch import (
    as_held,
    peek,
    to_host,
)
from mapgen.sim.jaxdrops import ITEM
from mapgen.sim.jaxexplosives import LYING, JaxExplosives
from mapgen.sim.jaxguns import MODE_FEATURES, capacity
from mapgen.sim.jaxmotor import FIRE_WEAPON
from mapgen.sim.level0hook import (
    PICKUP_HAS,
    PICKUP_KIND,
    PICKUP_POINT,
)
from mapgen.sim.level1device import tracker_draws
from mapgen.sim.level1items import CLASS_WIDTH, FILL_PRIOR, GRENADE_KINDS
from mapgen.sim.level1order import (
    GoalOrder,
    OrderError,
    hold_order,
)
from mapgen.sim.policy import ENGAGEMENT_CLASSES
from mapgen.sim.settings import (
    Darkness,
)
from mapgen.sim.simdevice import to_device

if TYPE_CHECKING:
    from mapgen.sim.level1env import Level1Env


def env__before_tick(self: Level1Env) -> tuple[Any, Any, Any, Any]:
    """The state a tick's events are read against: who lived, their health, who saw whom and the respawns."""
    state = self.batch.state
    sight = self.batch.hook_state[self.batch.hooks.index(self._memory)]
    return (
        peek(state, "alive").copy(),
        peek(state, "health").copy(),
        peek(sight, "last_tick") == int(self.batch.tick),
        peek(state, "respawns").copy(),
    )


def env__watchers(self: Level1Env) -> dict[int, level1recall.Watchers]:
    """The players of each team as watchers of the other's events, on the device."""
    notice = jnp.asarray(self._habit("notice"), jnp.float32)
    return {
        team: level1recall.Watchers(seats.players, seats.enemies, notice[seats.players])
        for team, seats in self._recall_seats.items()
    }


def env__notice(self: Level1Env, before: tuple[Any, Any, Any, Any]) -> Any:
    """Feed one tick's shots, reloads, hits and deaths to the event trackers (`mapgen.sim.enemyevents`).

    Returns R x P: who died in the tick, also when a respawn in the same tick put them back on their feet."""
    alive_before, health_before, sight_before, respawns_before = before
    state = self.batch.state
    alive, health = peek(state, "alive"), peek(state, "health")
    shots = np.zeros(alive.shape, np.int32)
    reached = None
    reloading = np.zeros(alive.shape, bool)
    if self.config.combat:
        gun = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
        shots, reloading = peek(gun, "gun_shots"), peek(gun, "gun_kind") != 0
        reached = as_held(state, "reached")
    hurt = alive_before & (health < health_before)
    died = alive_before & (~alive | (peek(state, "respawns") > respawns_before))
    tick = int(self.batch.tick)
    sight = self.batch.hook_state[self.batch.hooks.index(self._memory)]
    shape = alive.shape
    everyone = np.ones((*shape, shape[1]), bool)
    self.remembers = level1recall.take_in(
        self._recall_rules,
        tuple(self._watchers),
        tuple(self._watchers.values()),
        self.remembers,
        self._core_held(),
        tick=tick,
        saw=sight_before,
        last_tick=as_held(sight, "last_tick"),
        draws=tuple(
            tracker_draws(self.seed, team, tick, (shape[0], len(w.observers), len(w.targets)))
            for team, w in self._watchers.items()
        ),
        happened={
            "shots": shots,
            "reloading": reloading,
            "hurt": hurt | died,
            "died": died,
            "reached": everyone if reached is None else reached,
        },
    )
    return died


def env_set_action(self: Level1Env, action: Action, team: int = LEARNER_TEAM) -> None:
    """Give the learners these goals (R x L arrays) from the next tick (`team` the opponents' team: theirs)."""
    if team != LEARNER_TEAM and self.config.opponents != "goals":
        raise Level1EnvError("only opponents of the 'goals' kind take goals")
    own = self.batch.hook_state[0]
    if (action.urgency is not None) != self.config.urgency:
        raise Level1EnvError("action.urgency is set exactly when Level1Config.urgency is on")
    if (action.orders is not None) != self.config.heads:
        raise Level1EnvError("action.orders is set exactly when Level1Config.heads is on")
    pickup = None
    if action.orders is not None:
        pickup = action.orders.pickup_slot, action.orders.has_pickup, action.orders.pickup_point
        if pickup[0] is not None and not self.config.contract:
            raise Level1EnvError("a pickup order needs the contract switch")
        self._switch_lights(action.orders, team)
        orders = action.orders._replace(
            pickup_slot=None, has_pickup=None, pickup_point=None, siderail=None, night_vision=None, suicide=None
        )
        action = action._replace(orders=self._resolve_slots(orders, team))
        self._orders[team] = action.orders
    leaves = jax.tree_util.tree_flatten_with_path(action)[0]
    for k, (path, value) in enumerate(leaves):
        name = ".".join(str(getattr(part, "name", part)) for part in path)
        leaf = own[f"state.{team}.{k}"]
        new = np.asarray(value)
        if new.shape != leaf.shape:
            raise Level1EnvError(f"action.{name} must have shape {leaf.shape}, not {new.shape}")
        if name == "urgency":
            if np.isnan(new).any():
                raise Level1EnvError("action.urgency must not hold NaN")
            new = np.clip(new, 0.0, 1.0)
        own[f"state.{team}.{k}"] = new.astype(leaf.dtype)
    if self.config.contract:
        self.remembers = level1items.decide(self.remembers, team=team)
    if pickup is not None and pickup[0] is not None:
        self._hold_pickups(team, *pickup)


def env__switch_lights(self: Level1Env, orders: HeadOrders, team: int) -> None:
    """Switch each bot's flashlight or laser and its night vision as ordered, from the next tick, and press its
    command to kill itself (`mapgen.sim.suicide`), which lasts one tick. The game switches the lights in the tick of
    the key press (static read of `CINSWeapon::ToggleSiderailAccessory` and `CINSGearNVG::OnBeginUse`). A bot whose
    orders are not active has them off."""
    players = self._team_players(team)
    for name, asked in (
        ("siderail_order", orders.siderail),
        ("night_vision_order", orders.night_vision),
        ("suicide_order", orders.suicide),
    ):
        if asked is not None:
            held = np.array(self.batch.state[name])
            held[:, players] = np.asarray(orders.active) & np.asarray(asked)
            self.batch.state[name] = held


def env__hold_pickups(self: Level1Env, team: int, slot: Any, has_pickup: Any, point: Any) -> None:
    """Keep each bot's pickup order (`level1items.hold`) and give it to level 0."""
    self.remembers = level1items.hold(
        self.remembers,
        team=team,
        slot=jnp.asarray(slot),
        has_pickup=jnp.asarray(has_pickup, bool),
        point=jnp.asarray(point, jnp.float32),
        tick=int(self.batch.tick),
    )
    self._pickups.add(team)
    self._write_pickups(team)


def env__pickup_rows(self: Level1Env) -> dict[int, Any]:
    """For each team whose level 0 takes pickup orders, the places of its bots in the hook's pickup leaves. The
    scripted level 0 takes them only under a level above, and holds every bot of the round."""
    if self._level0_hook is not None:
        return dict(self._level0_hook.team_rows)
    teams = (LEARNER_TEAM, OPPONENT_TEAM)
    return {team: self._team_players(team) for team in teams} if self._motor_hook.pickups else {}


def env__write_pickups(self: Level1Env, team: int) -> None:
    """Put the held pickup orders of `team` into the hook's state, where level 0's order reads them."""
    own = self.batch.hook_state[0]
    rows = self._pickup_rows()
    if team not in rows or PICKUP_HAS not in own:
        return
    entries = ((PICKUP_HAS, "has"), (PICKUP_POINT, "point"), (PICKUP_KIND, "kind"))
    for name, held in entries:
        whole = jnp.asarray(as_held(own, name))
        own[name] = whole.at[:, rows[team]].set(self.remembers[f"pickup.{team}.{held}"])


def env_pickup_orders(self: Level1Env, team: int = LEARNER_TEAM) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """R x L `has_pickup` and R x L x 3 `pickup_point` of each bot of `team`: the pickup order its pickup head
    gave level 0 (`mapgen.sim.level0order.Order`), none before the first or after `not found`."""
    shape = (self.config.rounds, len(self._team_players(team)))
    if f"pickup.{team}.has" not in self.remembers:
        return np.zeros(shape, bool), np.zeros((*shape, 3), np.float32)
    return np.array(self.remembers[f"pickup.{team}.has"]), np.array(self.remembers[f"pickup.{team}.point"])


def env_repeated_pickups(self: Level1Env) -> tuple[int, int]:
    """The pickup orders given so far, and those of them that went back to a spot where the bot's pickup had just
    ended `not found` (information for the exam, read once a play)."""
    sums = [
        sum(int(np.asarray(v).sum()) for k, v in self.remembers.items() if k.startswith("pickup.") and k.endswith(n))
        for n in (".orders", ".repeated")
    ]
    return sums[0], sums[1]


def env_report_pickup_status(self: Level1Env, status: Any, team: int = LEARNER_TEAM) -> None:
    """Level 0's `pickup_status` (R x L, `mapgen.sim.level0order` PICKUP_*) for `team`'s bots
    (`level1items.report`). The bots' own level-0 rows (`level1own`) show the status reported last."""
    if team in self._tracks:
        self.remembers = level1own.report(self.remembers, team=team, status=status)
    if team not in self._pickups:
        return
    self.remembers = level1items.report(
        self.remembers, team=team, status=jnp.asarray(status), tick=int(self.batch.tick)
    )
    self._write_pickups(team)


def env__resolve_slots(self: Level1Env, orders: HeadOrders, team: int) -> HeadOrders:
    """`orders` with `aim_agent` the agent in each `aim_slot`, as the enemy slots of the learners stand now, and
    a bipod order, a prone order and the asks for a charge (no bot's where it gives none), a fire mode (the
    weapon's own) and a sights order (the rule's), which the batch's state always holds."""
    if orders.bipod is None:
        orders = orders._replace(bipod=np.zeros(np.shape(orders.fire), bool))
    asks = {n: np.zeros(np.shape(orders.fire), bool) for n in _CHARGE_ASKS if getattr(orders, n) is None}
    orders = orders._replace(**asks)
    if orders.prone is None:
        orders = orders._replace(prone=np.zeros(np.shape(orders.fire), bool))
    if orders.fire_mode is None:
        orders = orders._replace(fire_mode=np.full(np.shape(orders.fire), FIRE_WEAPON, np.int32))
    if orders.sights is None:
        orders = orders._replace(sights=np.full(np.shape(orders.fire), SIGHTS_BY_RULE, np.int32))
    opponents = self.batch.team == (OPPONENT_TEAM if team == LEARNER_TEAM else LEARNER_TEAM)
    remembered = self._remembered(team)
    agents = np.flatnonzero(opponents)[np.asarray(remembered["order"])]  # R x L x E
    slot = np.asarray(orders.aim_slot)
    picked = np.take_along_axis(agents, np.clip(slot, 0, agents.shape[-1] - 1)[..., None], axis=-1)[..., 0]
    known = np.take_along_axis(
        np.asarray(remembered["enemy_known"]), np.clip(slot, 0, agents.shape[-1] - 1)[..., None], axis=-1
    )[..., 0]
    return orders._replace(aim_agent=np.where((slot >= 0) & known, picked, -1).astype(np.int32))


def env_set_order(
    self: Level1Env,
    order: GoalOrder | Sequence[GoalOrder] | Sequence[Sequence[GoalOrder | None]],
    team: int = LEARNER_TEAM,
) -> None:
    """Give `team` its orders from now (`mapgen.sim.level1order`), per bot. `order` is one `GoalOrder` for every bot
    in every round, or L orders (bot k of every round gets the k-th), or R rows of L orders, where None leaves a bot
    with the order it has. With no route in an order, that bot's route is the shortest nav path from its area now to
    X. Needs the contract switch."""
    if not self.config.contract:
        raise Level1EnvError("orders from above need the contract switch")
    rounds, count = self.config.rounds, len(self._team_players(team))
    grid = self._order_grid(order, rounds, count)
    known = self._area_row
    for row in grid:
        for one in row:
            if one is None:
                continue
            if one.kind is not None and one.area not in known:
                raise OrderError(f"goal area {one.area} is not an area of the map")
            if one.utility_kind is not None and one.utility_area not in known:
                raise OrderError(f"utility area {one.utility_area} is not an area of the map")
            if any(a not in known for a in one.route):
                raise OrderError("the route names an area that is not on the map")
    graph = self._nav_graph
    area = self.batch.area_ids[:, self._team_players(team)]
    before = self._held.get(team) or [[None] * count for _ in range(rounds)]
    self._held[team] = [
        [
            before[r][i] if one is None else hold_order(one, int(area[r, i]), self.time, graph)
            for i, one in enumerate(row)
        ]
        for r, row in enumerate(grid)
    ]
    self._hold_utility(grid, team, area.shape)
    rows = level1held.held_rows(self._held[team], self._cache_rows_of)
    self._order_log.setdefault(team, []).append((self.time, rows))


def env__hold_utility(self: Level1Env, grid: list[list[GoalOrder | None]], team: int, shape: tuple[int, ...]) -> None:
    """Hold the utility orders of `grid` from this tick; a bot with no new order (None) keeps the one it has."""
    kind, target = np.full(shape, -1, np.int32), np.full(shape, -1, np.int32)
    for r, row in enumerate(grid):
        for i, one in enumerate(row):
            if one is not None and one.utility_kind is not None:
                kind[r, i], target[r, i] = ALL_KINDS.index(one.utility_kind), one.utility_area
    state, players = self.batch.state, self._team_players(team)
    counts = (
        as_held(state, "explosive_count")[:, players]
        if "explosive_count" in state
        else np.zeros((*shape, len(self.explosives.kinds())), np.int32)
    )
    off = len(ALL_KINDS) - len(self.explosives.kinds())
    self.remembers = level1watch.hold(
        self.remembers,
        team=team,
        new=np.asarray([[one is not None for one in row] for row in grid], bool).reshape(shape),
        kind=kind,
        area=target,
        tick=int(self.batch.tick),
        counts=counts,
        on=np.pad(np.asarray(self.explosives.enabled()), (0, off)),
    )
    if self.explosives.c4 and self._throws_hook():
        own = self._grenade_hook()[1]
        if "charge_order" in own:
            held = (self.remembers[f"utility.{team}.{name}"] for name in ("kind", "area"))
            players = jnp.asarray(self._team_players(team), jnp.int32)
            own["charge_order"] = level1watch.charge_order(as_held(own, "charge_order"), players, *held)
    # Whether any utility order was ever given: without one there is nothing to watch.
    self._utility_given |= bool((kind >= 0).any())


def env__order_grid(order: Any, rounds: int, count: int) -> list[list[GoalOrder | None]]:
    """`order` as R x L orders; a shape that fits neither a single order, L orders nor R rows of L is an error."""
    if isinstance(order, GoalOrder):
        return [[order] * count for _ in range(rounds)]
    items = list(order)
    if len(items) == count and all(isinstance(o, GoalOrder) for o in items):
        return [list(items) for _ in range(rounds)]
    if any(isinstance(o, GoalOrder) for o in items):
        raise OrderError(f"orders must be one order, {count} orders or {rounds} rows of {count} orders")
    rows = [list(row) for row in items]
    if len(rows) != rounds or any(len(row) != count for row in rows):
        raise OrderError(f"orders must be one order, {count} orders or {rounds} rows of {count} orders")
    return rows


def env_utility_done_seconds(self: Level1Env, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
    """R x L: for each bot of `team`, the seconds from its utility order's arrival to the tick an item of the
    ordered kind that it threw went off in nav area Y, when that came within its deadline (`level1watch.watch`);
    NaN where the bot holds no utility order or the order is not done (`mapgen.sim.utilityorder`)."""
    if not self._utility_given:  # read after every step: without an order nothing comes from the device
        return np.full((self.config.rounds, len(self._team_players(team))), np.nan)
    since = np.asarray(self.remembers[f"utility.{team}.since"])
    done = np.asarray(self.remembers[f"utility.{team}.done"])
    return np.where(done >= 0, (done - since).astype(np.float64) * TICK, np.nan)


def env_utility_failed(self: Level1Env, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
    """R x L: why each bot of `team` failed its utility order: `UTILITY_NO_KIT` when, at the order's arrival, it
    carried no item of the ordered kind or the stage has that kind off; `UTILITY_LATE` once its deadline
    passed without the order done; `UTILITY_NOT_FAILED` otherwise (done, still pending, or no utility order)."""
    return np.array(self.remembers[f"utility.{team}.failed"], np.int8)


def env_has_utility_order(self: Level1Env, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
    """R x L: whether each bot of `team` holds a utility order."""
    return np.asarray(self.remembers[f"utility.{team}.kind"]) >= 0


def env__watch_utility(self: Level1Env) -> None:
    """Mark each utility order whose item went off in Y within the deadline of its arrival, and each one
    still pending once that deadline has passed as late."""
    hook = next(
        (own for h, own in zip(self.batch.hooks, self.batch.hook_state, strict=True) if isinstance(h, JaxExplosives)),
        None,
    )
    own = {} if hook is None else {k: as_held(hook, k) for k in level1watch.OWN_KEYS if k in hook}
    ids, seats = self._watch_seats
    area_index = as_held(self.batch.state, "area_index")
    for team, players in seats:
        self.remembers = level1watch.watch(
            self.remembers,
            team=team,
            tick=int(self.batch.tick),
            own=own,
            ids=ids,
            players=players,
            areas=ids[area_index[:, players]],
            agents=len(self.batch.team),
        )


def env__watch_seats(self: Level1Env) -> tuple[Any, tuple[tuple[int, Any], ...]]:
    """The area ids of the batch's rows and the agent indices of each team, for the watch of the utility orders."""
    seats = tuple((t, jnp.asarray(self._team_players(t), jnp.int32)) for t in (LEARNER_TEAM, OPPONENT_TEAM))
    return jnp.asarray(np.asarray(self.batch.geometry.ids), jnp.int32), seats


def env_order_urgency(self: Level1Env, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
    """R x L: the urgency of the order each bot of `team` holds now, 0 where it holds no goal."""
    players = self._team_players(team)
    held = self._held.get(team) or [[None] * len(players) for _ in range(self.config.rounds)]
    return np.asarray(
        [[0.0 if h is None or h.order.kind is None else h.order.urgency for h in row] for row in held],
        np.float64,
    ).reshape(self.config.rounds, len(players))


def env__nav_graph(self: Level1Env) -> Any:
    return self.sim_map.graph()


def env__item_tables(self: Level1Env) -> tuple[Any, Any, Any]:
    """The class row (engagement class, then the played stats or zeros without them) and the magazine of each gun of
    the engagement's catalogue, and the grenade columns (`level1items.catalogue`); as they are at the first use."""
    tables = self._engagement._guns
    rows = np.zeros((0 if tables is None else len(self._gun_weapons), CLASS_WIDTH), np.float32)
    magazines: Any = np.zeros(0, np.int32)
    if tables is not None:
        rows[:, : len(ENGAGEMENT_CLASSES)] = self._gun_classes[:, None] == np.arange(len(ENGAGEMENT_CLASSES))
        if self._gun_stats is not None:
            rows[:, len(ENGAGEMENT_CLASSES) :] = self._gun_stats
        magazines = jnp.asarray(tables.magazine)[: len(rows)]
    columns = tuple(k if k in GRENADE_KINDS else None for k in self.explosives.kinds())
    return level1items.catalogue(rows, magazines, columns)


def env__item_rules(self: Level1Env) -> level1items.Rules:
    teams = tuple(
        (team, tuple(int(p) for p in self._team_players(team)))
        for team in (LEARNER_TEAM, OPPONENT_TEAM)
        if self._team_players(team).size
    )
    obscured = self._throws_hook() or self.batch.low_light is not None
    return level1items.Rules(
        teams, self._look_rules, obscured, ITEM_LOOK_STREAM, FILL_PRIOR, firearms_only=self.config.live_grenades
    )


def env__world_items(self: Level1Env) -> dict[str, Any]:
    """The engagement's item state (`mapgen.sim.jaxdrops.initial_items`), R rows, on the device."""
    own = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
    return {k.removeprefix(ITEM): as_held(own, k) for k in own if k.startswith(ITEM)}


def env__item_map(self: Level1Env) -> level1items.Tables:
    """The tables of the item memory, with the sight grid as the batch has it now."""
    # The areas' sight is used only without the grid.
    sight = self._grenade_hook()[0]._sight if self._throws_hook() else self.batch._vis
    return level1items.Tables(
        *self._item_tables, self.batch._sight_grid, self.batch._breaking, sight, jnp.asarray(self._area_light)
    )


def env__item_core(self: Level1Env) -> dict[str, Any]:
    """The entries of the core state that the item memory reads."""
    names = (*level1sight.STATE_KEYS, *("alive", "positions", "area_index", "reloading", "breaking_taken"))
    return {k: as_held(self.batch.state, k) for k in (*names, "pair_sight") if k in self.batch.state}


def env__feed_items(self: Level1Env, before: Mapping[str, Any]) -> None:
    """Each bot's item memory after one tick of drops (`level1items.feed`); `before` is `_world_items` before it."""
    own = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
    shots = as_held(own, "gun_shots") if "gun_shots" in own else np.zeros(self.death_counts.shape, np.int32)
    self.remembers = level1items.feed(
        self._item_map(),
        self.remembers,
        rules=self._item_rules,
        items=self._world_items(),
        before={k: before[k] for k in ("kind", "pos")},
        core=self._item_core(),
        who=self._onlookers(),
        shots=shots,
        tick=int(self.batch.tick),
    )


def env__item_reading(self: Level1Env, team: int, position: Any) -> dict[str, Any]:
    """The item slots of `team`'s bots (`level1items.rows`)."""
    return level1items.rows(
        self.remembers,
        team=team,
        class_rows=self._item_tables[0],
        positions=jnp.asarray(position, jnp.float32),
        tick=int(self.batch.tick),
    )


def env__team_players(self: Level1Env, team: int) -> np.ndarray[Any, Any]:
    return self._players if team == LEARNER_TEAM else np.flatnonzero(self.batch.team == OPPONENT_TEAM)


def env_held_explosives(self: Level1Env, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
    """R x L x the kinds of the stage's explosives (`ExplosiveFeatures.kinds`): the explosives each player of
    `team` carries, 0 where the stage has none."""
    state, players = self.batch.state, self._team_players(team)
    if "explosive_count" not in state:
        return np.zeros((self.config.rounds, len(players), len(self.explosives.kinds())), np.int32)
    return peek(state, "explosive_count")[:, players].astype(np.int32)


def env__held_input(self: Level1Env, team: int) -> np.ndarray[Any, Any]:
    """`held_explosives` as the network reads it: with the fire rows on, also a stage without fire has the columns
    of the fire kinds, all 0."""
    held = self.held_explosives(team)
    missing = len(EXPLOSIVE_KINDS) + len(FIRE_KINDS) - held.shape[-1]
    if not self.config.fire_rows or missing <= 0:
        return held
    return np.pad(held, [(0, 0), (0, 0), (0, missing)])


def env_spare_loads(self: Level1Env, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
    """R x L: the spares of the gun each player of `team` holds, in full loads (`jaxguns.spare_loads`)."""
    hook = self._engagement
    gun = self.batch.hook_state[self.batch.hooks.index(hook)]
    held = {n: jnp.asarray(peek(gun, "gun_" + n)) for n in ("kit", "mags")}
    return np.asarray(_round_spares(hook._guns, held))[:, self._team_players(team)]


def env_magazine_capacity(self: Level1Env, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
    """R x L: the rounds a full gun holds for each player of `team` (0 without combat)."""
    players = self._team_players(team)
    if not self.config.combat:
        return np.zeros((self.config.rounds, len(players)), np.float32)
    hook = self._engagement
    gun = self.batch.hook_state[self.batch.hooks.index(hook)]
    tables = hook._guns
    assert tables is not None
    size = np.asarray(capacity(tables))
    return np.asarray(size[peek(gun, "gun_kit")[:, players]], np.float32)


def env_gun_choices(self: Level1Env, team: int = LEARNER_TEAM) -> dict[str, Any]:
    """The `gun_modes`, `has_bipod`, `own_bipod_down`, `has_sights`, `own_sights`, `own_fire_mode`, `own_lights` and
    `can_prone` of `OwnState` for the players of `team`. Only a level 0 carries out a fire mode, a bipod, a prone or
    a sights order, so without one plugged in only the weapon's own mode is open, and the bot stays on its feet."""
    players = self._team_players(team)
    shape = (self.config.rounds, len(players))
    modes = np.zeros((*shape, 3), bool)
    modes[..., 0] = True
    held = down = aims = np.zeros(shape, bool)
    up = np.zeros(shape, np.float32)
    seen = np.zeros((*shape, MODE_FEATURES), np.float32)
    hook = self._level0_hook
    if hook is not None and team in hook.team_rows and self.config.combat:
        tables = self._engagement._guns
        assert tables is not None
        gun = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
        kit = peek(gun, "gun_kit")[:, players]
        start = np.asarray(tables.start_mode)
        modes[..., 1] = (np.asarray(tables.has_semi) & (start != SEMI))[kit]
        modes[..., 2] = ((np.asarray(tables.burst_rounds) > 0) & (start != BURST))[kit]
        seen = peek(self.batch.state, "mode_seen")[:, players]
        stance = hook.bipod_stance(self.batch.hook_state[0], team)
        if stance is not None and hook.recoil_tables is not None:
            held = np.asarray(hook.recoil_tables.has_bipod)[kit]
            down = np.asarray(stance) >= 0
        if hook.sights:
            aims = np.asarray(self._engagement._sights_seconds)[kit, 0] > 0.0
            up = peek(self.batch.state, "sights")[:, players]
    return {
        "gun_modes": to_device(modes),
        "has_bipod": to_device(held),
        "own_bipod_down": to_device(down),
        "has_sights": to_device(aims),
        "own_sights": to_device(up),
        "own_fire_mode": to_device(seen),
        "own_lights": to_device(self._own_lights()[:, players]),
        "can_prone": to_device(np.full(shape, hook is not None)),
    }


def env__own_lights(self: Level1Env) -> np.ndarray[Any, Any]:
    """R x A x `weaponlights.OWN_FIELDS`."""
    light = np.array([a.light for a in self.batch.sim_map.areas], np.float32)
    dark = self.config.low_light or Darkness()
    return weaponlights.own_fields(self.batch.state, light, dark.full_light)


def env_charge_blast(self: Level1Env) -> tuple[float, float]:
    """The damage and the damage radius of a charge's blast; 0 and 0 with charges off."""
    if not self.explosives.c4:
        return 0.0, 0.0
    hook = self._grenade_hook()[0]
    return float(hook.damage[C4]), float(hook.radius[C4])


def env_charge_choices(self: Level1Env, team: int, area_ids: np.ndarray[Any, Any]) -> dict[str, Any]:
    """The `own_charge`, `own_plant`, their positions and the `charge_reach` of `OwnState` for the players of
    `team`, whose area rows are `area_ids` (R x L x rows, -1 for none)."""
    players = self._team_players(team)
    own = self._grenade_hook()[1]
    lies = peek(own, "charge_state")[:, players] == LYING
    at = peek(self.batch.state, "positions")[:, players]
    gap = peek(own, "charge_at")[:, players] - at
    plants = peek(self.batch.state, "can_plant")[:, players]
    surface = peek(self.batch.state, "plant_point")[:, players] - at
    return {
        "own_charge": to_device(lies),
        "own_charge_position": to_device(np.where(lies[..., None], gap, 0.0).astype(np.float32)),
        "own_plant": to_device(plants),
        "own_plant_position": to_device(np.where(plants[..., None], surface, 0.0).astype(np.float32)),
        "charge_reach": self._reaches(team, area_ids, C4),
    }


def env__reaches(self: Level1Env, team: int, area_ids: np.ndarray[Any, Any], kind: int) -> Any:
    """R x L x (rows + 1): whether a throw of `kind` by each player of `team` reaches the area of each of its rows
    and, last, the weapon cache of the stage."""
    players = self._team_players(team)
    hook, state = self._grenade_hook()[0], self.batch.state
    prone = peek(state, "prone").astype(np.int64) if "prone" in state else 0 * peek(state, "area_index")
    lookup = np.asarray(hook.area_index)
    # Behind the area rows: the weapon cache of the stage.
    cache = np.broadcast_to(self._stage_cache()[1][:, None, None], (*area_ids.shape[:2], 1))
    area_ids = np.concatenate([area_ids, cache.astype(area_ids.dtype)], axis=-1)
    targets = lookup[np.clip(area_ids, 0, lookup.shape[0] - 1)]
    known = (area_ids >= 0) & (area_ids < lookup.shape[0]) & (targets >= 0)
    here = peek(state, "area_index")[:, players]
    return to_device(hook.reaches(kind, prone[:, players][..., None], here[..., None], targets) & known)


def env_step(
    self: Level1Env, action: Action | None = None, opponent_action: Action | None = None, report: int = LEARNER_TEAM
) -> StepInfo:
    """Set the goals (when given) and play one decision step (10 Hz) of level 1 and level 0. The returned
    `StepInfo` is from the view of the team `report` (a seat-swapped learner reports for the opponents' team).
    `mapgen.sim.level1games.step_games` plays the same parts for many envs, with the device tick shared."""
    start = self.start_step(action, opponent_action)
    self.batch.mates_seen = None
    for _ in range(self.ticks_per_step):
        if self.done:
            break
        tick = self.tick_start()
        self.batch.step()
        self.tick_end(start, tick)
    return self.end_step(start, report, self._teammates_seen())


def env__teammates_seen(self: Level1Env) -> np.ndarray[Any, Any]:
    """R x A x A: who sees which teammate after this step's ticks, as they gave it, or from the state."""
    if self.batch.mates_seen is not None:
        return self.batch.mates_seen
    return np.asarray(self.mate_sight(self.batch.state, self.batch.tick))


def env_ticks_per_step(self: Level1Env) -> int:
    """The batch ticks of one decision step."""
    return self._ticks


def env_tick_reads(self: Level1Env) -> tuple[tuple[str, ...], dict[int, tuple[str, ...]]]:
    """The entries of the core state and, by index, of the hooks' states that the host reads after each tick
    (`JaxBatch.read_each_tick`)."""
    hooks, bots = self.batch.hooks, self.batch.hook_state[0]
    teams = [f".{team}" for team in self._tracks]
    mine = [f"perceived.{name}{team}" for name in TEAM_READS for team in teams]
    mine += [name for name in bots if name.startswith("steps.") and name.endswith(tuple(teams))]
    mine += [name for name in bots if name.startswith(tuple(f"state{team}." for team in teams))]
    if self._level0_hook is not None:
        mine += [name for team in self._tracks for name in self._level0_hook.read_names(team)]
    reads = {
        0: ("perceived.view_yaw", *dict.fromkeys(mine)),
        hooks.index(self._memory): ("last_tick", "last_position"),
    }
    if self.config.combat:
        at = hooks.index(self._engagement)
        reads[at] = GUN_READS
    for hook, names in (
        (self._explosives, GRENADE_READS),
        (self._resupply, ("next_tick",)),
        (self._cache_health, ("left",)),
    ):
        if hook is not None and hook in hooks:
            reads[hooks.index(hook)] = names
    return CORE_READS, reads


def env_start_step(self: Level1Env, action: Action | None, opponent_action: Action | None) -> StepStart:
    """The host part of `step` before its ticks: set the orders and read what the step's info compares with."""
    if action is not None:
        self.set_action(action)
    if opponent_action is not None:
        self.set_action(opponent_action, OPPONENT_TEAM)
    state = self.batch.state
    alive = peek(state, "alive").copy()
    health = peek(state, "health").copy()
    self.killers = np.full(alive.shape, -1, np.int32)
    self.remembers = {**self.remembers, **self._step_zero}
    return StepStart(
        alive=alive,
        health=health,
        died=np.zeros(alive.shape, bool),
        start=jnp.array(as_held(state, "positions")),
    )


def env_tick_start(self: Level1Env) -> TickStart:
    """The host part of one tick before the device tick (`JaxBatch.step`); only while the env is not done."""
    kills, mates = self._credit_counts()
    return TickStart(self._before_tick(), kills, mates, self._world_items() if self._feeds_items else None)


def env_tick_end(self: Level1Env, start: StepStart, tick: TickStart) -> None:
    """The host part of one tick after the device tick: feed its events, credit and kills to the step."""
    tick_died = self._notice(tick.before)
    start.died[...] |= tick_died
    self._credit_tick(tick.kills, tick.mates, tick_died)
    if tick.items is not None:
        self._feed_items(tick.items)


def env_end_step(self: Level1Env, start: StepStart, report: int, mate_sight: np.ndarray[Any, Any]) -> StepInfo:
    """The host part of `step` after its ticks: the `StepInfo` for the team `report`. `mate_sight` (R x A x A)
    is the batch's teammate sight at its tick (`JaxBatch.teammate_sight` for every round)."""
    alive, health, died = start.alive, start.health, start.died
    credit, self.killers = self.step_record()
    state = self.batch.state
    if self._utility_given:
        self._watch_utility()
    pickups = self._pickup_rows() if self.config.contract else {}
    if pickups:
        status = self._motor_hook.pickup_status(self.batch.hook_state[0])
        for team, rows in pickups.items():
            self.report_pickup_status(status[:, rows], team)
    if self.config.level0_state:
        assert self._before is not None
        moved = level1own.moved_since(
            as_held(state, "positions"), start.start, as_held(state, "respawns"), before=self._before
        )
        for team in self._tracks:
            self.remembers = level1own.advance(
                self.remembers,
                team=team,
                orders=level1own.last_orders(self._orders[team]),
                moved=moved,
                players=jnp.asarray(self._team_players(team)),
                died=died,
                now=self.time,
                dt=self._ticks * TICK,
            )
    self.death_counts += died
    self._record(mate_sight)
    mine = self.batch.team == report
    players = self._players if report == LEARNER_TEAM else np.flatnonzero(mine)
    learner_died = died[:, players]
    # A death takes the health the bot had left, so a bot hit for 60 and then killed loses 100 in all.
    drop = np.maximum(health - peek(self.batch.state, "health"), 0.0)[:, players]
    memory = self.batch.hook_state[self.batch.hooks.index(self._memory)]
    seen = peek(memory, "last_tick") == int(self.batch.tick)  # R x P x P: player i sees an enemy j now
    # The sight memory tracks enemies only, so teammate sight comes from the batch's own test.
    living = peek(self.batch.state, "alive")
    mate_sight = mate_sight & living[:, :, None] & living[:, None, :]
    foes = np.flatnonzero(~mine)
    return StepInfo(
        positions=peek(self.batch.state, "positions")[:, players].astype(np.float32),
        sees_mate=mate_sight[:, players][:, :, players],
        sees_enemy=seen[:, players][:, :, foes],
        dealt=(credit[0][:, players] * FULL_HEALTH).astype(np.float32),
        taken=np.where(learner_died, health[:, players], drop).astype(np.float32),
        to_teammates=(credit[1][:, players] * FULL_HEALTH).astype(np.float32),
        died=learner_died,
        alive=alive[:, players],
        kills=died[:, ~mine].sum(axis=1).astype(np.int32),
        deaths=died[:, mine].sum(axis=1).astype(np.int32),
        done=peek(self.batch.state, "round_over").copy(),
    )


def env__credit_counts(self: Level1Env) -> tuple[Any, Any]:
    """R x P: the enemies and the teammates each player's gunfire has killed so far (zeros without combat), as they
    stand: a copy that later ticks leave alone."""
    if not self.config.combat:
        zeros = jnp.zeros(self.death_counts.shape, jnp.int32)
        return zeros, zeros
    gun = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
    return jnp.array(as_held(gun, "kills")), jnp.array(as_held(gun, "team_kills"))


def env__command_state(self: Level1Env) -> tuple[Any, Any]:
    """R x C x P and R x C: who each explosive command's blast killed in the last tick, and its thrower (no
    command without throws)."""
    for hook, own in zip(self.batch.hooks, self.batch.hook_state, strict=True):
        if isinstance(hook, JaxExplosives):
            return as_held(own, "command_victims"), as_held(own, "command_agent")
    rounds, players = self.death_counts.shape
    return jnp.zeros((rounds, 0, players), jnp.bool_), jnp.zeros((rounds, 0), jnp.int32)


def env__credit_tick(self: Level1Env, kills: Any, mates: Any, died: Any) -> None:
    """Add this tick's kills to the step's (`level1device.step_setup`, in `remembers`) by the player that made
    them: the shooter for gunfire, and for a blast the thrower of the command whose blast killed (the explosives
    hook records the victims of each command); killing oneself is no teammate kill. And note the killer of each
    player in `died` (R x P, which counts a death that a respawn in the same tick followed): the enemy whose
    gunfire killed them, or the thrower of the command whose blast killed them."""
    now_kills, now_mates = self._credit_counts()
    victims, thrower = self._command_state()
    gun_killer = 0
    if self.config.combat:
        gun_killer = as_held(self.batch.hook_state[self.batch.hooks.index(self._engagement)], "killer")
    self.remembers = level1device.step_credit(
        self.remembers,
        kills=kills,
        mates=mates,
        now_kills=now_kills,
        now_mates=now_mates,
        victims=victims,
        thrower=thrower,
        # Without combat no killer is noted.
        died=jnp.asarray(died) if self.config.combat else jnp.zeros_like(kills, jnp.bool_),
        gun_killer=gun_killer,
        team=jnp.asarray(self.batch.team),
    )


def env_step_record(self: Level1Env) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Of the step's ticks so far: the kills credited to each player (enemies, teammates; 2 x R x P) and who
    killed each player that died (R x P, -1: nobody), on the host."""
    rows = jnp.stack([self.remembers[f"step.{n}"] for n in ("kills", "team_kills", "killers")])
    kills, mates, killers = to_host(rows)
    return np.stack([kills, mates]), np.array(killers)


def env_play(self: Level1Env, policy: Callable[[Observation], Action] | None, seconds: float | None = None) -> None:
    """Step until the rounds end or `seconds` of game time have passed."""
    limit = np.inf if seconds is None else self.time + seconds
    while not self.done and self.time < limit - 1e-6:
        self.step(None if policy is None else policy(self.observation()))
