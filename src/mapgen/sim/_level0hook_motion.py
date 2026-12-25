"""Movement, jumping, route, sights, bipod, and renewal helpers for `Level0Hook`."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.model.navgraph import JUMP_HEIGHT, STEP_HEIGHT
from mapgen.sim import (
    bipod,
    breakage,
    habits,
    jumping,
    leaning,
    level0io,
    level0launcher,
    viewpunch,
    wallslide,
)
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import VIEW_MEMORY, remembered_view_point
from mapgen.sim.hullfield import (
    STANCE_HEIGHTS,
    body_fits,
    fall_step,
    players_fall,
    players_move,
)
from mapgen.sim.jaxbatch import JaxBatch, State
from mapgen.sim.jaxmotor import (
    AIM_AGENT,
    AIM_NONE,
    HEAD_TICKS,
    SLACK,
    STAND_EYE_HEIGHT,
    IntentArrays,
    MotorState,
    command,
    has_reacted,
    idle_intents,
    lagged_point,
    look_at,
    slide_met,
    still_slides,
)
from mapgen.sim.jaxstock import SUPPRESS_WIDE
from mapgen.sim.joined import whole
from mapgen.sim.jumplinks import RUN_BACK, TAKE_OFF_ROOM
from mapgen.sim.keepapart import push_of, pushed
from mapgen.sim.launcher_flight import launcher_in_use
from mapgen.sim.level0env import (
    WEAPON_HALF_WIDTH,
    climb_on_ladders,
    eye_height,
    on_the_ladder,
)
from mapgen.sim.level0io import (
    Level0Input,
    lookahead_input,
    next_link_input,
    see,
)
from mapgen.sim.level0order import (
    PICKUP_NONE,
    ChargePlaces,
    Order,
    fire_flags,
    sights_wanted,
    with_charge,
)
from mapgen.sim.level0orderinput import with_area_move_point
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from mapgen.sim.policy import STANCES, TeamOrders
from mapgen.sim.settings import GAME_VALUES, PlayValues
from mapgen.sim.sightfield import line_clear
from mapgen.sim.stuckguard import guard_state

if TYPE_CHECKING:
    pass

# The outputs of a learned level 0: the level-0 trainer's action without the lean and crouch choices

from mapgen.sim._level0hook_helpers import (
    LINED_UP,
    ON_AREA,
    PICKUP_HAS,
    PICKUP_KIND,
    PICKUP_POINT,
    PUNCH_STREAM,
    RUN_ASIDE,
    RUN_GAIN,
    RUN_UP,
    TAKE_OFF_PACE,
    _Hand,
    _one_recoil,
    _order_of,
    _stack,
    _steady_aim,
    on_nav,
    scripted_pickup,
)


def _hook_climb(  # noqa: PLR0917 - the pieces of one bot's step
    self: Any,
    batch: JaxBatch,
    positions: Any,
    intents: IntentArrays,
    walk_to: Any,
    has_walk: Any,
    move_to: Any,
    crouched: Any,
    view: Any,
    live: Any,
    link: Any,
    time: Any,
) -> tuple[Any, Any, Any]:
    """The bots' positions with the ladders applied, and their `climb_link` and `climb_time`: level 0's
    `climb_on_ladders`, fed the point each bot heads for and the area its route takes it to (`move_to`)."""
    if self._ladders is None:
        return positions, link, time
    heading = jnp.where(intents.has_move_point[:, None], intents.move_point, walk_to)
    going = intents.has_move_point | has_walk
    ids = whole(self.policies._ids, -1)
    hit = (ids[None, :] == move_to[:, None]) & (move_to[:, None] >= 0)
    ahead = jnp.where(hit.any(axis=-1)[:, None], batch._centers[jnp.argmax(hit, axis=-1)], positions)
    new, new_link, new_time = climb_on_ladders(
        self._ladders, positions, heading, going, ahead, crouched, view, jnp.where(live, link, -1), time
    )
    return jnp.where(live[:, None], new, positions), new_link, new_time


def _hook_on_ladder(self: Any, link: Any, time: Any) -> Any:
    """`on_the_ladder` for the hook's bots (none on a map with no ladder)."""
    if self._ladders is None:
        return jnp.zeros(link.shape, jnp.bool_)
    return on_the_ladder(self._ladders.ends.reshape(-1, 2, 3), link, time, self._ladders.dt)


def _hook_jump_orders(
    self: Any, batch: JaxBatch, positions: Any, intents: IntentArrays, motors: MotorState
) -> IntentArrays:
    """The intents with the scripted level 0's jumps: a bot whose next area lies behind a jump link walks to the
    line of the jump, runs along it and presses the jump key at the last place on the ground before the
    foot of the link that a tick of its run may reach. Near the link it stands up for it and does not
    sprint: the links are tried at run speed. Over a link that needs the speed (`JumpLinks.run_up`) it first goes
    back to where the run-up starts, unless it is fast enough already, and presses the key only at run speed. A
    learned level 0 gets no order (`jump_orders` off): it reads the link and presses the key by its own choice."""
    count = 0 if self.jump_orders else self._learners
    if self._jumps is None or count == intents.move_to.shape[0]:
        return intents
    table, ids = self._jumps, whole(self.policies._ids, -1)
    at, to = positions[count:], intents.move_to[count:]
    here = batch.area_at(at)
    there = jnp.argmax((ids[None, :] == to[:, None]) & (to[:, None] >= 0), axis=-1)
    gap = at[:, None, :] - table.foot[None]
    along = (gap[..., :2] * table.way[None]).sum(axis=-1)
    aside = jnp.linalg.norm(gap[..., :2] - along[..., None] * table.way[None], axis=-1)
    level = jnp.abs(gap[..., 2]) <= STEP_HEIGHT
    # Close to the edge the nearest area may be the far one already.
    beside = level & (aside <= LINED_UP) & (along >= -TAKE_OFF_ROOM) & (along <= TAKE_OFF_ROOM)
    rows = (table.target[None] == there[:, None]) & (to >= 0)[:, None]
    rows = rows & ((table.source[None] == here[:, None]) | beside)
    k = jnp.argmin(jnp.where(rows, jnp.linalg.norm(gap, axis=-1), jnp.inf), axis=-1)
    takes = rows.any(axis=-1)
    bots = jnp.arange(at.shape[0])
    lined, before, run_up = aside[bots, k] <= LINED_UP, -along[bots, k], table.run_up[k]
    velocity = motors.walk.velocity[count:]
    pace = (velocity * table.way[k]).sum(axis=-1)
    across = jnp.linalg.norm(velocity - pace[:, None] * table.way[k], axis=-1)
    reaches = jnp.maximum(pace, 0.0) ** 2 + 2.0 * RUN_GAIN * jnp.maximum(before, 0.0) >= TAKE_OFF_PACE**2
    # A bot in the air flies on.
    lined &= ~run_up | (reaches & (across <= RUN_ASIDE)) | motors.airborne_jump[count:]
    back = jnp.where(run_up, RUN_BACK, TAKE_OFF_ROOM)[:, None]
    way = jnp.concatenate([table.way[k], jnp.zeros((at.shape[0], 1), jnp.float32)], axis=-1)
    point = jnp.where(lined[:, None], table.top[k] + TAKE_OFF_ROOM * way, table.foot[k] - back * way)
    # The next tick would take it past the last place.
    due = jnp.where(run_up, (before <= pace * TICK) & (pace >= TAKE_OFF_PACE), before <= RUN_SPEED * TICK)
    jumps = takes & lined & due & ~motors.jump_held[count:]
    mine = jnp.arange(intents.move_to.shape[0]) >= count
    takes_all = jnp.zeros_like(mine).at[count:].set(takes)
    near = takes_all.at[count:].set(takes & (jnp.linalg.norm(gap[bots, k], axis=-1) <= RUN_UP))
    runs = jnp.zeros_like(mine).at[count:].set(run_up)
    slow = jnp.where((intents.speed > RUN_SPEED) | runs, jnp.float32(RUN_SPEED), intents.speed)
    return intents._replace(
        jump=intents.jump.at[count:].set(jumps),
        has_move_point=intents.has_move_point | takes_all,
        move_point=intents.move_point.at[count:].set(jnp.where(takes[:, None], point, intents.move_point[count:])),
        speed=jnp.where(near, slow, intents.speed),
        crouch=intents.crouch & ~near,
        prone=None if intents.prone is None else intents.prone & ~near,
    )


def _hook_route_intents(self: Any, batch: JaxBatch, core: State, own: State, sight: Any, tick: Any) -> IntentArrays:  # noqa: PLR0917
    """The scripted bots' intents this tick (the scripted level 0's order): go to the next area of the walk
    their policy chose (or of the route the host set, `JaxBatch.set_route`), read from the area they stand in,
    and to the goal once there. The stance and the aimed agent are the policy's orders (`TeamOrders`, in the
    policies' state `own`); with no aimed agent a bot looks at the first enemy it sees, and with none in sight to
    an enemy it lost, that hit it or that fires (`JaxBatch._turns`), else to where it last saw one or heard fire
    (`remembered_view_point`), when level 1 keeps those. A scripted bot fires
    when its policy says so (a passive opponent never does); the engagement's own rule (an enemy in sight past the
    reaction time) then decides each round."""
    s = self._players[self._learners :]
    here = batch.area_at(core["positions"][s])
    walk = core["walk"][s]
    hop = batch.walk_edge(core, s, here)
    # On a route: the last edge of it that leaves the area the bot stands in, or an area at whose centre the bot
    # counts as in this one (`mapgen.sim.countedareas`).
    edges = core["route_edges"][s]
    on_route = jnp.arange(edges.shape[-1])[None, :] < core["route_length"][s][:, None]
    leaves = ((batch._source[edges] == here[:, None]) | (batch._leaves[edges] == here[:, None])) & on_route
    last = jnp.max(jnp.where(leaves, jnp.arange(edges.shape[-1]), 0), axis=-1)
    route_hop = jnp.where(leaves.any(axis=-1), jnp.take_along_axis(edges, last[:, None], 1)[:, 0], -1)
    hop = jnp.where(walk >= 0, hop, route_hop)
    area = jnp.where(hop >= 0, batch._target[jnp.maximum(hop, 0)], core["goal"][s])
    # A bot with no walk and no route has nowhere to go: it stays where it stands, not at the centre of its area.
    idle = (walk < 0) & (core["route_length"][s] == 0)
    area = jnp.where(idle, -1, area)
    seen = sight[s] & batch._enemies[s]
    agents = core["alive"].shape[0]
    stance, aimed = jnp.zeros(agents, jnp.int32), jnp.full(agents, -1, jnp.int32)
    fires = jnp.zeros(agents, jnp.bool_)
    errors, turn_rates = jnp.zeros((agents, 3), jnp.float32), jnp.zeros(agents, jnp.float32)
    paths, hips = jnp.zeros((agents, HEAD_TICKS, 2), jnp.float32), jnp.zeros(agents, jnp.bool_)
    for team in self.scripted_teams:
        players = jnp.asarray(self.policies._players[team])
        stance = stance.at[players].set(own[f"stance.{team}"].astype(jnp.int32))
        aimed = aimed.at[players].set(own[f"aim_agent.{team}"].astype(jnp.int32))
        fires = fires.at[players].set(own[f"fire.{team}"].astype(jnp.bool_))
        if f"aim_error.{team}" in own:
            given = jnp.concatenate([jnp.ones((players.shape[0], 1)), own[f"aim_error.{team}"]], axis=1)
            errors = errors.at[players].set(given)
            turn_rates = turn_rates.at[players].set(own[f"turn_rate.{team}"])
            paths = paths.at[players].set(own[f"aim_path.{team}"])
            hips = hips.at[players].set(own[f"hip.{team}"])
    # A stock bot that aims at nobody has not recognised the enemy it sees yet, and leaves its head where it is.
    own_aim = turn_rates[s] > 0.0
    first_seen = jnp.where(seen.any(axis=-1) & ~own_aim, jnp.argmax(seen, axis=-1), -1)
    fast = batch.hurries(core)[s] if "hurry_over" in core else jnp.bool_(False)
    idles = idle_intents(s.shape[0])
    if "view_memory_tick" in core:
        point, remembered = remembered_view_point(
            jnp,
            tick,
            VIEW_MEMORY,
            seen_tick=core["view_memory_tick"],
            seen_point=core["view_memory_point"],
            heard_tick=core.get("view_heard_tick"),
            heard_point=core.get("view_heard_point"),
        )
        idles = idles._replace(has_aim_point=remembered[s], aim_point=point[s])
    if self._ladders is not None:
        # A straight walk to the area at the other end of a ladder may pass the ladder by: it walks to the foot.
        rows = (self._ladders.areas == here[:, None]) & (self._ladders.links[:, 0] == area[:, None])
        # At the other end it walks on to the area.
        rise = core["positions"][s][:, None, 2] - self._ladders.ends[:, 0, 0, 2]
        rows = rows & (area >= 0)[:, None] & (jnp.abs(rise) <= STEP_HEIGHT)
        foot = self._ladder_aims[jnp.argmax(rows, axis=-1)]
        takes = rows.any(axis=-1)
        idles = idles._replace(has_move_point=takes, move_point=jnp.where(takes[:, None], foot, 0.0))
    idles, looks_there, placed = self._places_to_look(core, own, idles, tick)
    intents = idles._replace(
        speed=jnp.where(fast, SPRINT_SPEED, idles.speed),
        # No area is -1, which as an index would read the last row.
        move_to=jnp.where(area >= 0, self.policies._ids[jnp.maximum(area, 0)], -1).astype(jnp.int32),
        crouch=stance[s] == STANCES.index("crouch"),
        prone=stance[s] == STANCES.index("prone"),
        aim_at=jnp.where(placed, -1, jnp.where(aimed[s] >= 0, aimed[s], first_seen)).astype(jnp.int32),
        fire=fires[s] | placed,
        # A look at a place has no error.
        aim_error=errors[s].at[:, 1:].set(jnp.where(looks_there[:, None], 0.0, errors[s, 1:])),
        aim_path=paths[s],
        hip=hips[s],
        turn_rate=turn_rates[s],
    )
    if "plant_request" not in core:
        return intents
    # The policies have put what these bots ask of their charge into the core already.
    asks = {"plant": core["plant_request"][s], "take_back": core["take_back_request"][s]}
    intents = jax.vmap(with_charge)(intents._replace(**asks), self._charge_places(batch, core, s))
    return intents._replace(plant=None, take_back=None, aim_error=_steady_aim(intents, intents.aim_error))


def _hook_fire_places(self: Any, own: State, agents: int) -> Any:
    """A x 3: the place each bot fires at with no enemy there, by the order of its policy, NaN for none."""
    places = jnp.full((agents, 3), jnp.nan, jnp.float32)
    for team in self.scripted_teams:
        if f"suppress_at.{team}" in own:
            places = places.at[jnp.asarray(self.policies._players[team])].set(own[f"suppress_at.{team}"])
    return places


def _hook_places_to_look(
    self: Any, core: State, own: State, idles: IntentArrays, tick: Any
) -> tuple[IntentArrays, Any, Any]:
    """The scripted bots' `idles` with the place each one turns to while it aims at nobody, which bots turn there by
    the order of their policy, and which ones fire at a place. A bot of the game follows its own rule, which its
    policy orders; `core` holds the place of any other (`turn_point`)."""
    s, agents = self._players[self._learners :], core["alive"].shape[0]
    looks, places = jnp.zeros((agents, 4), jnp.float32), self._fire_places(own, agents)
    own_rule = jnp.zeros(agents, jnp.bool_)
    for team in self.scripted_teams:
        players = jnp.asarray(self.policies._players[team])
        if f"look.{team}" in own:
            looks = looks.at[players].set(own[f"look.{team}"])
            own_rule = own_rule.at[players].set(True)
    turned = ((core["turn_until"] >= tick) & ~own_rule)[s]
    turns, placed = looks[s, 0] > 0.0, ~jnp.isnan(places[s, 0])
    # The motor turns the view along the line from the bot's feet to the point, so a place is where feet stand.
    point = jnp.select(
        [placed[:, None], turns[:, None], turned[:, None]],
        [places[s], looks[s, 1:], core["turn_point"][s]],
        idles.aim_point,
    )
    return (
        idles._replace(has_aim_point=idles.has_aim_point | turned | turns | placed, aim_point=point),
        turns,
        placed,
    )


def _hook_charge_places(batch: JaxBatch, core: State, players: Any) -> ChargePlaces:
    """Where each of `players` can plant a charge and where its own lies (`mapgen.sim.jaxexplosives`)."""
    names = ("can_plant", "plant_point", "charge_lies", "charge_point")
    return ChargePlaces(
        batch._eyes(core)[players], core["positions"][players], *(core[name][players] for name in names)
    )


def _hook_orders(self: Any, policies: State, own: State) -> Order:
    """The learners' orders this tick: level 1's intents (in the state of the `policies`), and with `pickups` its
    pickup orders."""
    given = []
    for team in self.learned_teams:
        tree = self.policies._tree[team]
        leaves = [policies[f"state.{team}.{k}"] for k in range(tree.num_leaves)]
        given.append(jax.tree_util.tree_unflatten(tree, leaves).order)
    order = jax.tree.map(lambda *teams: jnp.concatenate(teams), *given)
    pickup = (own[PICKUP_HAS], own[PICKUP_POINT], own[PICKUP_KIND]) if self.pickups else None
    orders: Order = jax.vmap(_order_of)(order, pickup)
    if not self.sights:
        return orders._replace(sights=None)
    return orders if orders.sights is not None else orders._replace(sights=sights_wanted(orders))


def _hook_with_charges(self: Any, batch: JaxBatch, core: State, orders: Order) -> Order:
    """`orders` with the aim and the move of an order to plant a charge or to take one back (`with_charge`). Where
    that is comes from the explosives (`mapgen.sim.jaxexplosives`), as each bot itself sees it."""
    if "plant_point" not in core:
        return orders
    return jax.vmap(with_charge)(orders, self._charge_places(batch, core, self._players[: self._learners]))


def _hook_scripted_pickups(  # noqa: PLR0917
    self: Any, core: State, mine: dict[str, Any], own: State, intents: IntentArrays, now: Any
) -> tuple[State, dict[str, Any], IntentArrays]:
    """The scripted bots' pickup orders carried out (`scripted_pickup`), when they have any: the core with their
    presses, the state of their search and their intents."""
    if "search" not in mine:
        return core, {}, intents
    p = self._players
    taken = core["picked_kind"][p] if "picked_kind" in core else jnp.full(p.shape[0], -1, jnp.int32)
    hands = _Hand(jnp.broadcast_to(now, p.shape), core["positions"][p], taken)
    pickup = own[PICKUP_HAS], own[PICKUP_POINT], own[PICKUP_KIND]
    search, intents = jax.vmap(scripted_pickup)(mine["search"], intents, pickup, hands)
    live = core["alive"][p] & ~core["round_over"]
    core = {**core, "use_press": core["use_press"].at[p].set(intents.use & live)}
    return core, {"search": search}, intents


def _hook_fall(
    self: Any,
    before: Any,
    floor: Any,
    placed: Any,
    mine: dict[str, Any],
    *,
    climb_link: Any,
    live: Any,
    air: tuple[Any, jumping.Flight] | None = None,
) -> tuple[Any, Any, Any]:
    """The learners' places `placed` (the hull move and the ladders) with the height of level 0's fall
    (`hullfield.fall_step`) for a bot that started at height `before` over the ground `floor`, and the new
    fall speed and the landing speed of each bot (0 when it did not land). With `air` (who flies, and the
    flight of each bot to its place, `_flight`) a bot that flies has the height of its flight. A dead bot
    and a bot on a ladder is not in the air, and with no hull field only a bot that jumped is."""
    height, speed, landed = fall_step(before, mine["fall_speed"], floor, jnp.float32(TICK))
    grounded = (mine["climb_link"] >= 0) | (climb_link >= 0) | ~live
    if self._walls is None:
        grounded = jnp.ones_like(grounded) if air is None else grounded | ~air[0]
    if air is not None:
        flies, flight = air
        height = jnp.where(flies, flight.position[:, 2], height)
        speed, landed = jnp.where(flies, flight.speed, speed), jnp.where(flies, flight.landed, landed)
    held = jnp.where(grounded, placed[:, 2], height)
    return (
        placed.at[:, 2].set(held),
        jnp.where(grounded, 0.0, speed),
        jnp.where(grounded, 0.0, landed),
    )


def _hook_flight(  # noqa: PLR0917
    self: Any, batch: JaxBatch, start: Any, end: Any, stance: Any, speed: Any, up: Any, head: Any, gone: Any = None
) -> jumping.Flight:
    """The tick in the air of every bot, whether it is in the air or not, from `start` toward `end`: level 0's
    flight (`mapgen.sim.jumping.fly`). `up`: the bots that jump in this tick. `head`: the floor each bot has besides
    the map's. `gone`: the breakables that are broken, which stop nobody. On a map without a hull field the nav
    areas are the floors: there a bot rises, and goes on to its end only when its feet are over the area there."""
    height = jnp.asarray(STANCE_HEIGHTS, jnp.float32)[stance]
    if self._walls is not None:
        grid = self._walls.passage
        result: jumping.Flight = jax.vmap(lambda a, b, v, u, h, on: jumping.fly(grid, a, b, v, u, h, TICK, head=on))(
            start, end, speed, up, height, head
        )
        if gone is None:
            return result
        table, walked = batch._breaking, (grid[:2], grid[2])
        ways = (start, end, speed, up, height, jnp.full(speed.shape, TICK, jnp.float32), head)
        opened: jumping.Flight = jax.vmap(lambda way, whole: breakage.fly(table, 0, gone, walked, way, whole))(
            ways, result
        )
        return opened
    before = jnp.maximum(self._nav_floor(batch, start[:, :2], start[:, 2]), head)
    z, fall, landed = jumping.air_step(start[:, 2], speed, before, jnp.inf, up, jnp.float32(TICK))
    after = self._nav_floor(batch, end[:, :2], z)
    # The place over the end is free when an area lies under it and none lies between the feet and the start.
    passes = jnp.isfinite(after) & ~self._nav_wall(batch, end[:, :2], start[:, 2], z)
    xy = jnp.where(passes[:, None], end[:, :2], start[:, :2])
    floor = jnp.where(passes, after, before)
    return jumping.Flight(jnp.concatenate([xy, z[:, None]], axis=-1), fall, landed, floor)


def _hook_nav_over(batch: JaxBatch, xy: Any, z: Any) -> tuple[Any, Any]:
    """P x A: whether each point lies in each area (between two areas: in the nearest one), and the area's height
    there."""
    rects = batch._rects[None]
    inside = ((xy[:, None] >= rects[..., :2] - ON_AREA) & (xy[:, None] <= rects[..., 2:] + ON_AREA)).all(axis=-1)
    every = jnp.arange(batch._rects.shape[0])
    inside = inside & (every < batch._real_areas)
    nearest = every[None] == batch.area_at(jnp.concatenate([xy, z[:, None]], axis=-1))[:, None]
    return jnp.where(inside.any(axis=-1, keepdims=True), inside, nearest), batch._height_at(every[None], xy[:, None])


def _hook_nav_floor(self: Any, batch: JaxBatch, xy: Any, z: Any) -> Any:
    """The highest area under feet at `z` (P), -infinity with none."""
    inside, heights = self._nav_over(batch, xy, z)
    return jnp.max(jnp.where(inside & (heights <= z[:, None] + ON_AREA), heights, -jnp.inf), axis=-1)


def _hook_nav_wall(self: Any, batch: JaxBatch, xy: Any, low: Any, z: Any) -> Any:
    """Whether an area at `xy` lies higher than the feet (`z`) and up to a jump over where they were (`low`): the
    side of a ledge the bot is not over yet."""
    inside, heights = self._nav_over(batch, xy, z)
    side = (heights > z[:, None] + ON_AREA) & (heights <= low[:, None] + JUMP_HEIGHT)
    return (inside & side).any(axis=-1)


def _hook_land(self: Any, core: State, landed: Any, live: Any, values: PlayValues = GAME_VALUES) -> State:
    """`core` with each live learner's landing (at speed `landed`, 0: none) paid for: the health it costs like
    any other damage (`jumping.fall_damage`), and a death when none is left."""
    lost = jnp.where(live, jumping.fall_damage(landed, values), 0.0)
    health = jnp.maximum(core["health"].at[self._players].add(-lost), 0.0)
    pain = core["pain_fall"].at[self._players].set(lost > 0.0)
    return {**core, "health": health, "alive": core["alive"] & (health > 0.0), "pain_fall": pain}


def _hook_punched(  # noqa: PLR0917 - the pieces of one bot's step
    self: Any,
    core: State,
    mine: dict[str, Any],
    landed: Any,
    live: Any,
    key: Any,
    jumped: Any,
    up: Any,
    values: PlayValues = GAME_VALUES,
) -> Any:
    """The learners' view punch after this step (`mapgen.sim.viewpunch`): the landing of this step (steeper after a
    jump, `jumped`), its take-off (`up`) and the hits that the engagement and the explosives wrote since the last
    one. A bot that is not alive has none."""
    count, learners = self._learners, self._players[: self._learners]
    struck = viewpunch.strongest(core["bullet_punch"][learners], core["blast_punch"][learners])
    side = jax.random.uniform(jax.random.fold_in(key, PUNCH_STREAM), (count,), minval=-1.0, maxval=1.0)
    struck = jnp.where(core["respawned"][learners], jnp.nan, struck)
    if self.jumping:
        added = jnp.where(up[:count, None], jnp.asarray(jumping.TAKE_OFF_PUNCH, jnp.float32), 0.0)
        punch = jax.vmap(
            lambda p, fall, s, hit, jump, add: viewpunch.step(
                p, TICK, landed=fall, side=s, struck=hit, jumped=jump, added=add, values=values
            )
        )(mine["view_punch"], landed, side, struck, jumped[:count], added)
    else:
        punch = jax.vmap(
            lambda p, fall, s, hit: viewpunch.step(p, TICK, landed=fall, side=s, struck=hit, values=values)
        )(mine["view_punch"], landed, side, struck)
    return jnp.where(live[:, None], punch, 0.0)


def _hook_next_links(self: Any, batch: JaxBatch, positions: Any, move_to: Any) -> Any:
    """P x `NEXT_LINK_FEATURES`: the next link of each learner's route, from the area it stands in to the area
    its order walks to next (`move_to`, an area id; -1: none), by `level0io.next_link_input`. The link is a
    ladder when a ladder edge joins the two areas; its foot and top are the edge's climb points. Those of a jump
    link are the last place on the ground before the jump and the first after it."""
    ids = whole(self.policies._ids, -1)
    there_hit = (ids[None, :] == move_to[:, None]) & (move_to[:, None] >= 0)
    there = jnp.argmax(there_hit, axis=-1)
    here = batch.area_at(positions)
    centers = batch._centers
    source, target = whole(batch._source, -1), whole(batch._target, -1)
    joins = (source[None, :] == here[:, None]) & (target[None, :] == there[:, None])
    joins = joins & whole(batch._ladder, False)[None, :]
    edge = jnp.argmax(joins, axis=-1)
    ends = jnp.where(joins.any(axis=-1)[:, None, None], batch._points[edge][:, 1:3], jnp.nan)
    has_next = there_hit.any(axis=-1) & (here != there)
    jumps = jnp.zeros(here.shape, jnp.bool_)
    if self._jumps is not None:
        table = self._jumps
        rows = (table.source[None] == here[:, None]) & (table.target[None] == there[:, None])
        jumps, k = rows.any(axis=-1), jnp.argmax(rows, axis=-1)
        ends = jnp.where(jumps[:, None, None], jnp.stack([table.foot[k], table.top[k]], axis=1), ends)
    return jax.vmap(next_link_input)(positions, centers[here], centers[there], ends, has_next, jumps)


def _hook_with_move_points(
    self: Any, batch: JaxBatch, orders: Order, positions: Any, kept: tuple[Any, Any]
) -> tuple[Order, tuple[Any, Any]]:
    """`orders` as level 0 reads them: level 0 trained on orders with a move point, so an area order gets the
    point of that area's centre. An order for the area that the bot stood in when the order began is one to stay.
    `kept`: the area of each bot's last order and whether it stayed; returned as it is after this tick."""
    last, stayed = kept
    here = self.policies._ids[batch.area_at(positions)]
    stays = jnp.where(orders.move_to == last, stayed, orders.move_to == here)
    at = (whole(self.policies._ids, -1)[None, :] == orders.move_to[:, None]) & (orders.move_to[:, None] >= 0)
    read = with_area_move_point(orders, batch._centers[jnp.argmax(at, axis=-1)], at.any(axis=-1), stays)
    return read, (orders.move_to.astype(jnp.int32), stays)


def _hook_sightings(  # noqa: PLR0917 - the pieces of the learners' step
    self: Any, inputs: Level0Input, kept: tuple[Any, Any, Any], core: State, sight: Any, aim_at: Any, lag: Any
) -> tuple[Level0Input, tuple[Any, Any, Any]]:
    """`inputs` with the target each learner's order names (`aim_at`, an agent; -1: none) as the learner itself
    sees it, and its sightings after this tick (`kept`: which agent they are of, their times and places), by level
    0's own rule (`level0io.see`): in sight now, and where it was the learner's tracking lag ago. A learner sent to
    another target has no sighting of it yet."""
    agent, times, points = kept
    named = jnp.maximum(aim_at, 0)
    learners = self._players[: self._learners]
    seen = (aim_at >= 0) & sight[learners, named] & core["alive"][named]
    times = jnp.where((agent == aim_at)[:, None], times, jnp.nan)
    times, points = jax.vmap(see)(times, points, seen, inputs.now, core["positions"][named])
    place = jax.vmap(lagged_point)(times, points, inputs.now - lag)
    place = jnp.where(seen[:, None], place, inputs.position)
    return inputs._replace(target_in_sight=seen, target_seen=place), (aim_at.astype(jnp.int32), times, points)


def _hook_reloads(self: Any, core: State, hands: Any) -> Any:
    """Which bots reload: the gun of the engagement, or a learner its launcher (`mapgen.sim.level0launcher`)."""
    reloading = core["reloading"][self._players]
    if hands is None:
        return reloading
    return reloading.at[: self._learners].set(reloading[: self._learners] | hands.reloading)


def _hook_hands(self: Any, core: State, hands: Any, orders: Order, live: Any, now: Any) -> tuple[Any, Order, Any]:  # noqa: PLR0917
    """The learners' launchers at this step, their orders as level 0 reads them, and the area of each launcher
    order (-1: none). With no launcher in play the orders stay as they are."""
    if self.launcher is None:
        return hands, orders, None
    p = self._players[: self._learners]
    asked = live & (orders.throw_kind == level0launcher.LAUNCHER) & (orders.throw_area >= 0)
    area = jnp.where(asked, orders.throw_area, -1)
    held = core["explosive_count"][p, level0launcher.LAUNCHER]
    free = core["hands_free_at"][p] <= now
    gun = self._guns_in_hand(core)
    away = self._holsters[gun] if self.gun_catalogue else jnp.float32(0.0)
    times, launcher = self.launcher, None
    if "kit_launcher" in core:
        # Each bot has the times of the launcher in its kit.
        launcher, under = launcher_in_use(core, p, held)
        row = level0launcher.hands_on(hands, launcher)
        times = level0launcher.Times(*(cell[row] for cell in self._kit_times))
        # One under a gun comes out only with that gun in the hands.
        host = jnp.take_along_axis(core["kit_guns"][p], core["kit_under"][p, 2:], axis=1)[:, 0]
        asked = asked & (~under | (gun == host))
    # Putting a weapon away takes the bot team as long as anyone; taking one out does not.
    times = times._replace(take_out=times.take_out / self._learner_deploy)
    hands = level0launcher.step(
        hands, times, wants=asked, held=held, free=free, now=now, holster=away, launcher=launcher
    )
    return hands, level0launcher.carried_out(orders, hands, now), area


def _hook_draw_included(self: Any, core: State, hands: Any) -> Any:
    """The seconds of each learner's gun draw that the put-away time of its launcher already holds."""
    if "kit_launcher" not in core or not self.gun_catalogue:
        return jnp.float32(0.0)
    return jnp.where(self._kit_times.separate[hands.launcher], 0.0, self._draws[self._guns_in_hand(core)])


def _hook_launch(  # noqa: PLR0917 - what a shot of the launcher needs
    self: Any, core: State, hands: Any, area: Any, pressed: Any, now: Any, beside: Any = None
) -> State:
    """`core` with the learners' launcher shots: a press of fire with the launcher ready sends the round along the
    view, turned by `beside` (yaw and pitch: where the launcher points), in this tick. Until the launcher
    is away the gun is not in the hands."""
    if hands is None:
        return core
    p = self._players[: self._learners]
    fires = pressed & level0launcher.ready(hands, now) & (area >= 0)
    kind, target = core["throw_request_kind"], core["throw_request_area"]
    aim = core["view"][p] if beside is None else core["view"][p] + beside
    line = jnp.where(hands.out[:, None], level0launcher.view_direction(aim), jnp.nan)
    busy = level0launcher.busy(hands, now)
    return {
        **core,
        "throw_request_kind": kind.at[p].set(jnp.where(fires, level0launcher.LAUNCHER, kind[p])),
        "throw_request_area": target.at[p].set(jnp.where(fires, area, target[p])),
        "launch_direction": core["launch_direction"].at[p].set(line.astype(jnp.float32)),
        "hands_free_at": core["hands_free_at"]
        .at[p]
        .set(level0launcher.hands_free_at(hands, core["hands_free_at"][p], now, self._draw_included(core, hands))),
        "fire_hold": core["fire_hold"].at[p].set(core["fire_hold"][p] | busy),
    }


def _hook_habits_of(core: State, learners: Any) -> dict[str, Any]:
    """The habits of the learners that their level 0 reads (`mapgen.sim.level0io.SKILLS`), 1 in a batch without."""
    names = [name for name in level0io.SKILLS if name in habits.HABITS]
    return {name: jnp.broadcast_to(habits.of(core, name), core["alive"].shape)[learners] for name in names}


def _hook_launcher_inputs(self: Any, inputs: Level0Input, hands: Any, now: Any, core: State) -> Level0Input:
    """`inputs` with what the bot knows of its launcher, for a network that reads it: whether it is out and whether
    a switch is under way, and with it out its round, its reload and its stat vector in place of the gun's. A bot
    with no launcher in play reads the zeros of a gun episode of level 0's launcher mix."""
    if not self.switches.launcher:
        return inputs
    if hands is None:
        away = jnp.zeros(jnp.shape(inputs.reloading), jnp.bool_)
        return inputs._replace(launcher_out=away, launcher_switching=away)
    loaded = jnp.where(hands.reloading | hands.empty, 0.0, 1.0)
    vector = inputs.own_weapon
    if vector is not None and self.launcher_vector is not None:
        held = self.launcher_vector
        if "kit_launcher" in core:
            held = self._kit_vectors[hands.launcher]
        vector = jnp.where(hands.out[:, None], held, vector)
    return inputs._replace(
        launcher_out=hands.out,
        launcher_switching=(hands.until > now) & ~hands.reloading,
        ammo_estimate=jnp.where(hands.out, loaded, inputs.ammo_estimate),
        reloading=jnp.where(hands.out, hands.reloading, inputs.reloading),
        own_weapon=vector,
    )


def _hook_route_inputs(self: Any, inputs: Level0Input, batch: JaxBatch, positions: Any, orders: Any) -> Level0Input:
    """`inputs` with what the learners' routes give: the next link of each order's move area (with ladders on),
    whether it is a ladder (on every map with one, as `_climb` plays them whatever the network reads), whether
    only a jump passes it, and the lookahead."""
    if self.switches.ladders or self._ladders is not None or self._jumps is not None:
        links = self._next_links(batch, positions, orders.move_to)
        if self.switches.ladders or self._ladders is not None:
            inputs = inputs._replace(ladder_ahead=links[:, 0] > 0)
        if self._jumps is not None:
            inputs = inputs._replace(jump_ahead=links[:, -1] > 0)
        if self.switches.ladders:
            inputs = inputs._replace(next_link=links)
    return inputs._replace(lookahead=self._lookaheads(batch, positions, orders.move_next))


def _hook_lookaheads(self: Any, batch: JaxBatch, positions: Any, move_next: Any) -> Any:
    """P x `LOOKAHEAD_FEATURES`: the area each learner's route goes to after its move area (`move_next`, an area
    id; -1: none) as the offset to its centre, by `level0io.lookahead_input`. Level 0's own environment gives the
    route point there, which is the same area centre."""
    ids = whole(self.policies._ids, -1)
    hit = (ids[None, :] == move_next[:, None]) & (move_next[:, None] >= 0)
    return jax.vmap(lookahead_input)(positions, batch._centers[jnp.argmax(hit, axis=-1)], hit.any(axis=-1))


def _hook_players_move(  # noqa: PLR0917 - the pieces of one bot's step
    self: Any,
    batch: JaxBatch,
    start: Any,
    target: Any,
    stance: Any,
    live: Any,
    toward: Any,
    fall_speed: Any,
    falls: Any,
    up: Any,
    flies: Any,
    gone: Any = None,
) -> tuple[Any, Any]:
    """Where each bot ends up moving from `start` toward `target`, against the map (`_hull_move`) and its enemies: a
    living bot blocks the living bots of the other teams. Also the floor each bot falls against. With a hull
    field a bot that `falls` (falling at `fall_speed`) is tested at the height of its fall, as in level 0's
    own environment (`hullfield.players_fall`); without one nobody falls (`hullfield.players_move`). A bot
    that `flies` goes where its flight takes it; `up` are the bots that jump in this tick. `gone` are the
    breakables that are broken (`JaxBatch.broken`)."""
    height = jnp.asarray(STANCE_HEIGHTS, jnp.float32)[stance]
    players = (start[None], target[None], height[None], self._teams[None], live[None])

    def world(a: Any, b: Any) -> Any:
        places = self._hull_move(batch, a[0], b[0], stance, toward, gone)
        if self.jumping:
            no_head = jnp.full(flies.shape, -jnp.inf, jnp.float32)
            end = b[0]
            if self._walls is None:
                end = jnp.concatenate([self._nav_way(batch, a[0], end, toward)[0], end[:, 2:]], axis=-1)
            air = self._flight(batch, a[0], end, stance, fall_speed, up, no_head, gone)
            height = air.position[:, 2] if self._walls is None else air.floor
            flown = jnp.concatenate([air.position[:, :2], height[:, None]], axis=-1)
            places = jnp.where(flies[:, None], flown, places)
        return places[None]

    if self._walls is None:
        moved: Any = players_move(*players, world=world)
        return moved[0], moved[0][:, 2]

    rise = jnp.where(up, -jnp.float32(jumping.TAKE_OFF_SPEED), fall_speed)

    def air_height(i: int, z: Any, floor: Any) -> Any:
        if self.jumping:
            return jumping.air_step(z, rise[None, i, None], floor, jnp.inf, False, jnp.float32(TICK))[0]
        return fall_step(z, fall_speed[None, i, None], floor, jnp.float32(TICK))[0]

    places, floors = players_fall(*players, world=world, air_height=air_height, falls=falls[None])
    return places[0], floors[0]


def _hook_nav_way(batch: JaxBatch, start: Any, target: Any, toward: Any) -> tuple[Any, Any, Any]:
    """Where on the nav areas (`on_nav`) each bot goes from `start` toward `target`, and the rectangles of the area
    it is in and of the area its route goes to."""
    under = batch._rects[jnp.where(toward >= 0, batch.area_at(start), batch.area_at(target))]
    ahead = jnp.where((toward >= 0)[:, None], batch._rects[jnp.maximum(toward, 0)], under)
    return on_nav(target[:, :2], under, ahead), under, ahead


def _hook_hull_move(  # noqa: PLR0917
    self: Any, batch: JaxBatch, start: Any, target: Any, stance: Any, toward: Any, gone: Any = None
) -> Any:
    """Where each bot ends up moving from `start` toward `target` against the map; `toward` is the index of
    the area its route goes to (-1: none)."""
    if self._walls is None:
        # No collision mesh: the bot stays on the nav areas (`on_nav`).
        xy, under, ahead = self._nav_way(batch, start, target, toward)
        area = batch.area_at(jnp.concatenate([xy, target[:, 2:]], axis=-1))
        # A bot that reaches the edge of a higher area on its route stands on it, up to the height a player jumps.
        # The nav has no edge up to a higher one but a ladder. With `jumping` on the bot stays below: only its jump
        # takes it up.
        inside = ((xy >= ahead[:, :2]) & (xy <= ahead[:, 2:])).all(axis=-1) & (toward >= 0)
        rise = batch._height_at(jnp.maximum(toward, 0), xy) - start[:, 2]
        ledge = inside & (rise > STEP_HEIGHT)
        if not self.jumping:
            area = jnp.where(ledge & (rise <= JUMP_HEIGHT), toward, area)
        else:
            xy = jnp.where(ledge[:, None], jnp.clip(xy, under[:, :2], under[:, 2:]), xy)
            area = jnp.where(ledge, batch.area_at(start), area)
        return jnp.concatenate([xy, batch._height_at(area, xy)[:, None]], axis=-1)
    # The hull moves against the collision mesh, as in level 0's own environment: it stops at a wall, climbs at
    # most a stair step and falls down a drop.
    grid = self._walls.passage
    height = jnp.asarray(STANCE_HEIGHTS, jnp.float32)[stance]
    moved = jax.vmap(lambda a, b, h: wallslide.move(grid, a, b, h))(start, target, height)
    if gone is None:
        return moved
    table, walked = batch._breaking, (grid[:2], grid[2])
    return jax.vmap(lambda a, b, h, whole: breakage.move(table, 0, gone, walked, a, b, h, whole))(
        start, target, height, moved
    )


def _hook_slides_met(  # noqa: PLR0917
    batch: JaxBatch, core: State, moved: MotorState, way: tuple[Any, Any, Any], now: Any, off: Any, live: Any
) -> tuple[MotorState, State]:
    """`moved` with the slides ended that the world ended on their `way` (the start, the wanted and the reached
    place of each bot), as in level 0's own environment, and the state of what they ran into and broke."""
    dt = jnp.float32(TICK)
    struck, state = jnp.zeros_like(off), {}
    table = batch.breaking
    if table is not None:
        taken, height = core["breaking_taken"], jnp.float32(STANCE_HEIGHTS[STANCES.index("crouch")])
        slides = live & jax.vmap(lambda motor: still_slides(motor, now))(moved)
        lost = jax.vmap(lambda a, b, c: breakage.slid_into(table, 0, taken, a, b, c, height, dt))(*way)
        lost = jnp.where(slides[:, None], lost, 0.0)
        struck = (lost > 0.0).any(axis=-1)
        state = {"breaking_taken": breakage.hurt(table, 0, taken, lost.max(axis=0), "slide")}
    met = jax.vmap(
        lambda motor, a, b, c, falls, hit: slide_met(motor, a, b, c, now, dt, falls, hit, batch.play_values)
    )(moved, *way, off, struck)
    return met, state


def _hook_eye_offset(self: Any, positions: Any, head_from: Any, moved: MotorState) -> Any:
    """A x 3: each agent's eye from where it stands (`positions`). A bot the motor drives looks from its head,
    leaned as it is and at the height of its stance; any other bot from a standing eye."""
    p = self._players
    up = jnp.array([0.0, 0.0, 1.0], jnp.float32)
    heads = head_from[p] + up * jax.vmap(eye_height)(moved)[:, None]
    return (up * jnp.float32(STAND_EYE_HEIGHT) + jnp.zeros_like(positions)).at[p].set(heads - positions[p])


def _hook_shot_error(moved: MotorState, intents: IntentArrays, learners: int) -> Any:
    """P x 2: how far (yaw and pitch, degrees) the bullets of each bot leave off its view. A learner that
    turns its own view has its aim error there, as in level 0's motor, and how far its gun points beside its view
    (the rounds of a step differ by their kicks: `_kicks`). The motor puts any other bot's error on
    its view."""
    if intents.view_change is None:
        return jnp.zeros_like(moved.error)
    turns = (jnp.arange(moved.yaw.shape[0]) < learners) & (moved.aim_kind != AIM_NONE)
    error = jnp.where(turns[:, None], moved.error, 0.0)
    return error if moved.gun is None else error + moved.gun.off


def _hook_mates_of_stock_bots(self: Any, batch: JaxBatch, players: Any) -> Any:
    """Which agents push the move of each player (`mapgen.sim.keepapart`): the teammates of the game's own bots.
    None without such a bot."""
    stock = [t for t, moves in getattr(self.policies, "movements", {}).items() if moves == "stock_bot"]
    team, players = np.asarray(batch.team), np.asarray(players)
    mates = (team[players][:, None] == team[None]) & (players[:, None] != np.arange(team.size))
    return jnp.asarray(mates & np.isin(team[players], stock)[:, None]) if stock else None


def _hook_kept_apart(  # noqa: PLR0917 - the walk of each player
    self: Any, intents: IntentArrays, positions: Any, walk_to: Any, has_walk: Any, present: Any, climbs: Any
) -> tuple[IntentArrays, Any]:
    """The intents and walk points with the stock bots pushed away from their teammates."""
    if self._stock_mates is None:
        return intents, walk_to
    at, live = positions[self._players], present[self._players]
    pushes = push_of(at, positions, self._stock_mates & present)
    speed = jnp.where(jnp.isnan(intents.speed), RUN_SPEED, intents.speed)
    return pushed(intents, at, walk_to, has_walk, jnp.where((live & ~climbs)[:, None], pushes, 0.0), speed, TICK)


def _hook_still_reacts(moved: MotorState, intents: IntentArrays, now: Any, learners: int) -> Any:
    """P: whether each bot aims at a player that it has not had its reaction time on. The motor has not turned its
    view yet, nor put the aim error of this target on it, so a round would leave by a view that it never aimed.
    As in level 0's motor, no such round is meant for the target. A learner pulls its own trigger, and its aim error
    is on its rounds. A stock bot waited before it chose its target."""
    waits = (moved.aim_kind == AIM_AGENT) & ~has_reacted(now, moved.aim_since, moved.reaction_time)
    waits = waits & (jnp.arange(waits.shape[0]) >= learners)
    return waits if intents.turn_rate is None else waits & (intents.turn_rate <= 0.0)


def _hook_points_there(moved: MotorState, intents: IntentArrays) -> Any:
    """P: whether each bot was told a place to aim at (and no player) and its view is within `SUPPRESS_WIDE` units
    of the line it should aim along there, its given error (yaw and pitch, degrees) included."""
    yaw, pitch = jax.vmap(look_at)(moved.position, intents.aim_point)
    line = jnp.stack([yaw, pitch], axis=-1)
    if intents.aim_error is not None:
        line = line + jnp.where(intents.aim_error[:, :1] > 0, intents.aim_error[:, 1:], 0.0)
    off = (jnp.stack([moved.yaw, moved.pitch], axis=-1) - line + 180.0) % 360.0 - 180.0
    wide = jnp.radians(jnp.linalg.norm(off, axis=-1)) * jnp.linalg.norm(intents.aim_point - moved.position, axis=-1)
    return intents.has_aim_point & (intents.aim_at < 0) & (wide <= SUPPRESS_WIDE)


def _hook_taught(self: Any, intents: IntentArrays) -> IntentArrays:
    """Level 0's intents with what its switches leave out taken out, as its own environment does: no lean
    without the lean switch (an intent with no lean asks for none with it), no jump without `jumping`, and no slide
    without `slides`."""
    if not self.switches.lean:
        intents = intents._replace(lean=None)
    elif intents.lean is None:
        intents = intents._replace(lean=jnp.zeros(intents.fire.shape, jnp.int32))
    if not self.jumping:
        intents = intents._replace(jump=None)
    elif intents.jump is None:
        intents = intents._replace(jump=jnp.zeros(intents.fire.shape, jnp.bool_))
    if not self._gun_aim:
        intents = intents._replace(breath=None)
    elif intents.breath is None:
        intents = intents._replace(breath=jnp.zeros(intents.fire.shape, jnp.bool_))
    slides = jnp.bool_(self.slides)
    return intents._replace(slide=intents.slide & slides, slide_off=jnp.broadcast_to(~slides, jnp.shape(intents.slide)))


def _hook_no_throw_runs(self: Any, core: State, hands: Any, now: Any) -> Any:
    """Which bots may jump: nobody jumps while a throw runs. A launcher in a learner's hands is no throw, as in
    level 0's own launcher episodes."""
    free = core["hands_free_at"][self._players] <= now
    if hands is None:
        return free
    return free.at[: self._learners].set(free[: self._learners] | level0launcher.busy(hands, now))


def _hook_bipod_in_hand(self: Any, core: State, intents: IntentArrays, hands: Any, now: Any) -> IntentArrays:
    """The intents with the bipod order only for a bot that holds a weapon with one: a learner whose gun in hand
    has a bipod, with no launcher in its hands. A deployed bipod whose order this drops folds."""
    if intents.bipod is None or self.recoil_tables is None:
        return intents
    has = jnp.asarray(self._recoil_in_hand(core).has_bipod, jnp.bool_)
    has = has if hands is None else has & ~level0launcher.busy(hands, now)
    held = jnp.zeros(intents.fire.shape, jnp.bool_).at[: self._learners].set(has)
    return intents._replace(bipod=jnp.asarray(intents.bipod, jnp.bool_) & held)


def _hook_body_fits(self: Any, batch: JaxBatch, motors: MotorState, gone: Any) -> Any:
    """The stances each bot's body fits in where it is (`hullfield.body_fits`), with the breakables `gone` out of
    the way; None with no hull field or no stance state, where nothing is checked."""
    if motors.stance is None or self._walls is None:
        return None
    grid = self._walls.passage
    fits = jax.vmap(lambda at: body_fits(grid, at))(motors.position)
    if gone is None:
        return fits
    table, walked = batch._breaking, (grid[:2], grid[2])
    return jax.vmap(lambda at, whole: breakage.stances(table, 0, gone, walked, at, whole))(motors.position, fits)


def _hook_sights_asked(self: Any, intents: IntentArrays) -> IntentArrays:
    """The intents of all bots with who raises its sights: a learner by its order, a scripted bot by the rule."""
    if not self.sights:
        return intents._replace(sights=None)
    rule = sights_wanted(intents)
    rule = rule if intents.hip is None else rule & ~intents.hip
    if intents.sights is None:
        return intents._replace(sights=rule)
    return intents._replace(sights=jnp.where(jnp.arange(rule.shape[0]) < self._learners, intents.sights, rule))


def _hook_sights_state(self: Any, shape: tuple[int, ...]) -> dict[str, Any]:
    """The batch's state of the sights. The engagement writes how long those of the gun in each agent's hands take
    to go up and to come down (0: it has none), and the motor how far they are up."""
    if not self.sights:
        return {}
    return {"sights_seconds": np.zeros((*shape, 2), np.float32), "sights": np.zeros(shape, np.float32)}


def _hook_drawn_state(self: Any, shape: tuple[int, int]) -> dict[str, Any]:
    """The gun in each bot's hands at the last step (-1: none yet) and the time from which it is drawn."""
    return {"drawn": (np.full(shape, -1, np.int32), np.zeros(shape, np.float32))} if self.sights else {}


def _hook_sights_ready(
    self: Any, core: State, mine: dict[str, Any], motors: MotorState, now: Any
) -> tuple[MotorState, dict[str, Any], Any]:
    """The motors, the new `drawn` leaves (by name) and whether the gun in each bot's hands can have its
    sights up: it has some, and is not reloaded, racked or drawn, and no hand throws. A bot that takes another gun
    starts with its sights down. The motors as they are without the switch."""
    if not self.sights:
        return motors, {}, None
    p, (row, ready_at) = self._players, mine["drawn"]
    held = core["gun_row"][p] if "gun_row" in core else row
    changes = held != row
    ready_at = jnp.where(changes & (row >= 0), now + core["draw_seconds"][p], ready_at).astype(jnp.float32)
    ready = (core["sights_seconds"][p, 0] > 0.0) & ~core["reloading"][p] & ~core["racking"][p]
    ready = ready & (now >= ready_at - SLACK)
    if "hands_free_at" in core:
        ready = ready & (now >= core["hands_free_at"][p] - SLACK)
    motors = motors._replace(sights=jnp.where(changes, 0.0, motors.sights))
    return motors, {"drawn": (held.astype(jnp.int32), ready_at)}, ready


def _hook_bipod_seconds(self: Any, core: State) -> Any:
    """P x 2: how long the bipod of the gun in each bot's hands takes to go down and to come up. A learner that
    takes a gun without one puts the first gun away with the bipod as it is, so that change takes no time."""
    seconds = jnp.zeros((len(self._players), 2), jnp.float32)
    if self.recoil_tables is None:
        return seconds
    return seconds.at[: self._learners].set(self._recoil_in_hand(core).bipod_seconds)


def _hook_bipod_surface(self: Any, core: State, motors: MotorState, intents: IntentArrays) -> Any:
    """Whether each bot can deploy a bipod where it stands, and its eye height then (`mapgen.sim.bipod.deploy`):
    only a learner with a bipod weapon, on a hull field."""
    players = motors.yaw.shape[0]
    if motors.bipod_stance is None or self._walls is None:
        return jnp.zeros(players, jnp.bool_), jnp.full(players, STAND_EYE_HEIGHT, jnp.float32)
    grid = self._walls.sight_grid()
    prone = jnp.zeros(players, jnp.bool_) if intents.prone is None else intents.prone
    can, eye = jax.vmap(lambda at, yaw, down: bipod.deploy(grid, at, yaw, down))(motors.position, motors.yaw, prone)
    has = jnp.zeros(players, jnp.bool_).at[: self._learners].set(self._recoil_in_hand(core).has_bipod)
    return can & has, eye


def _hook_lean_blocked(self: Any, motors: MotorState, intents: IntentArrays) -> Any:
    """Whether a wall beside each bot stops the lean it asks for (False without a lean switch or a hull field)."""
    if motors.lean is None or intents.lean is None or self._walls is None:
        return jnp.zeros(motors.yaw.shape[0], jnp.bool_)
    grid = (self._walls.floors, self._walls.free, self._walls.origin)
    return jax.vmap(lambda m, lean, low: leaning.blocked(grid, m, eye_height(m), lean, low))(
        motors, intents.lean, intents.crouch
    )


def _hook_wall_ahead(self: Any, motors: MotorState, length: Any, table: Any = None, core: State | None = None) -> Any:
    """Whether a wall of the sight field is within the weapon's reach of each learner's eye along its view
    (False without the weapon-lowering switch or a hull field). `length` is what the upgrades of each held gun
    add to that reach. Where something of `table` (what breaks on the map) broke in `core`, there is no wall."""
    count = motors.yaw.shape[0]
    if motors.weapon_ready_at is None or self._walls is None:
        return jnp.zeros(count, jnp.bool_)
    grid = self._walls.sight_grid()
    reaches = jnp.float32(self.switches.weapon_reach + WEAPON_HALF_WIDTH) + length

    def ahead(motor: MotorState, reach: Any) -> Any:
        yaw, pitch = jnp.radians(motor.yaw), jnp.radians(motor.pitch)
        direction = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)])
        eye = motor.position + jnp.array([0.0, 0.0, 1.0]) * eye_height(motor)
        end = eye + direction * reach
        past = core is not None and breakage.past_boards(table, 0, core.get("breaking_taken"), eye, end, grid)
        return ~line_clear(grid, eye, end) & ~jnp.asarray(past)

    return jax.vmap(ahead)(motors, reaches)


def _hook_renewed_hands(mine: dict[str, Any], back: Any) -> dict[str, Any]:
    """The learners' launchers (none in play: nothing), away for a bot that came back to life."""
    if "hands" not in mine:
        return {}
    hands = jax.tree.map(lambda leaf: jnp.where(back, jnp.zeros_like(leaf), leaf), mine["hands"])
    return {"hands": hands}


def _hook_renew(self: Any, mine: dict[str, Any], back: Any, positions: Any, facing: Any = 0.0) -> dict[str, Any]:
    """A bot that came back to life starts over: a fresh motor where it stands, with its first view
    `facing`, no memory, no order on its way.
    `back`: the batch's mark of the new lives (``respawned``), also for a bot that died and came back within
    one tick."""
    motor0, carry0, queue0 = self._fresh
    motor0 = motor0._replace(position=positions, yaw=motor0.yaw * 0.0 + facing)

    def renew_of(came_back: Any) -> Callable[[Any, Any], Any]:
        def renew(fresh: Any, old: Any) -> Any:
            fresh = jnp.reshape(jnp.asarray(fresh), old.shape)
            return jnp.where(jnp.reshape(came_back, (-1,) + (1,) * (old.ndim - 1)), fresh, old)

        return renew

    renew, renew_learner = renew_of(back), renew_of(back[: self._learners])

    return {
        **mine,
        "climb_link": jnp.where(back, -1, mine["climb_link"]),
        "climb_time": jnp.where(back, 0, mine["climb_time"]),
        "fall_speed": jnp.where(back, 0.0, mine["fall_speed"]),
        "sighted": jnp.where(back[: self._learners], -1, mine["sighted"]),
        "ordered_to": jnp.where(back[: self._learners], -1, mine["ordered_to"]),
        **self._renewed_hands(mine, back[: self._learners]),
        "ray_age": jnp.where(back[: self._learners], 0, mine["ray_age"]),
        "view_punch": jnp.where(back[: self._learners, None], 0.0, mine["view_punch"]),
        "guard": jax.tree.map(
            lambda fresh, old: jnp.where(back[self._learners :], fresh, old),
            guard_state(back.shape[0] - self._learners),
            mine["guard"],
        ),
        "motor": jax.tree.map(renew, motor0, mine["motor"]),
        "carry": jax.tree.map(renew_learner, carry0, mine["carry"]),
        **(
            {}
            if "recoil" not in mine
            else {"recoil": jax.tree.map(renew_learner, _stack(_one_recoil(), 1, self._learners), mine["recoil"])}
        ),
        "queue": jax.tree.map(renew_learner, queue0, mine["queue"]),
        "script_queue": jax.tree.map(renew_of(back[self._learners :]), self._fresh_script, mine["script_queue"]),
        **(
            {}
            if "search" not in mine
            else {"search": mine["search"]._replace(pickup_status=jnp.where(back, PICKUP_NONE, mine["search"][0]))}
        ),
    }


def _hook_requests(  # noqa: PLR0917
    self: Any, core: State, own: State, intents: IntentArrays, live: Any, tick: Any
) -> tuple[State, State]:
    """The learners' reload, throw, use and aim requests and their team orders, from what level 0 carries out
    (after the latency and the conflict rules), never from level 1's order itself. A request is made at a
    decision step, as the policies make theirs."""
    p = self._players[: self._learners]
    orders = command(intents._replace(move_to=jnp.full_like(intents.move_to, -1)), requests=True)
    decide = tick % self.policies._every == 0
    reload = orders.reload & live
    kind = jnp.where(live, orders.throw_kind, -1).astype(jnp.int32)
    area = jnp.where(live, orders.throw_area, -1).astype(jnp.int32)
    burst, semi = fire_flags(intents.fire_mode)
    plants = jnp.zeros_like(live) if orders.plant is None else orders.plant & live
    core = {
        **core,
        "fire_burst": core["fire_burst"].at[p].set(burst & live),
        "fire_semi": core["fire_semi"].at[p].set(semi & live),
        "reload_request": core["reload_request"].at[p].set(decide & reload),
        "reload_cancel": core["reload_cancel"].at[p].set(decide & ((kind >= 0) | plants)),
        "throw_request_kind": core["throw_request_kind"].at[p].set(jnp.where(decide, kind, -1)),
        "throw_request_area": core["throw_request_area"].at[p].set(jnp.where(decide, area, -1)),
    }
    if intents.sights is not None and "aim_held" in core:
        core["aim_held"] = core["aim_held"].at[p].set(intents.sights & live)
    if intents.use is not None and "use_press" in core:
        # The engagement takes the item in the tick of the press (`mapgen.sim.jaxdrops.play_tick`).
        core["use_press"] = core["use_press"].at[p].set(intents.use & live)
    if "detonate_request" in core and orders.detonate is not None:
        core["detonate_request"] = core["detonate_request"].at[p].set(decide & orders.detonate & live)
    if "plant_request" in core and orders.plant is not None and orders.take_back is not None:
        # Both are buttons that stay down while the order stands, so they are not bound to a decision.
        core["plant_request"] = core["plant_request"].at[p].set(plants)
        core["take_back_request"] = core["take_back_request"].at[p].set(orders.take_back & live)
    if orders.switch_to is not None:
        core["switch_to"] = core["switch_to"].at[p].set(jnp.where(decide & live, orders.switch_to, -1))
    if "aim_request" in core and orders.aim_group is not None:
        aim = jnp.where(decide, orders.aim_group.astype(jnp.int32), core["aim_request"][p])
        core["aim_request"] = core["aim_request"].at[p].set(aim)
    own = dict(own)
    for field in TeamOrders._fields:
        value = getattr(orders, field)
        for team, rows in self.team_rows.items():
            if value is not None and f"{field}.{team}" in own:
                own[f"{field}.{team}"] = value[rows].astype(own[f"{field}.{team}"].dtype)
    return core, own
