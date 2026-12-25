"""Level 1's live grenades and voices, as functions on the device: which grenades a player sees now, and the sounds it
heard (landings, launcher rounds, shouts, deaths, windows that break).

What a player may know is said in `mapgen.sim.grenadeperception` and `mapgen.sim.voiceperception`. `listen` plays one
tick for all rounds at once and goes with what it remembers: entries `heard.*`, `voice.*` and `known.*`
(`mapgen.sim.level1known`: the explosives that lie somewhere) of the memory (`mapgen.sim.level1memory`), rounds first.
`reading` is what goes into the observation.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import deafness, floorsight, level1known, level1senses, level1sight
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import C4, GONE_OFF, PENDING, SMOKE
from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS
from mapgen.sim.fireperception import BEARING_NOISE, DISTANCE_NOISE
from mapgen.sim.grenadeperception import SLOTS
from mapgen.sim.jaxdrops import GRENADE as GRENADE_ITEM
from mapgen.sim.jaxexplosives import NO_CHARGE
from mapgen.sim.launcher_flight import area_under
from mapgen.sim.sightfield import RISE
from mapgen.sim.voiceperception import GATE_SECONDS, GRENADE, RELOAD, TRIGGERS

# The tick of an empty row of heard sounds: older than any tick a row can be read at. Not the least integer, so that
# its negative still fits.
NEVER: Final = int(np.iinfo(np.int32).min // 2)
# The death count before the first record: nobody can have died since.
_ALL_DEATHS: Final = int(np.iinfo(np.int32).max)
GRENADE_LOOK_STREAM: Final = 0x10_000F
LAUNCHER_LOOK_STREAM: Final = 0x10_0010
KNOWN_LOOK_STREAM: Final = 0x10_0017
CHARGE_LOOK_STREAM: Final = 0x10_0013
# The entries of the explosives' state that are read (those of a stage that has them).
OWN_KEYS: Final = (
    *("command_kind", "command_state", "command_agent", "command_target", "command_tick", "blast_tick"),
    *("land_release", "land_air", "land_late", "land_point", "local", "drop_tick", "drop_at", "drop_area"),
    *(
        "launch_origin",
        "launch_point",
        "launch_armed",
        "charge_state",
        "charge_at",
        "charge_area",
        "charge_item",
        "land_item",
    ),
)
CORE_KEYS: Final = ("alive", "positions", "area_index", "reloading", "breaking_taken", *deafness.KEYS)


class Rules(NamedTuple):
    """What is compiled in. The ranges are in units, the times in ticks."""

    looks: level1sight.Looks
    landing: float  # the range of a landing
    launcher: tuple[float, ...] | None  # the range of a firing (`_round_row`); None: no launchers
    impact: float  # of an explosion
    round_ends: tuple[float, ...]  # of the end of an armed round (`_round_row`)
    dud: float
    impact_seen: tuple[int, ...]  # ticks an impact is seen for (`_round_row`)
    dud_seen: tuple[int, ...]
    charges: bool  # lying charges are played
    voice: float | None  # the range of a shout; None: no voice lines
    death: float
    broken: float | None  # the range of a window that breaks; None: nothing breaks
    charge_slot: int = -1  # the command column that says where a charge went off
    first_round: int = 0  # the item (``land_item``) of the first launcher of a kit


class Tables(NamedTuple):
    """What the map and the players give, the same in every tick."""

    sight: Any  # areas x areas
    grid: Any  # the sight field; None without walls
    boards: Any
    flight: tuple[Any, ...] | None  # rectangles, heights and grid of the areas (`area_under`)
    light: Any  # areas
    windows: tuple[Any, Any, Any] | None  # D x 3 centres, D glass windows, D the damage that breaks each
    place_error: Any  # A, `mapgen.sim.habits`
    memory_ticks: Any  # A: how long a heard sound stays
    values: Any = None  # `level1known.explosive_values`


def setup(rounds: int, agents: int, *, commands: int, windows: int, voice: bool, seed: int) -> dict[str, Any]:
    """The entries before the first tick."""
    key = jax.random.fold_in(jax.random.PRNGKey(seed), 5)
    state: dict[str, Any] = {
        "heard.key": jnp.tile(key[None], (rounds, 1)),
        "heard.tick": jnp.full((rounds, agents, SLOTS), NEVER, jnp.int32),
        "heard.bearing": jnp.zeros((rounds, agents, SLOTS), jnp.float32),
        "heard.distance": jnp.zeros((rounds, agents, SLOTS), jnp.float32),
        # Which agent heard the landing of each grenade command (a command's next landing replaces its entry).
        "heard.landing": jnp.zeros((rounds, agents, commands), jnp.bool_),
        **level1known.setup(rounds, agents),
    }
    if windows:
        state["heard.broken"] = jnp.zeros((rounds, windows), jnp.bool_)
    if voice:
        state["voice.spoke"] = jnp.full((rounds, agents), -1, jnp.int32)
        state["voice.where"] = jnp.zeros((rounds, agents, 3), jnp.float32)
        state["voice.last"] = jnp.full((rounds, agents, len(TRIGGERS)), -1, jnp.int32)
        state["voice.reloading"] = jnp.zeros((rounds, agents), jnp.bool_)
        # What a death since the last tick is found by, and where a bot that is back at its spawn died.
        state["voice.deaths"] = jnp.full((rounds, agents), _ALL_DEATHS, jnp.int32)
        state["voice.positions"] = jnp.zeros((rounds, agents, 3), jnp.float32)
    return state


def grenade_world(own: Mapping[str, Any], tick: Any) -> dict[str, Any]:
    """The thrown grenades of every round (C commands): where each lies, whether it is live (landed, not yet gone
    off), whether it has landed at all, when, whether it leaves the hand in this tick, its kind and its thrower. A
    grenade in the hand (a cooked one) is neither: nobody sees or hears it."""
    kind, state = own["command_kind"], own["command_state"]
    # A grenade lands where and when its flight ends (the landing table).
    landed_tick = own["land_release"] + own["land_late"] + jnp.round(own["land_air"] / TICK).astype(jnp.int32)
    local = own["local"] if "local" in own else jnp.zeros(kind.shape, bool)
    # A grenade armed in a live hand is in the hand. One whose holder died while it was armed lies where the holder
    # fell, from the tick the hook dropped it; a holder killed by the blast itself never dropped it.
    drop_tick = own["drop_tick"] if "drop_tick" in own else jnp.full(kind.shape, -1, jnp.int32)
    dropped = local & (drop_tick >= 0)
    landed_tick = jnp.where(dropped, drop_tick, landed_tick).astype(jnp.int32)
    thrown = (kind != EXPLOSIVE_KINDS.index("launcher")) & (~local | dropped)
    done = (state == PENDING) | (state == GONE_OFF)
    landed = thrown & done & (landed_tick <= tick)
    target, where = own["command_target"], own["land_point"]
    if "drop_at" in own:
        target = jnp.where(dropped, own["drop_area"], target)
        where = jnp.where(dropped[..., None], own["drop_at"], where)
    return {
        "where": where.astype(jnp.float32),
        "target": target,
        "landed": landed,
        "live": landed & (state == PENDING),
        "landed_tick": landed_tick,
        "released": thrown & ~local & done & (own["land_release"] == tick),
        "kind": kind,
        "thrower": own["command_agent"],
    }


def _round_row(rules: Rules, own: Mapping[str, Any]) -> Any:
    """R x C: the row of each command's launcher round in the values of `rules`: 0 for the round that all launchers fire
    where no kit is drawn, then one for each of `launcher_flight.KIT_LAUNCHERS`."""
    if "land_item" not in own:
        return jnp.zeros(own["command_kind"].shape, jnp.int32)
    return jnp.maximum(own["land_item"] - rules.first_round + 1, 0)


def round_events(rules: Rules, own: Mapping[str, Any], tick: Any) -> dict[str, Any]:
    """The three things a launcher round gives a bot to perceive, R x C each: the round in flight, its firing sound
    and its impact.

    A round is in flight from its firing tick until it stops, at a point on the line from the muzzle to where it
    stops (the batch keeps only these two points). Its aim point is never kept, so nothing here can show it. The
    firing is heard from the firing tick, at the muzzle, and the impact from the stop tick, at the stop point; a dud
    is seen lying there, and an armed impact is seen, for the times of the launcher table."""
    state, fired_tick, impact_tick = own["command_state"], own["command_tick"], own["blast_tick"]
    origin, stop = own["launch_origin"].astype(jnp.float32), own["launch_point"].astype(jnp.float32)
    armed, row = own["launch_armed"], _round_row(rules, own)
    is_round = own["command_kind"] == EXPLOSIVE_KINDS.index("launcher")
    started = is_round & ((state == PENDING) | (state == GONE_OFF)) & (fired_tick <= tick)
    flying = started & (state == PENDING)
    span = jnp.maximum(impact_tick - fired_tick, 1)
    along = jnp.clip((tick - fired_tick) / span, 0.0, 1.0).astype(jnp.float32)[..., None]
    landed = started & (impact_tick <= tick)
    recent = tick - impact_tick < jnp.where(
        armed, jnp.asarray(rules.impact_seen)[row], jnp.asarray(rules.dud_seen)[row]
    )
    return {
        "flight_where": origin + along * (stop - origin),
        "flight_live": flying,
        "fired_where": origin,
        "fired": started,
        "fired_tick": fired_tick,
        "impact_where": stop,
        "impact": landed,
        "impact_live": landed & recent,
        "impact_reach": jnp.where(armed, jnp.asarray(rules.round_ends, jnp.float32)[row], rules.dud),
        "impact_tick": impact_tick,
    }


def _round_world(tables: Tables, own: Mapping[str, Any], events: Mapping[str, Any]) -> dict[str, Any]:
    """What can be seen of the launcher rounds, as two blocks of C columns: the round in flight and its impact."""
    kind, stop_area = own["command_kind"], own["command_target"]
    # A round in flight is in the area under its place now; past the nav mesh (or at a wall) it is in its stop area.
    assert tables.flight is not None
    under, covered, _ = area_under(jnp, events["flight_where"].reshape(-1, 3), *tables.flight)
    flight_area = jnp.where(covered, under, stop_area.reshape(-1)).reshape(kind.shape).astype(stop_area.dtype)
    return {
        "where": jnp.concatenate([events["flight_where"], events["impact_where"]], axis=1),
        "target": jnp.concatenate([flight_area, stop_area], axis=1),
        "live": jnp.concatenate([events["flight_live"], events["impact_live"]], axis=1),
        "landed_tick": jnp.concatenate([events["fired_tick"], events["impact_tick"]], axis=1),
        "kind": jnp.concatenate([kind, kind], axis=1),
    }


def charge_world(own: Mapping[str, Any], tick: Any) -> dict[str, Any]:
    """The lying charges (C4, IED) of every round, one column per player. A player who sees one cannot tell since when
    it lies, so its landing tick is always now."""
    lies = own["charge_state"] != NO_CHARGE
    return {
        "where": own["charge_at"].astype(jnp.float32),
        "target": own["charge_area"],
        "live": lies,
        "landed_tick": jnp.full(lies.shape, tick, jnp.int32),
        "kind": jnp.full(lies.shape, C4, jnp.int32),
    }


def seen_in(
    rules: Rules,
    tables: Tables,
    world: Mapping[str, Any],
    *,
    core: Mapping[str, Any],
    who: level1sight.Onlookers,
    stream: int,
    tick: Any,
) -> Any:
    """R x A x C: which agent sees which live object of `world` now: by the exact line from its eye when there is the
    sight grid, else by the areas, in its view and past smoke, dark and flash. `stream` gives its look draws."""
    where, target = world["where"].astype(jnp.float32), world["target"]
    area = core["area_index"]
    # `live` is R x C, or R x A x C where each agent looks for its own.
    wanted = world["live"] if world["live"].ndim == 3 else world["live"][:, None, :]
    live = wanted & core["alive"][:, :, None]
    if tables.grid is not None:
        ends = where + jnp.asarray([0.0, 0.0, RISE], jnp.float32)
        clear = floorsight.wanted_lines(
            tables.grid,
            tables.boards,
            eyes=who.eyes,
            ends=ends,
            wanted=live,
            taken=core.get("breaking_taken"),
        )
    else:
        clear = tables.sight[area[:, :, None], target[:, None, :]] | (area[:, :, None] == target[:, None, :])
    seen = live & clear & level1senses.in_view(where, core["positions"], who.view_yaw)
    # A round in flight and its impact make their own light.
    level = None if stream == LAUNCHER_LOOK_STREAM or rules.looks.dark is None else tables.light[target]
    return seen & level1sight.clear_of_smoke_and_flash(
        who, where, level, tick, stream=stream, past_smoke=False, looks=rules.looks
    )


def _one_landing(key: Any, r: Any, player: Any, tick: Any) -> Any:
    k = key
    for part in (r, player, tick):
        k = jax.random.fold_in(k, part)
    return jax.random.normal(k, (2,))


def landing_noise(keys: Any, tick: Any, agents: int) -> Any:
    """R x A x 2 standard normals, one pair for each agent and tick: a function of the round, the agent and the tick
    the sound was made, never of the command slot (which would tell the thrower), so a later landing, from the same
    thrower or not, gets its own error. Two sounds made in the same tick share their error."""
    rounds = keys.shape[0]
    at = jnp.asarray(tick).astype(jnp.uint32)
    of_round = jax.vmap(_one_landing, in_axes=(None, None, 0, None))
    return jax.vmap(of_round, in_axes=(0, 0, None, None))(
        keys, jnp.arange(rounds, dtype=jnp.uint32), jnp.arange(agents, dtype=jnp.uint32), at
    )


def _speak(memory: dict[str, Any], trigger: int, wants: Any, *, core: Mapping[str, Any], tick: Any) -> dict[str, Any]:
    """The living agents in `wants` (R x A) shout `trigger`, where its gate is open."""
    last = memory["voice.last"][..., trigger]
    gate = round(GATE_SECONDS[trigger] / TICK)
    spoke = wants & core["alive"] & ((last < 0) | (tick - last >= gate))
    return {
        **memory,
        "voice.last": memory["voice.last"].at[..., trigger].set(jnp.where(spoke, tick, last).astype(jnp.int32)),
        "voice.spoke": jnp.where(spoke, tick, memory["voice.spoke"]).astype(jnp.int32),
        "voice.where": jnp.where(spoke[..., None], core["positions"], memory["voice.where"]).astype(jnp.float32),
    }


def _sounds(
    rules: Rules,
    tables: Tables,
    memory: dict[str, Any],
    world: Mapping[str, Any],
    *,
    core: Mapping[str, Any],
    own: Mapping[str, Any],
    deaths: Any,
    tick: Any,
) -> tuple[list[tuple[Any, Any, Any, Any]], dict[str, Any]]:
    """The sounds made in this tick as blocks of columns: whether a column made one (R x S), where (R x S x 3), the
    agent that made it and so does not hear it (-1 for nobody) and its range; and the memory after it."""
    agents = core["alive"].shape[1]

    def block(made: Any, where: Any, maker: Any, reach: Any) -> tuple[Any, Any, Any, Any]:
        shape = made.shape
        return (
            made,
            jnp.broadcast_to(where, (*shape, 3)).astype(jnp.float32),
            jnp.broadcast_to(maker, shape).astype(jnp.int32),
            jnp.broadcast_to(reach, shape).astype(jnp.float32),
        )

    landing = world["landed"] & (world["landed_tick"] == tick)
    blocks = [block(landing, world["where"], world["thrower"], rules.landing)]
    if rules.launcher is not None:
        events = round_events(rules, own, tick)
        fired = events["fired"] & (events["fired_tick"] == tick)
        impact = events["impact"] & (events["impact_tick"] == tick)
        loud = jnp.asarray(rules.launcher, jnp.float32)[_round_row(rules, own)]
        blocks.append(block(fired, events["fired_where"], world["thrower"], loud))
        blocks.append(block(impact, events["impact_where"], -1, events["impact_reach"]))
    if rules.voice is not None:
        everyone = jnp.arange(agents)[None, :]
        blocks.append(block(memory["voice.spoke"] == tick, memory["voice.where"], everyone, rules.voice))
        # A bot that is already back at its spawn died where it was before.
        fell = jnp.where(core["alive"][..., None], memory["voice.positions"], core["positions"])
        blocks.append(block(deaths > memory["voice.deaths"], fell, everyone, rules.death))
    if rules.broken is not None:
        assert tables.windows is not None
        centres, windows, breaks = tables.windows
        now = core["breaking_taken"] >= breaks
        # Nobody is their maker: who breaks one hears it too.
        blocks.append(block(now & ~memory["heard.broken"] & windows, centres, -1, rules.broken))
        memory = {**memory, "heard.broken": now}
    return blocks, memory


def _lying_world(
    rules: Rules, own: Mapping[str, Any], items: Mapping[str, Any] | None, world: Mapping[str, Any], tick: Any
) -> dict[str, Any]:
    """Everything that lies somewhere, as columns of one kind (`mapgen.sim.level1known`): the thrown grenades that
    have landed (`world`), the launcher duds, the charges and the dropped grenades."""

    def plain(where: Any, area: Any, kind: Any, there: Any) -> tuple[Any, ...]:
        return where, area, kind, there, jnp.full(kind.shape, -1, jnp.int32)

    thrown = plain(world["where"], world["target"], world["kind"], world["live"])
    # A thrown item and a lying charge keep their item; the other things have only their kind.
    blocks = [(*thrown[:4], own["land_item"]) if "land_item" in own else thrown]
    if rules.launcher is not None:
        events = round_events(rules, own, tick)
        dud = events["impact_live"] & ~own["launch_armed"]
        blocks.append(plain(events["impact_where"], own["command_target"], own["command_kind"], dud))
    if rules.charges:
        charges = charge_world(own, tick)
        of_charge = plain(charges["where"], charges["target"], charges["kind"], charges["live"])
        blocks.append((*of_charge[:4], own["charge_item"]) if "charge_item" in own else of_charge)
    if items is not None:
        blocks.append(plain(items["pos"], items["area"], items["grenade_kind"], items["kind"] == GRENADE_ITEM))
    where, area, kind, there, item = (jnp.concatenate(field, axis=1) for field in zip(*blocks, strict=True))
    return {
        "where": where.astype(jnp.float32),
        "area": area.astype(jnp.int32),
        "kind": kind.astype(jnp.int32),
        "there": there,
        "item": item.astype(jnp.int32),
    }


def _blasts(rules: Rules, own: Mapping[str, Any], world: Mapping[str, Any], since: Any, tick: Any) -> dict[str, Any]:
    """The blasts after `since` up to `tick`, one column per command: of a thrown grenade, of a charge (only the
    column it goes off in: a throw or a planting of one ends in the same state) and of an armed launcher round."""
    kind = own["command_kind"]
    launcher = kind == EXPLOSIVE_KINDS.index("launcher")
    charge = (kind == C4) & (jnp.arange(kind.shape[1]) == rules.charge_slot)
    of_throw = (kind != C4) & ~launcher
    made = (own["command_state"] == GONE_OFF) & (own["blast_tick"] > since[:, None]) & (own["blast_tick"] <= tick)
    where, reach = world["where"], jnp.where(kind == SMOKE, rules.landing, rules.impact)
    where = jnp.where(charge[..., None], own["land_point"].astype(jnp.float32), where)
    if rules.launcher is not None:
        of_round = launcher & own["launch_armed"]
        where = jnp.where(launcher[..., None], own["launch_point"].astype(jnp.float32), where)
    else:
        of_round = jnp.zeros_like(made)
    return {"made": made & (of_throw | charge | of_round), "where": where, "kind": kind, "reach": reach}


def _keep_known(
    rules: Rules,
    tables: Tables,
    memory: dict[str, Any],
    lying: Mapping[str, Any],
    *,
    core: Mapping[str, Any],
    own: Mapping[str, Any],
    world: Mapping[str, Any],
    who: level1sight.Onlookers,
    tick: Any,
) -> tuple[dict[str, Any], Any]:
    """The remembered explosives after this tick, and which agent sees one now (R x A)."""
    look = {"where": lying["where"], "target": lying["area"], "live": lying["there"]}
    seen = seen_in(rules, tables, look, core=core, who=who, stream=GRENADE_LOOK_STREAM, tick=tick)
    gone = (
        level1known.blasted(memory, _blasts(rules, own, world, memory["known.tick"], tick), core["positions"])
        & core["alive"][:, :, None]
    )
    # An agent looks at the places of its own rows where nothing lies any more.
    empty = memory["known.used"] & ~level1known.present(memory, lying)
    rounds, agents, kept = empty.shape
    mine = jnp.repeat(jnp.eye(agents, dtype=bool), kept, axis=1)
    places = {
        "where": memory["known.place"].reshape(rounds, agents * kept, 3),
        "target": memory["known.area"].reshape(rounds, agents * kept),
        "live": mine[None] & empty.reshape(rounds, 1, agents * kept),
    }
    looked = seen_in(rules, tables, places, core=core, who=who, stream=KNOWN_LOOK_STREAM, tick=tick)
    looked = (looked & mine[None]).reshape(rounds, agents, agents, kept).any(axis=2)
    memory = level1known.take_in(memory, lying, seen, gone | looked, positions=core["positions"], tick=tick)
    return memory, seen.any(axis=-1)


@functools.partial(jax.jit, static_argnames=("rules",))
def listen(
    rules: Rules,
    tables: Tables,
    memory: Mapping[str, Any],
    *,
    core: Mapping[str, Any],
    own: Mapping[str, Any],
    who: level1sight.Onlookers,
    deaths: Any,
    tick: Any,
    items: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], Any]:
    """One tick of live grenades: the players whose reload began, or whose grenade left the hand, shout it, and the
    agents alive and in range hear the sounds made. A second call for the same tick replaces the first. Returns the
    memory after it and which agent sees an explosive that lies somewhere now (R x A). `deaths` (R x A) counts how
    often each has died. `items` are the dropped items (`mapgen.sim.jaxdrops`); None without drops."""
    memory = dict(memory)
    agents = core["alive"].shape[1]
    world = grenade_world(own, tick)
    lying = _lying_world(rules, own, items, world, tick)
    memory, sees = _keep_known(rules, tables, memory, lying, core=core, own=own, world=world, who=who, tick=tick)
    if rules.voice is not None:
        reloading = core["reloading"].astype(jnp.bool_)
        began = reloading & ~memory["voice.reloading"]
        memory["voice.reloading"] = reloading
        memory = _speak(memory, RELOAD, began, core=core, tick=tick)
        mine = world["thrower"][:, :, None] == jnp.arange(agents)
        memory = _speak(memory, GRENADE, (world["released"][:, :, None] & mine).any(axis=1), core=core, tick=tick)
    blocks, memory = _sounds(rules, tables, memory, world, core=core, own=own, deaths=deaths, tick=tick)
    made, where, maker, reach = (jnp.concatenate(field, axis=1) for field in zip(*blocks, strict=True))

    position = core["positions"]
    gap = where[:, None, :, :] - position[:, :, None, :]
    distance = jnp.linalg.norm(gap, axis=-1)
    reach = reach[:, None, :]
    hearing = deafness.hearing(jnp, core, tick)
    if hearing is not None:
        reach = reach * hearing[:, :, None]
    mine = maker[:, None, :] == jnp.arange(agents)[None, :, None]
    heard = made[:, None, :] & core["alive"][:, :, None] & (distance <= reach) & (reach > 0.0) & ~mine
    far = jnp.clip(distance / jnp.maximum(reach, 1.0), 0.0, 1.0)
    z = landing_noise(memory["heard.key"], tick, agents)[:, :, None, :] * tables.place_error[None, :, None, None]
    bearing_sd = BEARING_NOISE[0] + (BEARING_NOISE[1] - BEARING_NOISE[0]) * far
    distance_sd = DISTANCE_NOISE[0] + (DISTANCE_NOISE[1] - DISTANCE_NOISE[0]) * far
    bearing = jnp.degrees(jnp.arctan2(gap[..., 1], gap[..., 0])) + bearing_sd * z[..., 0]
    bearing = (bearing + 180.0) % 360.0 - 180.0
    noisy = jnp.maximum(distance * (1.0 + distance_sd * z[..., 1]), 0.0)

    before = jnp.where(memory["heard.tick"] == tick, NEVER, memory["heard.tick"])
    ticks = jnp.concatenate([jnp.where(heard, tick, NEVER).astype(jnp.int32), before], axis=-1)
    newest = jnp.argsort(-ticks, axis=-1, stable=True)[..., :SLOTS]
    some = made.any()

    def keep(new: Any, old: Any, held: Any) -> Any:
        """The newest rows of `new` and `old`; `held` when no sound was made at all."""
        joined = jnp.concatenate([new.astype(old.dtype), old], axis=-1)
        return jnp.where(some, jnp.take_along_axis(joined, newest, axis=-1), held)

    memory["heard.tick"] = jnp.where(some, jnp.take_along_axis(ticks, newest, axis=-1), before).astype(jnp.int32)
    for name, value in (("heard.bearing", bearing), ("heard.distance", noisy)):
        memory[name] = keep(value, memory[name], memory[name])
    landing = blocks[0][0]
    count = landing.shape[1]
    memory["heard.landing"] = jnp.where(landing[:, None, :], heard[..., :count], memory["heard.landing"])
    if rules.voice is not None:
        memory["voice.deaths"] = deaths.astype(jnp.int32)
        memory["voice.positions"] = position.astype(jnp.float32)
    return memory, sees


@functools.partial(jax.jit, static_argnames=("rules",))
def reading(
    rules: Rules,
    tables: Tables,
    players: Any,
    *,
    memory: Mapping[str, Any],
    core: Mapping[str, Any],
    own: Mapping[str, Any],
    who: level1sight.Onlookers,
    tick: Any,
) -> dict[str, Any]:
    """The `Observation.grenade_*` fields of `players` (P): the explosives remembered or seen, and the sounds
    heard."""
    passing = None
    if rules.launcher is not None:
        # A round in flight and its blast are seen as they are; a dud that lies is among the remembered.
        events = round_events(rules, own, tick)
        events = {**events, "impact_live": events["impact_live"] & own["launch_armed"]}
        rounds = _round_world(tables, own, events)
        seen = seen_in(rules, tables, rounds, core=core, who=who, stream=LAUNCHER_LOOK_STREAM, tick=tick)
        passing = {"seen": seen, "where": rounds["where"], "kind": rounds["kind"], "made": rounds["landed_tick"]}
    rows = level1known.rows(
        memory,
        players,
        positions=core["positions"],
        alive=core["alive"],
        passing=passing,
        values=tables.values,
        tick=tick,
    )
    made = memory["heard.tick"][:, players]
    known = (made >= tick - tables.memory_ticks[players][None, :, None]) & core["alive"][:, players, None]
    return {
        **rows,
        "grenade_heard_ago": (jnp.where(known, tick - made, 0) * TICK).astype(jnp.float32),
        "grenade_heard_bearing": jnp.where(known, memory["heard.bearing"][:, players], 0.0),
        "grenade_heard_distance": jnp.where(known, memory["heard.distance"][:, players], 0.0),
        "grenade_heard_known": known,
    }


__all__ = [
    "CHARGE_LOOK_STREAM",
    "CORE_KEYS",
    "GRENADE_LOOK_STREAM",
    "LAUNCHER_LOOK_STREAM",
    "NEVER",
    "OWN_KEYS",
    "Rules",
    "Tables",
    "charge_world",
    "grenade_world",
    "landing_noise",
    "listen",
    "reading",
    "round_events",
    "seen_in",
    "setup",
]
