"""Constants, item timing helpers, and setup/table builders for `mapgen.sim.jaxexplosives`."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    breakage,
    sprinklers,
    throwtimes,
    water,
    weapon_timings,
)
from mapgen.sim.agentspec import SimCoreError
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import (
    ALL_KINDS,
    C4,
    CHARGES,
    DANGERS,
    DUST_ROWS,
    EYE_HEIGHT,
    FIRE,
    FIRE_KINDS,
    FLASH,
    FRAG,
    GONE_OFF,
    INCENDIARY,
    LAUNCHER,
    PENDING,
    SMOKE,
    WAITING,
    dust_of,
    ticks,
)
from mapgen.sim.explosives import LAND_HEIGHT
from mapgen.sim.fire import (
    FIRE_RING,
    FireValues,
    flame_places,
)
from mapgen.sim.flash import FLASH_DELAY, FLASH_SECONDS_SHARE, USUAL_FLASH
from mapgen.sim.flashlines import flash_shares
from mapgen.sim.grenadeenv import (
    BLAST_RISE,
    BODY_SHARE,
    CHARGE,
    CHARGE_RELEASE,
    ENTITIES,
    FUSE_START,
    FUSE_STARTS,
    GRAVITIES,
    HIT_FUSE,
    LEAD_PASSES,
    MOLOTOV_RELEASE,
    PLANT_REACH,
    PLANT_READY,
    PLANT_SECONDS,
    RELEASE,
    RELEASES,
    REST_HEIGHT,
    SHAPES,
    STOCK_PRESS_SECONDS,
    TRIGGER_DRAW,
    press_seconds,
    throw_speeds,
)
from mapgen.sim.grenadetable import no_panes
from mapgen.sim.guns import BOT_PRIME_RATE, bot_team
from mapgen.sim.hullfield import STANCE_HEIGHTS, _boxes_solid, blast_lines, players_on_line
from mapgen.sim.jaxdrops import UseBox, finds_own, ray_box
from mapgen.sim.jaxmotor import (
    CROUCH_EYE_HEIGHT,
    PRONE_EYE_HEIGHT,
    STAND_EYE_HEIGHT,
)
from mapgen.sim.jaxresupply import spawn_zone_table
from mapgen.sim.joined import shape_of
from mapgen.sim.launcher_flight import (
    KIT_LAUNCHERS,
    area_grid,
    area_under,
    deafens,
    flight_times,
    kit_rounds,
)
from mapgen.sim.launchers import load_table
from mapgen.sim.mapshare import map_group, shared_arrays
from mapgen.sim.sightfield import RISE
from mapgen.sim.thrown import Touch, kind_of, thrown_names
from mapgen.sim.utilityorder import area_boxes

# The random stream of the launcher aim and spread draws (`jax.random.fold_in` of the tick's key).
LAUNCH_STREAM = 23
SET_OFF_STREAM = 29
# From the damage that sets a lying grenade off to its blast, and the range of the factor that the game draws on it.
# Static read of `explosiveDefinition_t` (`ReactionDelay`, which no theater file sets) and of
# `CBaseDetonator::Event_Killed`.
SET_OFF_SECONDS: Final = 0.25
SET_OFF_DRAW: Final = (0.8, 1.2)
# ... and of the ways in which grenades fly off the players that they touch.
TOUCH_STREAM = 24

# A blast is measured to the middle of the cache's box, this far above its origin (logged losses of an m67 and an RPG-7
# with the place of each explosion).
CACHE_MIDDLE = 17.3
# A fire is measured to a point this far to the near side of the middle. It is a fit to the measured losses to a molotov
# and an AN-M14 at 50 and 200 units (`cache.attacker.fire.*`), which also show that the first hit of a fire grenade
# takes nothing from a cache.
CACHE_FIRE_HALF_WIDTH = 24.7

# The blast of a cache that is destroyed: the defaults of `ins_cache_explosion_damage` and `ins_cache_explosion_radius`,
# which the server's config leaves alone. It starts at the origin of the cache and goes through no wall.
CACHE_BLAST_DAMAGE: Final = 1000.0
CACHE_BLAST_RADIUS: Final = 256.0

# How many points of a moving thrower's shift are tested for a wall: about 16 units apart for a sprint and a long throw.
SHIFT_STEPS = 32
# The longest way (units) that a grenade is carried: a run from the press to the release and the flight at that speed.
SHIFT_REACH = 1500.0

# `hands_free_at` of an agent that has thrown nothing in this life, in seconds: long before the round.
NEVER_THREW: Final = -1000.0

# How many smoke clouds of the players a round holds at once: a new one takes a free place, or that of the oldest.
SMOKE_PLACES = 8

# Seconds from the death of its holder until a dropped molotov reaches the ground and breaks (measured).
DROP_SECONDS = 0.4687
# A thrown item of a kit plays the values of its own theater entry (`mapgen.sim.thrown`): each slot holds the index of
# its item (``land_item``; -1 for the kind's own values), and the tables by kind go on with a row for each item, after
# the row of the cache. A kit's items are listed in ``kit_items`` by kind: place n - 1 is thrown when n are left. A
# player's charge is the first of their kit's (``charge_item``).
#
# A frag that goes off at its first contact flies as the molotov does (the same speed and gravity, and it too goes
# off there), so it reads the molotov's column of the landing table, but leaves the hand when a frag does. At a whole
# pane the molotov goes off and the frag does not: it reads where the throw ends behind it
# (`grenadetable.Through.past`).
_CONTACT_COLUMN: Final = list(ENTITIES).index("molotov")
_CONTACT_SHIFT: Final = int(np.round(MOLOTOV_RELEASE / TICK) - np.round(RELEASE[0] / TICK))

CHARGE_KEYS: Final = ("charge_state", "charge_tick", "charge_at", "charge_area", "charge_pane")
# What a player's charge does (`charge_state`): there is none, it lies, its owner sets it off, a blast did, or its owner
# is dead.
NO_CHARGE, LYING, SET_OFF, HIT, OWNERLESS = range(5)
# The seconds from its owner's death until a charge is gone; it can no longer go off (`OWNERLESS`).
OWNERLESS_SECONDS: Final = 0.5
PLANT_TICKS, PLANT_READY_TICKS = ticks(PLANT_SECONDS), ticks(PLANT_READY)
TRIGGER_DRAW_TICKS, HIT_FUSE_TICKS = ticks(TRIGGER_DRAW), ticks(HIT_FUSE)

# The team whose charge is a C4; that of the other one is an IED, which cannot be planted.
SECURITY_TEAM: Final = 2
# The box of a lying charge (its collision bounds).
CHARGE_BOX: Final = UseBox((2.0, 2.0, 3.5), 0.0)
# The ways a bot looks for a surface to plant its charge on: every 22.5 degrees around, level, down and steeply down.
_TURNS, _PITCHES = np.radians(np.arange(16) * 22.5), np.radians([0.0, 40.0, 75.0])
PLANT_WAYS: Final = np.asarray(
    [(np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)) for p in _PITCHES for y in _TURNS], np.float32
)
# How far apart the points are at which the ray to a surface is read, and how near the eye the surface that a bot picks
# is: an aim that is a few degrees off still meets it.
PLANT_STEP: Final = 2.0
PLANT_PICK: Final = 42.0
# The box of a weapon cache around its origin: the hull of its model `wcache_sec_01`, whose middle is the one that the
# game reported for a placed cache. The map export holds no angles of a cache: 4 of the 5 on the stock maps have none.
CACHE_BOX: Final = ((-57.4, -35.2, -0.7), (47.4, 33.8, 35.4))

# A simulation tick in whole milliseconds.
TICK_MS = round(TICK * 1000)

if TYPE_CHECKING:
    from mapgen.sim.jaxbatch import JaxBatch, State


def _both_stances(batch: JaxBatch, tables: Any, read: Any, dtype: Any) -> np.ndarray[Any, Any]:
    """`read` of the throws of a map from a standing and from a prone thrower, one after the other (no throw for a prone
    one without such a table)."""
    standing = tables.landing
    assert standing is not None
    prone = tables.landing_prone
    if prone is None:
        prone = standing._replace(valid=np.zeros_like(standing.valid), through=no_panes())
    parts = [np.asarray(read(t)) for t in (standing, prone)]
    if tables.targets is not None:
        parts = [np.pad(t, [(0, 0), (0, 1), *[(0, 0)] * (t.ndim - 2)]) for t in parts]
    return np.stack([batch.padded(t, 0, (0, 1)) for t in parts]).astype(dtype)


def held_items(listed: Any, count: Any) -> Any:
    """The item that a player uses next (`thrown.thrown_names`, -1: none, the values of the kind): `listed` is a row or
    rows of ``kit_items`` (the places of one kind last), and `count` how many are left, of the same shape without the
    places. A player's charge is not counted down here: it is place 0 of the kind `c4`."""
    places = listed.shape[-1]
    at = jnp.clip(count - 1, 0, places - 1)
    item = jnp.take_along_axis(listed, at[..., None], axis=-1)[..., 0]
    return jnp.where((count >= 1) & (count <= places), item, -1)


class ItemValues(NamedTuple):
    """What thrown items do (`JaxExplosives.item_values`), each with the shape of the items asked for."""

    damage: Any
    radius: Any
    penetration_radius: Any
    fuse_ticks: Any  # 0: no timer
    contact: Any  # whether it goes off at its first contact
    arm_ticks: Any
    throw_speed: Any  # by a standing and by a prone thrower: 2 x the items


class ItemTimes(NamedTuple):
    """When thrown items leave the hand and their fuses start (`item_times`), in ticks of the simulator, one row for
    each row of the value tables (`JaxExplosives._profile`: the kinds, then one unused row, then `thrown.thrown_names`).
    A thrower is of the bot team or not, and is a stock bot or not."""

    release: np.ndarray[Any, Any]  # rows x bot team x stock bot x (overhand, underhand): press to release
    delay: np.ndarray[Any, Any]  # rows x (overhand, underhand): from the end of a longer hold to the release
    fuse: np.ndarray[Any, Any]  # rows x bot team: press to the start of the fuse of an overhand throw
    charge: np.ndarray[Any, Any]  # rows x 3: `throwtimes.ChargeTimes`; those of the usual charge where the row is none


def item_times(kinds: Sequence[str]) -> ItemTimes:
    """Each item's own times (`mapgen.sim.throwtimes`); a kind has those of its usual item. An explosive without them (a
    charge, a launcher) takes its theater kind's place in the tables, the same for every thrower."""

    def row(name: str | None, kind: str | None) -> tuple[Any, Any, Any, Any]:
        charge = [ticks(s) for s in throwtimes.charge_times(name if kind == "c4" else None)]
        times = None if kind is None else throwtimes.of(name, kind)
        if times is None:
            plain = (CHARGE_RELEASE,) * 2 if kind == "c4" else RELEASE
            return [[[ticks(s) for s in plain]] * 2] * 2, [0, 0], [ticks(FUSE_START[0])] * 2, charge
        rates = (1.0, BOT_PRIME_RATE)
        release = [
            [[ticks(times.release(u, rate, hold)) for u in (0, 1)] for hold in (0.0, STOCK_PRESS_SECONDS)]
            for rate in rates
        ]
        delay = [ticks(d * weapon_timings.TICK) for d in times.delay]
        return release, delay, [ticks(times.fuse_start(rate)) for rate in rates], charge

    rows = [row(None, kind) for kind in kinds] + [row(None, None)]
    rows += [row(name, str(kind_of(name))) for name in thrown_names()]
    rows += [row(None, None)] * len(KIT_LAUNCHERS)
    return ItemTimes(*(np.asarray(column, np.int32) for column in zip(*rows, strict=True)))


def _hands(core: State, eyes: Any) -> Any:
    """A x 3: where each agent's grenade leaves the hand: the eye, or in a lean the eye of the stance moved as the shot
    start moves (`CINSGrenadeBase::GetGrenadeOrigin`: aside by the lean, and down)."""
    if "shot_from" not in core:
        return eyes
    lean = core["shot_from"] - core["positions"]
    height = jnp.where(core.get("crouched", False), jnp.float32(CROUCH_EYE_HEIGHT), jnp.float32(STAND_EYE_HEIGHT))
    if "prone" in core:
        height = jnp.where(core["prone"], jnp.float32(PRONE_EYE_HEIGHT), height)
    leaned = core["positions"] + lean + height[:, None] * jnp.asarray([0.0, 0.0, 1.0], jnp.float32)
    return jnp.where((lean != 0.0).any(axis=-1)[:, None], leaned, eyes)


def _next_charge(charge: State, moves: Any) -> State:
    """`charge` after the second charge of each player in `moves` (A) became the first, and the second is none."""
    agents, out = moves.shape[0], {}
    # What the player's hands still do holds back the trigger of the charge that lies too.
    lies = charge["charge_state"][agents:] == LYING
    ready = jnp.where(lies, jnp.maximum(*charge["charge_tick"].reshape(CHARGES, -1)), charge["charge_tick"][agents:])
    charge = {**charge, "charge_tick": charge["charge_tick"].at[agents:].set(ready)}
    for name, held in charge.items():
        first, second = held[:agents], held[agents:]
        empty = NO_CHARGE if name == "charge_state" else 0
        at = moves[:, None] if held.ndim > 1 else moves
        out[name] = jnp.concatenate([jnp.where(at, second, first), jnp.where(at, empty, second)]).astype(held.dtype)
    return out


def _lay(charge: State, lays: Any, laid: State) -> State:
    """`charge` after each player in `lays` (A) laid the charge `laid` (its values for each player or for all): it is
    their first, and one that still lies becomes the second."""
    agents, out = lays.shape[0], {}
    stays = lays & (charge["charge_state"][:agents] != NO_CHARGE)
    for name, held in charge.items():
        first, second = held[:agents], held[agents:]
        wide = held.ndim > 1
        new, old = (lays[:, None], stays[:, None]) if wide else (lays, stays)
        out[name] = jnp.concatenate([jnp.where(new, laid[name], first), jnp.where(old, first, second)])
        out[name] = out[name].astype(held.dtype)
    return out


def _can_lay(charge: State, tick: Any) -> Any:
    """A: whose hands are ready for a charge: fewer than `CHARGES` lie, none is set off, and the time of the last use is
    over (after a throw, that until the trigger is ready)."""
    first, second = charge["charge_state"].reshape(CHARGES, -1)
    free = ((first == NO_CHARGE) | (first == LYING)) & (second == NO_CHARGE)
    return free & (charge["charge_tick"][: first.shape[0]] <= tick)


def _expl_landing_arrays(self: Any, batch: JaxBatch) -> None:
    """The players' throw table on the device: where a throw from an area to an area ends, whether the scripted
    thrower can make it, and the ticks from the press to the release and to the blast (the cook is the thrower's,
    so a grenade goes off as it lands)."""
    standing = self.tables.landing
    if standing is None:
        raise SimCoreError("policy throws need the tables' landing table (`explosives.build_tables`)")
    # The first axis is the thrower's stance: standing, then prone. Tables with no prone part refuse prone throws.
    prone = self.tables.landing_prone
    nobody = standing._replace(valid=np.zeros_like(standing.valid), through=no_panes())
    lying = nobody if prone is None else prone

    targets = self.tables.targets
    areas = len(batch.geometry.ids)
    if targets is None:
        column_of = np.arange(areas)
    else:
        # An area with no column of its own reads one more column, where no throw is possible.
        column_of = np.full(areas, len(targets))
        column_of[targets] = np.arange(len(targets))

    group = map_group(batch.hull_field)

    def both(name: str, read: Any, dtype: Any) -> Any:
        field = batch.hull_field
        if group is not None and field is not None and group.joins_throws(field, self.tables):
            key = (name, batch.bucket, "throws")
            return group.throw_tables(field, key, lambda t: _both_stances(batch, t, read, dtype))
        # Batches side by side on one map hold one copy of its table.
        stances = [t for t in (standing, prone) if t is not None]
        sources = [a for t in stances for a in (t.valid, t.landing, t.air, t.cook, t.flight)]
        key = (name, batch.size(areas), targets is None, prone is None)
        return shared_arrays(sources, key, lambda: jnp.asarray(_both_stances(batch, self.tables, read, dtype)))

    self._land_target = jnp.asarray(batch.padded(column_of, 0 if targets is None else len(targets), (0,)), jnp.int32)

    def press(t: Any) -> Any:
        return press_seconds(np.arange(len(ENTITIES)), np.zeros(len(ENTITIES), np.int64), t.cook)

    self._land_valid = both("valid", lambda t: t.valid, bool)
    self._throw_reach = {}
    self._land_point = both("landing", lambda t: t.landing, jnp.float32)
    self._land_gravity = jnp.asarray(GRAVITIES, jnp.float32)
    self._land_shape = jnp.asarray(SHAPES, jnp.int32)
    self._land_air = both("air", lambda t: t.air, jnp.float32)
    self._land_release = both("release", lambda t: np.round(press(t) / TICK), jnp.int32)
    self._land_blast = both("blast", lambda t: np.round((press(t) + t.flight) / TICK), jnp.int32)
    # The column of each kind; a launcher round does not read the table.
    names = list(ENTITIES)
    column = {**{k: names.index(k) for k in names}, "fire": names.index("molotov"), "launcher": 0}
    self._land_kind = jnp.asarray([column[k] for k in self.kinds], jnp.int32)
    rows = np.asarray([column[k] for k in self.kinds])
    self._fall = jnp.asarray(np.asarray(GRAVITIES)[rows.astype(np.int64)], jnp.float32)
    self._throw_speeds = jnp.asarray(np.stack([throw_speeds(rows, prone) for prone in (False, True)]), jnp.float32)
    self._through_arrays(batch, standing, lying)


def _expl_through_arrays(self: Any, batch: JaxBatch, standing: Any, lying: Any) -> None:
    """The throws that fly into panes (`grenadetable.Through`) on the device; None where nothing on the map breaks
    or no throw meets a pane. `_through_row` gives the row of an entry of the landing table (-1: none)."""
    self._through_row, self._through, self.window_throws = None, None, None
    stances = [t.through for t in (standing, lying)]
    count = sum(len(t.here) for t in stances)
    if batch._breaking is None or not (count or self._others_throw_through(batch)):
        return
    joined = {k: np.concatenate([getattr(t, k) for t in stances]) for k in stances[0]._fields}
    stance = np.repeat([0, 1], [len(t.here) for t in stances])
    panes = breakage.rows_at(batch._breaking, joined["panes"])
    # A pane that nothing breaks is always whole: its throws have the landings of the table alone.
    breaks = ((panes >= 0) | np.isnan(joined["panes"][..., 0])).all(axis=-1)
    size = batch.size(count) if batch.bucket is not None else max(count, 1)

    def rows_of_entries() -> Any:
        row = np.full(shape_of(self._land_valid), -1, np.int32)
        at = tuple(a[breaks] for a in (stance, joined["here"], joined["there"], joined["kind"]))
        row[at] = np.flatnonzero(breaks)
        return jnp.asarray(row)

    def column(values: Any, dtype: Any) -> Any:
        values = np.asarray(values)
        return jnp.asarray(np.pad(values, [(0, size - count), *[(0, 0)] * (values.ndim - 1)]), dtype)

    press = press_seconds(joined["kind"], np.zeros(count, np.int64), joined["cook"])
    # As large as the landing table, so batches on one map hold one copy.
    sources = [batch._breaking.health, *(t.here for t in stances)]
    self._through_row = shared_arrays(sources, ("through", shape_of(self._land_valid)), rows_of_entries)
    self._through = {
        "point": column(joined["landing"], jnp.float32),
        "past": column(joined["past"], jnp.float32),
        "past_ticks": column(np.round(joined["past_seconds"] / TICK), jnp.int32),
        "past_valid": column(joined["past_valid"], jnp.bool_),
        "air": column(joined["air"], jnp.float32),
        "release": column(np.round(press / TICK), jnp.int32),
        "blast": column(np.round((press + joined["flight"]) / TICK), jnp.int32),
        "panes": column(panes, jnp.int32),
        "after": column(np.nan_to_num(joined["after"], nan=np.inf), jnp.float32),
        "first": column(np.nan_to_num(joined["panes"][:, 0]), jnp.float32),
    }
    upright = breaks & (stance == 0)
    if upright.any():
        self.window_throws = self._windows(standing, {k: v[upright] for k, v in joined.items()}, panes[upright])


def _expl_others_throw_through(self: Any, batch: JaxBatch) -> bool:
    """Whether a map that shares programs with this one has throws into panes: then this one has an empty table."""
    group = map_group(batch.hull_field)
    if group is None or batch.hull_field is None or not group.joins_throws(batch.hull_field, self.tables):
        return False
    held = [t for tables in group.throws for t in (tables.landing, tables.landing_prone) if t is not None]
    return any(len(t.through.here) for t in held)


def _expl_windows(self: Any, standing: Any, rows: dict[str, Any], panes: Any) -> tuple[Any, Any, Any] | None:
    """The pairs of areas that a standing thrower reaches only when some panes are gone: the thrower's area, the
    target's, and the panes (W x D). As in the throw matrix, every grenade must get there."""
    assert self._through is not None
    closed = ~standing.valid[rows["here"], rows["there"]][:, :CHARGE].all(axis=1) & (rows["kind"] < CHARGE)
    pairs, of = np.unique(np.stack([rows["here"], rows["there"]])[:, closed], axis=1, return_inverse=True)
    if pairs.shape[1] == 0:
        return None
    there = standing.valid[pairs[0], pairs[1]][:, :CHARGE].copy()
    there[of, rows["kind"][closed]] = True
    needs = np.zeros((pairs.shape[1], int(panes.max()) + 1), np.bool_)
    for column in panes[closed].T:
        needs[of[column >= 0], column[column >= 0]] = True
    every = there.all(axis=1)
    target = pairs[1] if self.tables.targets is None else np.asarray(self.tables.targets)[pairs[1]]
    return (pairs[0][every], target[every], needs[every]) if every.any() else None


def _expl_contact_of(self: Any, items: Any) -> Any:
    """Which of `items` (-1: none) are frags that go off at their first contact."""
    return self._item_contact[items]


def _expl_profile(self: Any, kinds: Any, items: Any) -> Any:
    """The row of the value tables for a slot of `kinds` with the item `items` (-1: the kind's own)."""
    return jnp.where(items >= 0, len(self.kinds) + 1 + items, kinds)


def _expl_contact_entry(self: Any, entry: Any, impact: Any) -> Any:
    """`entry` of the landing table, for a grenade that goes off at its first contact (`impact`) in the column that
    holds its flight."""
    return (*entry[:3], jnp.where(impact, _CONTACT_COLUMN, entry[3]))


def _expl_bot_times(self: Any, agent: Any, kind: Any, of: Any, impact: Any, under: Any = False) -> tuple[Any, Any, Any]:  # noqa: PLR0917
    """For a throw of `agent`: the ticks by which its fuse starts earlier than an attacker's, its shortest press to
    release, and an attacker's. `of` is its row of the value tables."""
    under = jnp.asarray(under, jnp.bool_)
    way = under.astype(jnp.int32)
    bot = self._bot[agent].astype(jnp.int32)
    usual = self._kind_release[kind, way]
    shortest = self._item_release[of, bot, self._stock[agent].astype(jnp.int32), way]
    # A fuse that the pin starts has the item's own time; any other starts at the release.
    own = self._fuse_start[kind, 0] - self._item_fuse[of, bot]
    earlier = jnp.where(self._from_pin[kind] & ~impact & ~under, own, usual - shortest)
    return earlier, shortest, usual


def _expl_airborne(self: Any, of: Any, impact: Any, seconds: Any) -> Any:
    """The ticks from the release to the blast of a grenade that lands after `seconds`, when its fuse starts at the
    release: its fuse, or the flight for one that goes off at its first contact."""
    flight = jnp.maximum(jnp.round(jnp.nan_to_num(seconds) / TICK).astype(jnp.int32), 1)
    return jnp.where((self._fuse[of] > 0) & ~impact, self._fuse[of], flight)


def _expl_held(release: Any, times: tuple[Any, Any, Any]) -> Any:
    """`release`, the ticks from the press in the landing table, for a throw with `times` (`_bot_times`): a cooked
    grenade leaves as much earlier as its fuse starts, and none sooner than the thrower can release."""
    earlier, shortest, usual = times
    cooked = jnp.maximum(release - earlier, shortest)
    return jnp.where(release > usual, cooked, jnp.where(shortest != usual, shortest, release))


def _expl_entry(  # noqa: PLR0917
    self: Any, batch: JaxBatch, core: State, entry: Any, times: tuple[Any, Any, Any], impact: Any = False
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """The landing table at `entry` as the panes of the round are now: whether there is a throw, its landing point,
    the seconds to the first touch, the ticks to the release and to the blast, and its row of `_through` while it
    meets a whole pane (-1: none). `impact` marks the frags that go off at their first contact, whose `entry` is of
    `_contact_entry`."""
    shift = jnp.where(impact, _CONTACT_SHIFT, 0)

    def timed(release: Any, blast: Any) -> tuple[Any, Any]:
        release = release - shift
        return self._held(release, times), blast - shift - times[0]

    own = (
        self._land_valid[entry],
        self._land_point[entry],
        self._land_air[entry],
        *timed(self._land_release[entry], self._land_blast[entry]),
    )
    if self._through is None or self._through_row is None:
        return *own, jnp.full(own[0].shape, -1, jnp.int32)
    row = self._through_row[entry]
    panes = self._through["panes"][jnp.maximum(row, 0)]
    # A throw through a door that slides was worked out with the door gone: it needs the door fully up.
    lift = breakage.opening(batch._breaking, 0, core["breaking_taken"])
    full = batch._breaking.slide[0, :, 2]
    gone = jnp.where(full > 0.0, lift >= full, lift > 0.0)
    opened = (row >= 0) & ((panes < 0) | gone[jnp.maximum(panes, 0)]).all(axis=-1)
    free = [self._through[k][jnp.maximum(row, 0)] for k in ("point", "air", "release", "blast")]
    free[2], free[3] = timed(free[2], free[3])
    point, air, release, blast = (
        jnp.where(opened.reshape(opened.shape + (1,) * (a.ndim - opened.ndim)), a, b)
        for a, b in zip(free, own[1:], strict=True)
    )
    # A frag that goes off at its first contact flies on behind a whole pane.
    first = jnp.maximum(row, 0)
    beyond = impact & (row >= 0) & ~opened
    point = jnp.where(jnp.asarray(beyond)[..., None], self._through["past"][first], point)
    blast = jnp.where(beyond, release + self._through["past_ticks"][first], blast)
    valid = jnp.where(beyond, self._through["past_valid"][first], own[0])
    return valid | opened, point, air, release, blast, jnp.where(opened, -1, row)


def _expl_shift(self: Any, batch: JaxBatch, point: Any, area: Any, shift: Any) -> tuple[Any, Any]:
    """Where a landing `point` over `area` ends when the grenade is carried `shift` (x, y) further, and the area
    there: it stops at the last of `SHIFT_STEPS` points before a wall. It keeps its height over the floor."""
    rects, heights, grid = self._floor
    shares = jnp.linspace(0.0, 1.0, SHIFT_STEPS + 1)
    flat = point[None, :2] + shares[:, None] * shift[None]
    points = jnp.concatenate([flat, jnp.broadcast_to(point[2], (SHIFT_STEPS + 1, 1))], axis=1)
    where, covered, under = area_under(jnp, points, rects, heights, grid)
    if batch._hull_grid is None:
        source = jnp.where(covered[0], where[0], area)
        clear = covered & (self._sight[source, where] | (where == source))
    else:
        # What stops a grenade on the way: walls, glass and fences, at the height of the eyes as in the table.
        up = jnp.asarray([0.0, 0.0, EYE_HEIGHT])
        clear = covered & blast_lines(batch._hull_grid, batch._solid_grid, point + up, points + up, SHIFT_REACH)
    # The last point of the clear run from the start; a start over no area does not move.
    last = jnp.maximum(jnp.cumprod(clear.astype(jnp.int32)).sum() - 1, 0)
    moved = jnp.concatenate([flat[last], (point[2] + under[last] - under[0])[None]])
    return jnp.where(last > 0, moved, point), jnp.where(last > 0, where[last], area)


def _expl_leave(  # noqa: PLR0917
    self: Any,
    batch: JaxBatch,
    own: State,
    core: State,
    leaves: Any,
    lying: Any,
    blast_tick: Any,
    tick: Any,
    velocity: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """For the command slots whose grenade leaves the hand now (`leaves`): whether the thrower has a throw at the
    target from where they are now, and for all slots the landing points, the seconds to the first touch, the
    ticks of the blasts and the panes on the way (`_entry`), those throws read again. The aim leads for the
    thrower's `velocity`, as `grenadeenv.aimed` does, so the grenade still lands at the target. The fuse runs on,
    so a grenade that would land after its end goes off on the way there."""
    thrower, kind = own["command_agent"], own["command_kind"]
    where = core["area_index"][thrower]
    entry = (lying[thrower], where, self._land_target[jnp.maximum(own["command_target"], 0)], self._land_kind[kind])
    impact = self._contact_of(own["land_item"]) if "land_item" in own else jnp.zeros(kind.shape, jnp.bool_)
    of = self._profile(kind, own["land_item"]) if "land_item" in own else kind
    times = self._bot_times(thrower, kind, of, impact)
    valid, lands, still, release, blast, row = self._entry(
        batch, core, self._contact_entry(entry, impact), times, impact
    )
    flight = jnp.maximum(blast - release, 1)
    if "command_at" in own:
        # A point that the thrower chose, by the arc that it tested.
        at = own["command_at"]
        chosen = jnp.isfinite(at).all(axis=-1)
        valid, row = valid | chosen, jnp.where(chosen, -1, row)
        lands = jnp.where(chosen[:, None], at[:, :3], lands)
        still = jnp.where(chosen, at[:, 3], still)
        flight = jnp.where(chosen, self._airborne(of, impact, at[:, 3]), flight)
    again = leaves & valid
    # On a low arc the time in the air goes with the distance of the point aimed at. A high arc keeps its time.
    way = lands[:, :2] - core["positions"][thrower, :2]
    far = jnp.maximum(jnp.linalg.norm(way, axis=-1), 1.0)
    speed = self._throw_speeds[lying[thrower], kind]
    low = far >= math.sqrt(0.5) * speed * still
    air = still
    for _ in range(LEAD_PASSES):
        share = jnp.linalg.norm(way - velocity[thrower] * air[:, None], axis=-1) / far
        air = jnp.where(low, still * share, still)
    flight = jnp.maximum(flight + jnp.round((air - still) / TICK).astype(flight.dtype), 1)
    blast_tick = jnp.where(again & ~(self._from_pin[kind] & ~impact), tick + flight, blast_tick)
    air = jnp.where(again, air, own["land_air"])
    left = (blast_tick - tick) * TICK
    share = jnp.where(left + TICK < air, left / jnp.maximum(air, TICK), 1.0)[:, None]
    hand = core["positions"][thrower] + jnp.asarray([0.0, 0.0, EYE_HEIGHT])
    point = jnp.where(again[:, None], hand + (lands - hand) * share, own["land_point"])
    return again, point.astype(own["land_point"].dtype), air, blast_tick, jnp.where(again, row, own["land_row"])


def _expl_carry(  # noqa: PLR0917 - the pieces of one call
    self: Any, batch: JaxBatch, leaves: Any, points: Any, targets: Any, carried: Any, chosen: Any
) -> tuple[Any, Any]:
    """The landing points and areas of all command slots after the grenades of the slots `leaves` left the hand,
    each `carried` (x, y) by its thrower. The slots `chosen` landed at a point of the thrower's choice: they fall to
    the floor under it, in its area. It shifts one grenade a pass: most ticks have none, so they cost none."""

    def shift(loop: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
        left, points, targets = loop
        i = jnp.argmax(left)
        start, over = points[i], targets[i]
        if chosen is not None:
            area, covered, under = area_under(jnp, start[None], *self._floor)
            falls = chosen[i] & covered[0]
            start = jnp.where(falls, start.at[2].set(under[0] + LAND_HEIGHT), start)
            over = jnp.where(falls, area[0], over)
        point, where = self._shift(batch, start, over, carried[i])
        return left.at[i].set(False), points.at[i].set(point), targets.at[i].set(where.astype(targets.dtype))

    _, points, targets = jax.lax.while_loop(lambda loop: loop[0].any(), shift, (leaves, points, targets))
    return points, targets


def _expl_trigger(self: Any, batch: JaxBatch, core: State, own: State, lost: Any, tick: Any) -> tuple[State, Any]:  # noqa: PLR0917
    """The players' charges before this tick's blasts: those of the dead are gone, a trigger that is asked for is
    taken in hand, and the first charge whose fuse ends goes into the slot of the charges. Returns the hook state
    and which players press the trigger for a new charge (their hands are then busy until the press)."""
    agents = lost.shape[0]
    # A player's last charge is in the first column, so the one before it moves up when that one is gone.
    up = (own["charge_state"][:agents] == NO_CHARGE) & (own["charge_state"][agents:] != NO_CHARGE)
    own = {**own, **_next_charge({k: own[k] for k in CHARGE_KEYS}, up)}
    lost, alive = jnp.tile(lost, CHARGES), jnp.tile(core["alive"], CHARGES)
    state, when = own["charge_state"], own["charge_tick"]
    items = jnp.tile(core["kit_items"][:, C4, 0], CHARGES) if "charge_item" in own else None
    of = jnp.full(state.shape, C4) if items is None else self._profile(C4, items)
    fuse = self._fuse[of]
    # The fuse runs from the press on, and from then on the owner's death does not matter.
    pressed = (state == SET_OFF) & (tick > when - fuse)
    orphaned = lost & ~pressed & (state != NO_CHARGE) & (state != OWNERLESS)
    # With no charge out, the tick says from when on the next one can be used (`_plant_and_take_back`).
    when = jnp.where(lost & (state == NO_CHARGE), tick, when)
    # The death was in the tick before this one.
    when = jnp.where(orphaned, tick - 1 + round(OWNERLESS_SECONDS / TICK), when)
    state = jnp.where(orphaned, OWNERLESS, state)
    state = jnp.where((state == OWNERLESS) & (when <= tick), NO_CHARGE, state)
    asked = core.get("detonate_request")
    live = ~core["round_over"]
    pulls = jnp.zeros_like(lost) if asked is None else live & jnp.tile(asked, CHARGES) & alive & (state == LYING)
    if self.charge_hold:
        # The trigger waits while the blast would reach its owner. Who is asked casts the line, and nobody else.
        at, mine = own["charge_at"], jnp.arange(lost.shape[0])
        owner = mine % agents
        kinds = jnp.full(lost.shape, C4)
        reached = self._shares(batch, pulls, at, kinds, own["charge_area"], core, {}, of)[mine, owner] > 0.0
        near = jnp.linalg.norm(batch._eyes(core)[owner] - at - self._rise[C4], axis=-1) < self._radius[of]
        pulls = pulls & ~jnp.tile((reached & near).reshape(CHARGES, agents).any(axis=0), CHARGES)
    # Until the trigger is ready after the throw the player still has it in hand; later the gun is in hand again.
    # One press sets off all charges of the player.
    ready = jnp.tile(jnp.where(state == LYING, when, 0).reshape(CHARGES, agents).max(axis=0), CHARGES)
    press = jnp.where(tick < ready, ready, tick + TRIGGER_DRAW_TICKS)
    state, when = jnp.where(pulls, SET_OFF, state), jnp.where(pulls, press + fuse, when).astype(when.dtype)
    due = live & ((state == SET_OFF) | (state == HIT)) & (when <= tick)
    first, slot = jnp.argmax(due), self.charge_slot
    goes, owner = due.any(), first % agents
    centre, source = own["charge_at"][first] + self._rise[C4], own["charge_area"][first]
    near_order = self._order_near(batch, core, goes, centre, source, own["charge_order"][owner])
    out = {
        **own,
        "charge_state": state.at[first].set(jnp.where(goes, NO_CHARGE, state[first])),
        "charge_tick": when,
        # What a utility order for a charge counts (`utilityorder`).
        "charge_blast_tick": own["charge_blast_tick"]
        .at[owner]
        .set(jnp.where(goes, tick, own["charge_blast_tick"][owner])),
        "charge_near": own["charge_near"].at[owner].set(jnp.where(goes, near_order, own["charge_near"][owner])),
    }
    fill = {
        "command_agent": owner,
        "command_kind": C4,
        "command_target": own["charge_area"][first],
        "command_state": PENDING,
        "blast_tick": tick,
        "land_point": own["charge_at"][first],
    }
    if items is not None:
        out["charge_item"] = items.astype(own["charge_item"].dtype)
        fill["land_item"] = items[first]
    for name, value in fill.items():
        out[name] = own[name].at[slot].set(jnp.where(goes, value, own[name][slot]))
    return out, pulls[:agents]


def _expl_surfaces(self: Any, batch: JaxBatch, core: State, eyes: Any, ways: Any) -> tuple[Any, Any, Any, Any]:
    """Where the ray from each eye (A x 3) along each of its `ways` (A x W x 3, unit) meets a surface that a charge
    sticks to, within `PLANT_REACH`: whether it does and how far away the last open place before it is (A x W),
    whether the surface is a weapon cache, and the row of the breakable that it is (-1: none).

    A surface is a solid box of the sight field (walls, floors, ceilings, solid props), at any slope, and whatever
    breaks and is still whole, a pane too."""
    steps = jnp.arange(1, round(PLANT_REACH / PLANT_STEP) + 1, dtype=jnp.float32) * PLANT_STEP
    far, pane = jnp.full(ways.shape[:-1], jnp.inf, jnp.float32), jnp.full(ways.shape[:-1], -1, jnp.int32)
    points = eyes[:, None, None] + ways[:, :, None] * steps[:, None]
    table, broken = batch._breaking, jnp.zeros(points.shape[:-1], jnp.bool_)
    if table is not None:
        whole, which, broken = jax.vmap(
            lambda eye, own, at: breakage.surfaces(table, 0, core["breaking_taken"], eye, own, at, PLANT_REACH)
        )(eyes, ways, points)
    if batch._sight_grid is not None:
        solid = _boxes_solid(batch._sight_grid, points) & ~broken
        far = jnp.where(solid.any(axis=-1), steps[jnp.argmax(solid, axis=-1)] - PLANT_STEP, jnp.inf)
    if table is not None:
        # A board fills the boxes of the sight field that it touches, so it can begin a box before its own face.
        on = whole <= far + 2.0 * breakage.CELL
        pane, far = jnp.where(jnp.isfinite(whole) & on, which, -1), jnp.minimum(far, whole)
    box = jnp.zeros(far.shape, jnp.bool_)
    if self.has_cache:
        low, high = (self._cache_at + jnp.asarray(corner) for corner in CACHE_BOX)
        met, enter = jax.vmap(lambda eye, own: jax.vmap(lambda way: ray_box(low, high, eye, way))(own))(eyes, ways)
        cache = jnp.where(met & self._is_cache & (enter <= PLANT_REACH), enter, jnp.inf).min(axis=-1)
        box = cache < far
        pane, far = jnp.where(box, -1, pane), jnp.minimum(far, cache)
    return jnp.isfinite(far), far, box, pane


def _expl_plant_and_take_back(  # noqa: PLR0915
    self: Any, batch: JaxBatch, core: State, own: State, charge: State, *, count: Any, tick: Any
) -> tuple[State, State, State, Any, Any]:
    """The players who hold the plant button down, and those who press use on their lying charge. Returns the hook
    state, the core, the charges, the counts and until when (seconds) planting keeps the hands (NaN: not).

    Static read of `CINSRemoteBase`: a C4 (not an IED, so only the attackers) sticks where the view meets a surface
    within `PLANT_REACH`, `PLANT_SECONDS` after the press; the button has to stay down and the surface in view, else
    the player keeps the charge. Static read of `CGrenadeRemoteBase::Use`: the owner takes a charge that is not set
    off back into the kit at once."""
    eyes, area, agents = batch._eyes(core), core["area_index"], jnp.arange(count.shape[0])
    live = core["alive"] & ~core["round_over"]
    if batch._breaking is not None:
        gone = breakage.drops(batch._breaking, 0, core["breaking_taken"], charge["charge_pane"])
        charge = {**charge, "charge_state": jnp.where(gone, NO_CHARGE, charge["charge_state"])}
        charge["charge_pane"] = jnp.where(gone, -1, charge["charge_pane"])
    slot = self._static_slots + agents
    idle = (own["command_state"][slot] != PENDING) & (own["command_state"][slot] != WAITING)
    idle = idle | (own["command_tick"][slot] < 0)
    ready = _can_lay(charge, tick)
    # With the eyes under water or the weapon down nobody plants (`_take_requests`).
    able = live & self._may_attack(core) & self._plants & (count[:, C4] > 0) & ready & idle

    view = core.get("view")
    angles = jnp.radians(jnp.full((agents.shape[0], 2), jnp.nan) if view is None else view)
    seen = jnp.isfinite(angles).all(axis=-1)
    yaw, pitch = jnp.nan_to_num(angles).T
    looks = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)
    ways = jnp.broadcast_to(jnp.asarray(PLANT_WAYS), (agents.shape[0], *PLANT_WAYS.shape))
    if self.has_cache:
        # Straight at the box of the nearest cache too.
        low, high = (self._cache_at + jnp.asarray(corner) for corner in CACHE_BOX)
        near = jnp.clip(eyes[:, None], low + 2.0, high - 2.0) - eyes[:, None]
        gaps = jnp.where(self._is_cache, jnp.linalg.norm(near, axis=-1), jnp.inf)
        nearest = near[agents, jnp.argmin(gaps, axis=-1)]
        straight = nearest / jnp.maximum(jnp.linalg.norm(nearest, axis=-1, keepdims=True), 1e-6)
        ways = jnp.concatenate([ways, straight[:, None]], axis=1)
    meets, far, box, panes = self._surfaces(batch, core, eyes, jnp.concatenate([looks[:, None], ways], axis=1))
    # The surface that the player picks: the cache before all others, else the one nearest to its view.
    turn = (ways * looks[:, None]).sum(axis=-1) + 4.0 * box[:, 1:]
    turn = jnp.where(meets[:, 1:] & (far[:, 1:] <= PLANT_PICK), turn, -jnp.inf)
    best = 1 + jnp.argmax(turn, axis=-1)
    picks = jnp.isfinite(turn).any(axis=-1)
    # Where no motor turns a view (a bot with no level 0), the player looks at what it picked.
    way = jnp.where(seen, 0, best)
    lines = jnp.concatenate([looks[:, None], ways], axis=1)
    points = eyes[:, None] + lines * jnp.where(meets, far, 0.0)[..., None]
    holds = able & core["plant_request"] & meets[agents, way] & (seen | picks)
    started = jnp.where(holds, jnp.where(own["plant_start"] < 0, tick, own["plant_start"]), -1)
    sticks = holds & (tick - started >= PLANT_TICKS)
    # A blast starts over the point where a grenade lies; this one's origin is on the surface.
    stuck = points[agents, way] - jnp.asarray([0.0, 0.0, REST_HEIGHT])

    lies = charge["charge_state"] == LYING
    origin = charge["charge_at"] + jnp.asarray([0.0, 0.0, REST_HEIGHT])
    own_eyes = jnp.tile(eyes, (CHARGES, 1))
    toward = origin - own_eyes
    toward = toward / jnp.maximum(jnp.linalg.norm(toward, axis=-1, keepdims=True), 1e-6)
    looks = jnp.where(jnp.tile(seen, CHARGES)[:, None], jnp.tile(looks, (CHARGES, 1)), toward)
    found = jax.vmap(lambda eye, look, at: finds_own(batch._hull_grid, eye, look, at, CHARGE_BOX))(
        own_eyes, looks, origin
    )
    # One use takes one charge.
    takes = jnp.tile(live & core["take_back_request"], CHARGES) & lies & found
    takes = takes.at[agents.shape[0] :].set(takes[agents.shape[0] :] & ~takes[: agents.shape[0]])
    taken = takes.reshape(CHARGES, -1).any(axis=0)
    # With the trigger still in hand it is put away and the charge drawn; with a gun in hand nothing waits.
    of = self._profile(C4, own["charge_item"]) if "charge_item" in own else C4
    next_use = jnp.where(charge["charge_tick"] > tick, tick + self._charge_times[of, 2], tick)
    count = count.at[:, C4].add(taken.astype(count.dtype) - sticks.astype(count.dtype))
    charge = {
        **charge,
        "charge_state": jnp.where(takes, NO_CHARGE, charge["charge_state"]),
        "charge_tick": jnp.where(takes, next_use, charge["charge_tick"]),
    }
    laid = {"charge_state": LYING, "charge_tick": tick + PLANT_READY_TICKS, "charge_at": stuck, "charge_area": area}
    laid["charge_pane"] = panes[agents, way]
    charge = _lay(charge, sticks, laid)
    # The player's own command slot says what it laid last, where and when, as after a throw (`utilityorder`).
    own, fill = (
        dict(own),
        {
            "command_kind": C4,
            "command_target": area,
            "command_tick": started,
            "command_state": GONE_OFF,
            "blast_tick": tick,
        },
    )
    for name, value in fill.items():
        own[name] = own[name].at[slot].set(jnp.where(sticks, value, own[name][slot]))
    busy = jnp.where(holds, (started + PLANT_TICKS).astype(jnp.float32) * TICK, jnp.nan)
    busy = jnp.where((own["plant_start"] >= 0) & ~holds, jnp.asarray(tick, jnp.float32) * TICK, busy)
    own["plant_start"] = jnp.where(sticks, -1, started)
    lies = charge["charge_state"][: agents.shape[0]] == LYING
    core = {
        **core,
        "can_plant": able & ~sticks & picks,
        "plant_point": jnp.where(picks[:, None], points[agents, best], 0.0),
        "charge_lies": lies,
        "charge_point": charge["charge_at"][: agents.shape[0]] + jnp.asarray([0.0, 0.0, REST_HEIGHT]),
    }
    return own, core, charge, count, busy


def _expl_no_dangers(self: Any, rounds: int, agents: int) -> dict[str, Any]:
    """The core state of `_dangers` with nothing on the ground; empty when no bot runs from it."""
    if not self.bots_flee:
        return {}
    rows = agents * DANGERS
    return {
        "danger_at": np.full((rounds, rows, 3), np.nan, dtype=np.float32),
        "danger_radius": np.zeros((rounds, rows), dtype=np.float32),
        "danger_open": np.zeros((rounds, agents, rows), dtype=bool),
    }


def _expl_rests(self: Any, own: State, release: Any, air: Any, tick: Any) -> Any:
    """Whether each player's last grenade lies on the ground and has still to go off. `release` and `air` are the
    players' own."""
    mine = slice(self._static_slots, None)
    lies = (release >= 0) & (tick >= release + jnp.round(air / TICK).astype(release.dtype))
    if "drop_tick" in own:
        # A grenade that its holder dropped lies where they died; one that is still in the hand lies nowhere.
        lies = jnp.where(own["local"][mine], own["drop_tick"][mine] >= 0, lies)
    return lies & (own["command_state"][mine] == PENDING) & (own["blast_tick"][mine] > tick)


def _expl_sets_off(self: Any, by: Any) -> Any:
    """Whose lying grenades a blast of player `by` can set off, per player: those of the enemy, its own, and those
    of its team-mates where `mp_friendlyfire_explosives` is on."""
    return (self._team != self._team[by]) | (jnp.arange(self._team.shape[0]) == by) | self._mates_set_off


def _expl_set_off(self: Any, loose: State, blast_tick: Any, hurt: Any, by: Any, waits: Any) -> tuple[State, Any]:  # noqa: PLR0917
    """The players' lying grenades after a blast of player `by` that took `hurt` from each (0: it did not reach it),
    and when each goes off: one that holds no more does so `waits` later and is `by`'s from then on.

    Static read of `CBaseDetonator::OnTakeDamage` and `Event_Killed`: the damage of several blasts adds up, and a
    grenade that is set off takes no more."""
    intact = loose["loose_left"] > 0.0
    left = jnp.where(intact, loose["loose_left"] - hurt, loose["loose_left"])
    goes = intact & (left <= 0.0)
    mine = blast_tick[self._static_slots :]
    blast_tick = blast_tick.at[self._static_slots :].set(jnp.where(goes, waits, mine).astype(mine.dtype))
    return {"loose_left": left, "loose_by": jnp.where(goes, by, loose["loose_by"]).astype(jnp.int32)}, blast_tick


def _expl_dangers(  # noqa: PLR0917
    self: Any, own: State, core: State, tick: Any, points: Any, release: Any, air: Any, sources: Any
) -> State:
    """What lies on the ground and will hurt who is near: a row for each player's last grenade, then one for each
    charge that a player can have out. Its place (NaN for none), its damage radius, and who has a line to it
    (agents x rows, by nav area)."""
    mine = slice(self._static_slots, None)
    kind, release = own["command_kind"][mine], release[mine]
    lies, at, area = self._rests(own, release, air[mine], tick), points[mine], sources[mine]
    if "drop_tick" in own:
        dropped = own["drop_tick"][mine] >= 0
        at = jnp.where(dropped[:, None], own["drop_at"][mine], at)
        area = jnp.where(dropped, own["drop_area"][mine], area)
    of = self._profile(kind, own["land_item"][mine]) if "land_item" in own else kind
    lies &= (self._damage[of] > 0.0) & (self._radius[of] > 0.0) & (kind != LAUNCHER)
    nowhere = jnp.full_like(points[mine], jnp.nan)
    charge_at, charge_area = jnp.tile(nowhere, (CHARGES, 1)), jnp.tile(jnp.zeros_like(kind), CHARGES)
    charge_radius = jnp.zeros(charge_area.shape, jnp.float32)
    if self.features.c4:
        charge_at = jnp.where((own["charge_state"] != NO_CHARGE)[:, None], own["charge_at"], jnp.nan)
        charged = self._profile(C4, own["charge_item"]) if "charge_item" in own else C4
        charge_area = own["charge_area"]
        charge_radius += self._radius[charged]
    here, areas = core["area_index"], jnp.concatenate([area, charge_area])
    places = jnp.concatenate([jnp.where(lies[:, None], at, nowhere), charge_at])
    return {
        "danger_at": places.astype(jnp.float32),
        "danger_radius": jnp.concatenate([self._radius[of], charge_radius]).astype(jnp.float32),
        "danger_open": self._sight[here[:, None], areas] | (here[:, None] == areas[None, :]),
    }


def _expl_past_boards(batch: JaxBatch, core: State, field: tuple[Any, Any]) -> Callable[[Any, Any], Any]:
    # A line past a broken board is read a box higher, as `blast_lines` does, for the floor under the blast.
    table, taken, up = batch._breaking, core["breaking_taken"], jnp.asarray([0.0, 0.0, RISE])
    return lambda a, ends: jax.vmap(lambda b: breakage.past_boards(table, 0, taken, a + up, b, field))(ends)


def _expl_open_lines(  # noqa: PLR0917
    self: Any, batch: JaxBatch, core: State, kind: Any, source: Any, start: Any, ends: Any, areas: Any
) -> tuple[Any, Any]:
    """Whether no wall stops the line of a blast of `kind` (a row of the value tables) from `start`, in the area
    `source`, to each of `ends` (N x 3, in `areas`), and whether a whole pane or board shuts it (`_shares`,
    `_order_near`)."""
    if batch._hull_grid is None:
        assert self._blast is not None
        clear = self._blast[self._blast_row[kind], source][areas]
    else:
        clear = blast_lines(batch._hull_grid, batch._blast_grid, start, ends, self._line_reach)
    shut = jnp.zeros(clear.shape, jnp.bool_)
    field = batch._blast_grid
    if batch._breaking is not None and field is not None:
        # The field holds only the glass that never breaks. What breaks stops a blast as long as it is whole.
        table, taken = batch._breaking, core["breaking_taken"]
        shut, whole = breakage.crossed(table, 0, taken, start, ends)
        clear = (clear | self._past_boards(batch, core, field)(start, ends)) & ~whole
    return clear, shut


def _expl_order_near(  # noqa: PLR0917
    self: Any, batch: JaxBatch, core: State, goes: Any, centre: Any, source: Any, wanted: Any
) -> Any:
    """Whether the charge that explodes now (`goes`) at `centre`, in the area `source`, would kill a standing
    player in the nav area with the id `wanted`: one at the area's nearest point or at its middle, near enough
    (`kill_distance`) and with a line that the blast gets through. Only an explosion with an order casts a line."""
    row = self._area_index[jnp.clip(wanted, 0, self._area_index.shape[0] - 1)]
    known = (wanted >= 0) & (wanted < self._area_index.shape[0]) & (row >= 0)
    box = self._area_boxes[row]
    feet = jnp.stack([jnp.clip(centre, box[:3], box[3:]), self._centers[row]])
    ends = feet + jnp.asarray([0.0, 0.0, STAND_EYE_HEIGHT])
    away = jnp.linalg.norm(ends - centre, axis=-1)
    close = away <= self._kill_distance

    def cast(_: Any) -> tuple[Any, Any]:
        clear, shut = self._open_lines(batch, core, C4, source, centre, ends, jnp.stack([row, row]))
        through = (clear | (away <= self._penetration[C4])) & ~shut
        return jnp.zeros((), jnp.bool_), (close & through).any()

    off = jnp.zeros((), jnp.bool_)
    return jax.lax.while_loop(lambda loop: loop[0], cast, (goes & known & close.any(), off))[1]


def _expl_shares(  # noqa: PLR0915, PLR0917
    self: Any,
    batch: JaxBatch,
    needed: Any,
    points: Any,
    kinds: Any,
    sources: Any,
    core: State,
    charge: State,
    profiles: Any = None,
    loose: tuple[Any, Any, Any] | None = None,
) -> Any:
    """N x A: the share of the damage of each explosion that its line to each living player's eye lets through:
    1 in the open, 0 behind a wall, less behind another player or a wall near the explosion (a flash:
    `mapgen.sim.flashlines`). `needed` marks the explosions of this tick (the others get 0) at `points` (N x 3), of
    `kinds`, in the areas `sources`. On a map with caches one column for the cache of each stage follows the players
    (0 for a stage with none), then with `loose` (which lie, from where a line to them ends, their areas) one for
    each player's grenade, and with `charge` (the hook's charges, empty without them) one column for the charge
    of each player comes last. It works on one explosion a pass: most ticks have none, so they cast no line.
    `profiles` are the rows of the value tables (`_profile`) of the first explosions; the others go by their
    kind."""
    of = kinds if profiles is None else kinds.at[: profiles.shape[0]].set(profiles)
    pierces = self._penetration[of]
    eyes, alive = batch._eyes(core), core["alive"]
    feet = jnp.concatenate([core["positions"][:, :2], core["eye_z"][:, None]], axis=-1)
    up = eyes[:, 2] - feet[:, 2]
    crouched = up < (STAND_EYE_HEIGHT + CROUCH_EYE_HEIGHT) / 2
    prone = up < (CROUCH_EYE_HEIGHT + PRONE_EYE_HEIGHT) / 2
    stand, crouch, lie = STANCE_HEIGHTS
    heights = jnp.where(prone, lie, jnp.where(crouched, crouch, stand)).astype(jnp.float32)
    area, grid = core["area_index"], batch._hull_grid
    hurts, solid = alive, alive
    if self.has_cache:
        stages = self._is_cache.shape[0]
        feet = jnp.concatenate([feet, self._cache_at])
        heights = jnp.concatenate([heights, jnp.zeros(stages, heights.dtype)])
        area = jnp.concatenate([area, self._cache_area])
        hurts = jnp.concatenate([alive, self._is_cache])
        solid = jnp.concatenate([alive, jnp.zeros(stages, jnp.bool_)])
    if loose is not None:
        lies, tops, inside = loose
        feet, area = jnp.concatenate([feet, tops]), jnp.concatenate([area, inside])
        heights = jnp.concatenate([heights, jnp.zeros(lies.shape, heights.dtype)])
        hurts, solid = jnp.concatenate([hurts, lies]), jnp.concatenate([solid, jnp.zeros_like(lies)])
    if charge:
        lies = charge["charge_state"] == LYING
        feet = jnp.concatenate([feet, charge["charge_at"]])
        heights = jnp.concatenate([heights, jnp.zeros(lies.shape, heights.dtype)])
        area = jnp.concatenate([area, charge["charge_area"]])
        hurts, solid = jnp.concatenate([hurts, lies]), jnp.concatenate([solid, jnp.zeros_like(lies)])

    def cast(loop: tuple[Any, Any]) -> tuple[Any, Any]:
        left, shares = loop
        i = jnp.argmax(left)
        start = points[i] + self._rise[kinds[i]]
        ends = jnp.concatenate([eyes, self._cache_points(start)]) if self.has_cache else eyes
        if loose is not None:
            ends = jnp.concatenate([ends, loose[1]])
        if charge:
            ends = jnp.concatenate([ends, charge["charge_at"] + self._rise[C4]])
        clear, shut = self._open_lines(batch, core, of[i], sources[i], start, ends, area)
        behind = players_on_line(start, ends, feet, heights, solid)
        near = jnp.linalg.norm(ends - start, axis=-1) <= pierces[i]
        share = jnp.where(clear & ~behind, 1.0, 1.0 - BODY_SHARE)
        share = jnp.where(hurts & (clear | near) & ~shut, share, 0.0)
        return left.at[i].set(False), shares.at[i].set(share.astype(shares.dtype))

    def flash(loop: tuple[Any, Any]) -> tuple[Any, Any]:
        left, shares = loop
        i = jnp.argmax(left)
        start, players = points[i] + self._rise[kinds[i]], alive.shape[0]
        line = (start, eyes, feet[:players], heights[:players], alive)
        if grid is None:
            assert self._blast is not None
            share = self._blast[kinds[i], sources[i]][area[:players]] & ~players_on_line(*line)
        else:
            view = batch._flash_grid
            past = None if batch._breaking is None or view is None else self._past_boards(batch, core, view)
            share = flash_shares(grid, view, *line, self._line_reach, past)
        share = jnp.where(alive, share, 0.0).astype(shares.dtype)
        return left.at[i].set(False), shares.at[i, :players].set(share)

    # The lines of a flash cost more than those of a blast, so they have a loop of their own.
    flashes = needed & (kinds == FLASH)
    shares = jnp.zeros((needed.shape[0], hurts.shape[0]), jnp.float32)
    shares = jax.lax.while_loop(lambda loop: loop[0].any(), cast, (needed & ~flashes, shares))[1]
    if self.features.flash:
        shares = jax.lax.while_loop(lambda loop: loop[0].any(), flash, (flashes, shares))[1]
    return shares


def _expl_breaks(  # noqa: PLR0917
    self: Any,
    batch: JaxBatch,
    core: State,
    own: State,
    blasts: Any,
    spots: Any,
    kinds: Any,
    thrown: Any,
    tick: Any,
    of: Any,
) -> Any:
    """D: the damage that the breakables of the map have taken after this tick's `blasts` (N) at `spots`, and after
    the grenades in the air (`thrown`, N) flew on. A grenade does its damage to all that it touches on its arc from
    the hand to its first contact with the ground."""
    table, taken = batch._breaking, core["breaking_taken"]
    assert table is not None
    lost = jnp.zeros(taken.shape, jnp.float32)
    if batch._hull_grid is not None:
        field = (batch._hull_grid, batch._blast_grid)
        starts, radius = spots + self._rise[kinds], self._radius[of]
        lost = jax.vmap(lambda goes, at, r, d: breakage.blasted(table, taken, goes, at, r, d, self._line_reach, field))(
            blasts, starts, radius, self._damage[of]
        ).sum(axis=0)
    after = breakage.hurt(table, 0, taken, lost, "blast", values=batch.play_values)
    if not self.policy_throws:
        return after
    since = (tick - own["land_release"] - own["land_late"]).astype(jnp.float32) * TICK
    air, hand, point = own["land_air"], own["land_from"], own["land_point"]
    flies = thrown & (since >= 0.0) & (since < air)

    def at(seconds: Any) -> Any:
        left = jnp.clip(seconds, 0.0, air)
        up = 0.5 * self._fall[kinds] * left * (air - left)
        straight = hand + (point - hand) * (left / jnp.maximum(air, TICK))[:, None]
        return straight.at[:, 2].add(up)

    met = jax.vmap(lambda a, b: breakage.on_line(table, 0, a, b)[0] > 0.0)(at(since), at(since + TICK))
    hits = (met & flies[:, None]).sum(axis=0)
    if self._through is not None:
        # A throw that the table holds for a whole pane: it meets the pane at a known time, also after a contact.
        row = jnp.maximum(own["land_row"], 0)
        when, panes = self._through["after"][row], self._through["panes"][row]
        now = thrown & (own["land_row"] >= 0) & (since >= 0.0)
        meets = now[:, None] & (panes >= 0) & (when >= since[:, None]) & (when < since[:, None] + TICK)
        hits = hits.at[jnp.maximum(panes, 0)].add(meets)
    return breakage.hurt(table, 0, after, hits * breakage.GRENADE_DAMAGE, "club", values=batch.play_values)


def _expl_cache_points(self: Any, start: Any, half_width: float = 0.0) -> Any:
    """S x 3: the point of the cache of each stage that an explosion at `start` is measured to: its middle, or
    `half_width` units from there on the near side."""
    flat = start[:2] - self._cache_at[:, :2]
    away = jnp.linalg.norm(flat, axis=-1, keepdims=True)
    near = self._cache_at[:, :2] + flat / jnp.maximum(away, 1e-6) * jnp.minimum(away, half_width)
    return jnp.concatenate([near, self._cache_at[:, 2:] + CACHE_MIDDLE], axis=-1)


def _expl_cache_loss(self: Any, start: Any, radius: Any, damage: Any, shares: Any, half_width: float = 0.0) -> Any:  # noqa: PLR0917
    """N x S: the health that the cache of each stage loses to each of the explosions measured from `start` (N x 3)
    of `radius` and `damage` (N), of which `shares` (N x S) reaches it, measured `half_width` units from its
    centre."""
    ends = jax.vmap(lambda one: self._cache_points(one, half_width))(start)
    away = jnp.linalg.norm(ends - start[:, None], axis=-1)
    falloff = jnp.maximum(1.0 - away / jnp.maximum(radius, 1.0)[:, None], 0.0)
    return damage[:, None] * falloff * shares


def _expl_cache_row(self: Any, core: State) -> tuple[Any, Any, Any, Any]:
    """The blast of the cache that was destroyed in the last tick as one row for `_shares`: whether there is one,
    where it is, its kind and its area."""
    stage = core["cache_blast"]
    return (
        ((stage >= 0) & ~core["round_over"])[None],
        self._cache_at[stage][None],
        self._cache_kind[None],
        self._cache_area[stage][None],
    )


def _expl_throw_arrays(self: Any, batch: JaxBatch, n: int) -> None:
    """Which areas a throw of each stance reaches on the device, and the column of each target area."""
    throw = np.unpackbits(self.tables.throw, axis=1, count=n).astype(bool)
    lying = np.zeros_like(throw)
    if self.tables.throw_prone is not None:
        lying = np.unpackbits(self.tables.throw_prone, axis=1, count=n).astype(bool)
    self._throw_target = jnp.arange(batch.size(n))
    if self.policy_throws and self.tables.targets is not None:
        # Only the columns of the landing table: nobody throws at another area.
        throw, lying = (np.pad(t[:, self.tables.targets], [(0, 0), (0, 1)]) for t in (throw, lying))
        self._throw_target = self._land_target
    self._throw = jnp.asarray(np.stack([batch.padded(t, False, (0, 1)) for t in (throw, lying)]))


def _expl_setup(self: Any, batch: JaxBatch) -> State:  # noqa: PLR0912, PLR0915
    rounds, agents = batch.alive.shape
    self._with_items = "kit_items" in batch.state
    g = batch.geometry
    n = len(g.ids)
    table = self.command_table(rounds, agents, g.index)
    width = table["command_tick"].shape[1]
    if self.policy_throws:
        table = self._with_victims(self._with_policy_slots(table, agents, charges=self.features.c4), agents)
        # The point that a stock bot throws or fires its launcher at, and the seconds a grenade flies there
        # (`TeamOrders.throw_at`).
        table["command_at"] = np.full((*table["command_tick"].shape, 4), np.nan, dtype=np.float32)
        ids = g.ids.astype(np.int64)
        # Padded to the batch's bucket with -1 (no area), so regions whose nav ids end elsewhere share a shape.
        lookup = np.full(batch.size(int(ids.max()) + 1), -1, dtype=np.int32)
        for area, i in g.index.items():
            lookup[area] = i
        self._area_index = jnp.asarray(lookup)
        # The slots before those of the players; the last of them is that of the charges.
        self._static_slots = width + int(self.features.c4)
        self._landing_arrays(batch)
        shape = table["command_tick"].shape
        table["land_point"] = np.zeros((*shape, 3), dtype=np.float32)
        # The tick a player's grenade leaves the hand (-1: none under way) and the seconds it is then in the air.
        table["land_release"] = np.full(shape, -1, dtype=np.int32)
        # Where the thrower stood at the press.
        table["press_at"] = np.zeros((*shape, 2), dtype=np.float32)
        table["land_air"] = np.zeros(shape, dtype=np.float32)
        # How many ticks after it left the hand its arc starts: 0, or when it flew off a player.
        table["land_late"] = np.zeros(shape, dtype=np.int32)
        # The panes on its way (`_entry`).
        table["land_row"] = np.full(shape, -1, dtype=np.int32)
        # Where its arc starts: the eye of its thrower at that tick, or where it touched a player
        # (`mapgen.sim.directhit`).
        table["land_from"] = np.zeros((*shape, 3), dtype=np.float32)
        # What the blasts have left of what the player's grenade holds, and who set it off (-1: nobody): the
        # game takes that player for its owner from then on.
        table["loose_left"] = np.zeros((rounds, agents), dtype=np.float32)
        table["loose_by"] = np.full((rounds, agents), -1, dtype=np.int32)
        # Where each living agent stood a tick ago (NaN: dead, or no tick yet), for its velocity.
        table["stood_at"] = np.full((rounds, agents, 3), np.nan, dtype=np.float32)
        table["stood_in"] = np.zeros((rounds, agents), dtype=np.int32)
        batch.state.update(self._no_dangers(rounds, agents))
    if self._with_items:
        # The item of the slot's throw or shot (`_items`); -1 for the kind's own values.
        table["land_item"] = np.full(table["command_tick"].shape, -1, dtype=np.int32)
    if self.features.c4:
        # Each player's charge: what it does, from when on the trigger can be pressed (`LYING`) or when it goes off
        # (`SET_OFF`), and where it lies.
        table["charge_state"] = np.full((rounds, CHARGES * agents), NO_CHARGE, dtype=np.int32)
        table["charge_tick"] = np.zeros((rounds, CHARGES * agents), dtype=np.int32)
        table["charge_at"] = np.zeros((rounds, CHARGES * agents, 3), dtype=np.float32)
        table["charge_area"] = np.zeros((rounds, CHARGES * agents), dtype=np.int32)
        # The breakable that it is planted on (its row in `breakage.Breakables`; -1: none).
        table["charge_pane"] = np.full((rounds, CHARGES * agents), -1, dtype=np.int32)
        if "kit_items" in batch.state:
            table["charge_item"] = np.full((rounds, CHARGES * agents), -1, dtype=np.int32)
        # The nav area that the player's order names for a charge (its id, -1: none), and of the player's last
        # charge that exploded the tick (-1: none yet) and whether that was near the ordered area (`utilityorder`).
        table["charge_order"] = np.full((rounds, agents), -1, dtype=np.int32)
        table["charge_blast_tick"] = np.full((rounds, agents), -1, dtype=np.int32)
        table["charge_near"] = np.zeros((rounds, agents), dtype=np.bool_)
        # The tick at which the player pressed the plant button (-1: it is up).
        table["plant_start"] = np.full((rounds, agents), -1, dtype=np.int32)
        for name in ("detonate_request", "plant_request", "take_back_request", "can_plant", "charge_lies"):
            batch.state[name] = np.zeros((rounds, agents), dtype=bool)
        for name in ("plant_point", "charge_point"):
            batch.state[name] = np.zeros((rounds, agents, 3), dtype=np.float32)
    f = jnp.float32
    self._enabled = jnp.asarray(self.features.enabled())
    # The rows by kind, then that of the cache, then one for each item (`_profile`).
    items, of_kind = self._items, self._item_kinds
    # The flash of each row: its radius, its seconds and its hold.
    flashes = [USUAL_FLASH] * (len(self.kinds) + 1) + [
        (v.radius, v.flash_seconds / FLASH_SECONDS_SHARE, v.damage) if k == "flash" else USUAL_FLASH
        for v, k in zip(items, of_kind, strict=True)
    ]
    self._flash = tuple(jnp.asarray(column, jnp.float32) for column in zip(*flashes, strict=True))
    delays = [FLASH_DELAY] * (len(self.kinds) + 1) + [
        v.flash_delay if k == "flash" else FLASH_DELAY for v, k in zip(items, of_kind, strict=True)
    ]
    self._flash_delay = jnp.asarray(delays, jnp.float32)
    fuses = [*self.fuse, 0.0, *(v.fuse for v in items)]
    self._fuse = jnp.asarray([ticks(s) for s in fuses], jnp.int32)
    # The kind whose effect each row has, whether that kind is on, and whether its blast deafens. The theater turns
    # the deafening of the two fire grenades off.
    on = dict(zip(self.kinds, self.features.enabled(), strict=True))
    acts = [ALL_KINDS.index(k) for k in (*self.kinds, "launcher", *self._item_acts)]
    self._acts = jnp.asarray(acts, jnp.int32)
    self._acts_on = jnp.asarray([on.get(ALL_KINDS[a], False) for a in acts], jnp.bool_)
    deaf = [ALL_KINDS[a] not in FIRE_KINDS for a in acts[: len(acts) - len(KIT_LAUNCHERS)]]
    self._deafens = jnp.asarray([*deaf, *(deafens(load_table()[n]) for n in KIT_LAUNCHERS)], jnp.bool_)
    # A dropped grenade runs its fuse; one with no fuse breaks when it reaches the ground.
    self._drop_fuse = jnp.asarray([ticks(s if s > 0.0 else DROP_SECONDS) for s in fuses], jnp.int32)
    self._damage = jnp.asarray([*self.damage, 0.0, *(v.damage for v in items)], f)
    self._radius = jnp.asarray([*self.radius, 0.0, *(v.radius for v in items)], f)
    contact = [v.contact and k == "frag" for v, k in zip(items, of_kind, strict=True)]
    self._item_contact = jnp.asarray([*contact, False], jnp.bool_)
    # What each row does to a player that it touches, and what it keeps of its speed (`thrown.Touch`). The curves
    # are as long as the longest: the last point goes on, and one without points takes nothing.
    touches = [*self.touches, Touch(0.0, ()), *(v.touch for v in items)]
    most = max(2, *(len(t.impact) for t in touches))
    curves = [[*t.impact, *[t.impact[-1] if t.impact else (0.0, 0.0)] * (most - len(t.impact))] for t in touches]
    self._touch_curve = jnp.asarray(curves, f)
    self._elasticity = jnp.asarray([t.elasticity for t in touches], f)
    self._holds = jnp.asarray([*self.holds, math.inf, *(v.holds for v in items)], f)
    # How far over the point of an explosion its line and its distances start. A thrown grenade lies on the floor,
    # so its origin is higher than the point where it lies.
    lying = [0.0 if kind == "launcher" else REST_HEIGHT for kind in self.kinds]
    # The row of the two after the kinds is the blast of a cache.
    self._cache_kind = jnp.asarray(len(lying), jnp.int32)
    rises = (*lying, 0.0, *(0.0 if k == "launcher" else REST_HEIGHT for k in of_kind))
    self._rise = jnp.asarray([[0.0, 0.0, BLAST_RISE + r] for r in rises], f)
    # A wall stops the blast for an eye farther away than this (0 for the fire kinds: every wall stops them).
    self._penetration = jnp.asarray([*self.penetration, 0.0, *(v.penetration for v in items)], f)
    self._line_reach = self.line_reach()
    self._centers = jnp.asarray(batch.padded(g.centers, 0, (0,)), f)
    if self.features.c4:
        self._area_boxes = jnp.asarray(batch.padded(area_boxes(g.rects, g.heights), 0, (0,)), f)
        self._kill_distance = jnp.asarray(self.kill_distance(), f)
    # With a hull field its walls stop a blast (`_shares`), and the area matrices of a whole map are not built.
    self._blast = None
    if batch._hull_grid is None:
        # The last row is the blast of a cache, which has no radius of its own in the tables: the next wider one.
        wider = min(r for r in self.tables.radii if r >= CACHE_BLAST_RADIUS)
        cache = np.unpackbits(self.tables.blast[self.tables.radii.index(wider)], axis=1, count=n).astype(bool)
        matrices, rows = [*self.blast_matrices(n), cache], list(range(len(self.kinds) + 1))
        # An item with the radius of its kind shares the kind's matrix. A fire uses the wider of its two.
        for v, k, act in zip(items, of_kind, self._item_acts, strict=True):
            kind = self.kinds.index(k) if k in self.kinds else FRAG
            radius = max(v.radius, v.area[3]) if act in FIRE_KINDS else v.radius
            own = matrices[kind]
            unused = k == "launcher" and not self.features.launcher
            if radius <= 0.0 or radius == self.radius[kind] or k not in self.kinds or unused:
                rows.append(kind)
                continue
            if radius not in self.tables.radii:
                raise SimCoreError(f"the blast tables hold no radius {radius} of a {k}; build the tables again")
            del own
            rows.append(len(matrices))
            packed = self.tables.blast[self.tables.radii.index(radius)]
            matrices.append(np.unpackbits(packed, axis=1, count=n).astype(bool))
        self._blast_row = jnp.asarray(rows, jnp.int32)
        self._blast = jnp.asarray(batch.padded(np.stack(matrices), False, (1, 2)))
    self._throw_arrays(batch, n)
    packed = batch.sim_map.ray_visibility
    assert packed is not None
    sight = np.unpackbits(packed, axis=1, count=n).astype(bool)
    self._sight = jnp.asarray(batch.padded(sight, False, (0, 1)))
    self._smoke_ticks = jnp.asarray(ticks(self.smoke_seconds), jnp.int32)
    self._range = jnp.asarray(self.launcher_range, f)
    # Only an attacker's launcher hit counts on the cache, which belongs to the defending side.
    self._attacks = jnp.asarray(batch.team == batch.sim_map.attacking_team)
    # Who can plant. A training region names no attacking side: there it is the team that attacks on stock maps.
    attackers = SECURITY_TEAM if batch.sim_map.attacking_team is None else batch.sim_map.attacking_team
    self._plants = jnp.asarray(batch.team == attackers)
    self._team = jnp.asarray(batch.team)
    self._friendly = jnp.asarray(self.friendly_factors, f)
    self._mates_set_off = jnp.asarray(self.set_off_by_mates, jnp.bool_)
    zone, self._spawn_side = spawn_zone_table(batch)
    self._spawn_zone = zone & self.spawn_areas
    # A player's release and the start of the fuse of each kind as the landing table has them (`_land_kind`).
    columns = [list(ENTITIES).index("molotov" if k == "fire" else k) if k != "launcher" else 0 for k in self.kinds]
    self._fuse_start = jnp.asarray([[ticks(FUSE_STARTS[c][0]), ticks(RELEASES[c][1])] for c in columns], jnp.int32)
    self._kind_release = jnp.asarray([[ticks(s) for s in RELEASES[c]] for c in columns], jnp.int32)
    # The bot team pulls a pin faster, and a stock bot holds its button for a while (`item_times`).
    bots = bot_team(batch.team, batch.sim_map.attacking_team)
    stock = np.zeros(bots.shape, np.bool_)
    stock[: len(self.uncooked)] = self.uncooked
    self._bot = jnp.asarray(bots)
    self._stock = jnp.asarray(stock)
    times = item_times(self.kinds)
    self._item_release, self._item_delay, self._item_fuse, self._charge_times = (jnp.asarray(t) for t in times)
    self._from_pin = jnp.asarray(self.fuse_from_pin)
    self._cookable = jnp.asarray(self.cookable)
    if self.features.fuse_timing:
        table.update(self._timing_columns(table["command_tick"].shape))
    if self.features.smoke:
        clouds = max(width, SMOKE_PLACES) if self.policy_throws else width
        # The smoke clouds have the first places, the dust of explosions the others.
        self._dust_first, places = clouds, clouds + max(clouds, int(self.features.c4))
        batch.state["smoke_center"] = np.zeros((rounds, places, 3), dtype=np.float32)
        batch.state["smoke_until"] = np.full((rounds, places), -1, dtype=np.int32)
        batch.state["dust"] = np.zeros((rounds, places), dtype=np.int32)
        by_kind = dict(zip(self.kinds, self.dust, strict=True))
        rounds_dust = [
            dust_of(act, load_table()[n]["entity"])
            for n, act in zip(KIT_LAUNCHERS, self._item_acts[self._first_round :], strict=True)
        ]
        of_items = [by_kind.get(k, 0) for k in of_kind[: self._first_round]]
        dust_rows = (*self.dust, 0, *of_items, *rounds_dust)
        self._dust = jnp.asarray(dust_rows, jnp.int32)
        self._dust_ticks = jnp.asarray([ticks(DUST_ROWS[row].seconds) for row in dust_rows], jnp.int32)
        batch.smoke_radius = self.smoke_radius
        batch.smoke_life_ticks = ticks(self.smoke_seconds)
    if self.features.fire:
        # Each value as a table by row (`_profile`); only the fire kinds and their items hold a fire.
        by_row = {FIRE: self.fire_values["fire"], INCENDIARY: self.fire_values["incendiary"]}
        for n, (v, k) in enumerate(zip(items, self._item_acts, strict=True)):
            if k in FIRE_KINDS and min(v.area) > 0.0:
                if self._fire_given is not None and n < self._first_round:
                    by_row[len(self.kinds) + 1 + n] = self._fire_given[k]
                    continue
                lifetime, every, start, radius, spread, damage = v.area
                by_row[len(self.kinds) + 1 + n] = FireValues(
                    radius, start, spread, lifetime, every, damage, burst_damage=v.damage, burst_radius=v.radius
                )
        self._flame_places = max(flame_places(v.tick_seconds) for v in by_row.values())
        count_of_rows = len(self.kinds) + 1 + len(items)

        def column(read: Any, dtype: Any) -> Any:
            return jnp.asarray([read(by_row[r]) if r in by_row else 0 for r in range(count_of_rows)], dtype)

        self._fire_ticks = column(lambda v: ticks(v.lifetime), jnp.int32)
        self._fire_spread = column(lambda v: v.spread_seconds, f)
        self._fire_start_radius = column(lambda v: v.start_radius, f)
        self._fire_radius = column(lambda v: v.radius, f)
        self._fire_damage = column(lambda v: v.damage, f)
        # The seconds between ticks in whole milliseconds, so the count of ticks in a simulation tick is exact.
        self._fire_every = column(lambda v: max(round(v.tick_seconds * 1000), 1), jnp.int32)
        # The batch's sight reads these: flames block a line, and a burning or backlit player is seen.
        batch.fire_sight = (self._fire_ticks, self._fire_spread, self._fire_start_radius, self._fire_radius)
        # Per command slot (the policy's slots included), a ring of `FIRE_RING` fires: where each burns, the area
        # and kind it started as and its first tick (-1: none), and which ring place the next one takes.
        slots = table["command_tick"].shape[1]
        batch.state["fire_center"] = np.zeros((rounds, slots, FIRE_RING, 3), dtype=np.float32)
        batch.state["fire_area"] = np.zeros((rounds, slots, FIRE_RING), dtype=np.int32)
        batch.state["fire_kind"] = np.full((rounds, slots, FIRE_RING), FIRE, dtype=np.int32)
        # The row of each fire's values (`_profile`); -1 for the values of its kind (`firesight.value_rows`).
        batch.state["fire_row"] = np.full((rounds, slots, FIRE_RING), -1, dtype=np.int32)
        batch.state["fire_start"] = np.full((rounds, slots, FIRE_RING), -1, dtype=np.int32)
        batch.state["fire_next"] = np.zeros((rounds, slots), dtype=np.int32)
        # When a sprinkler puts each fire out (-1: none does), and what each sprinkler does.
        batch.state["fire_out"] = np.full((rounds, slots, FIRE_RING), -1, dtype=np.int32)
        low, high = np.nanmin(g.rects[:, :2], axis=0), np.nanmax(g.rects[:, 2:4], axis=0)
        places = sprinklers.of_map(batch.sim_map.map_name, low, high)
        batch.state.update(sprinklers.start_state(rounds, places))
        self._sprinklers = jnp.asarray(places, f)
        out = [sprinklers.COOKED_OUT_SECONDS if c else sprinklers.OUT_SECONDS for c in self.cookable]
        self._out_ticks = jnp.asarray([ticks(s) for s in out], jnp.int32)
        # Per agent, the tick each of its flames goes out (the burn of `mapgen.sim.fire`); a past tick is free.
        batch.state["flame_until"] = np.full((rounds, agents, self._flame_places), -1, dtype=np.int32)
        # Which agents are prone. No simulator stance sets it yet (the gaits and the level-1 stance head have no
        # prone), so a host that models the stance writes it here; the burn reads it every tick.
        batch.state["prone"] = np.zeros((rounds, agents), dtype=bool)
    self._water = jnp.asarray(water.batch_table(batch.sim_map.water), f)
    if self.features.flash:
        batch.state["view_yaw"] = np.zeros((rounds, agents), dtype=np.float32)
        # No position yet: the first tick keeps the yaw.
        batch.state["view_from"] = np.full((rounds, agents, 3), np.nan, dtype=np.float32)
        batch.state["blind_peak"] = np.zeros((rounds, agents), dtype=np.float32)
        batch.state["blind_from"] = np.zeros((rounds, agents), dtype=np.float32)
        batch.state["blind_ticks"] = np.zeros((rounds, agents), dtype=np.int32)
        # Until when a flash stops each agent that is a stock bot (`mapgen.sim.jaxstock`).
        batch.state["flashed_until"] = np.zeros((rounds, agents), dtype=np.int32)
    # From when to when each agent is deafened, and how much it still hears (`mapgen.sim.deafness`).
    batch.state["deaf_start"] = np.zeros((rounds, agents), dtype=np.int32)
    batch.state["deaf_end"] = np.zeros((rounds, agents), dtype=np.int32)
    batch.state["deaf_share"] = np.ones((rounds, agents), dtype=np.float32)
    # Where the last blast that struck each agent went off, and its tick (-1 for none): the hit direction.
    batch.state["blast_from"] = np.full((rounds, agents, 3), np.nan, dtype=np.float32)
    batch.state["blast_hit_tick"] = np.full((rounds, agents), -1, dtype=np.int32)
    # The tick of the last blast or flash (not a burn or a bullet) that suppressed each agent, and by how much: the
    # engagement model's suppression reads it.
    batch.state["blast_strike_tick"] = np.full((rounds, agents), -1, dtype=np.int32)
    # When each agent's hands are free again after its last throw, in seconds: its gun is drawn from then on
    # (`mapgen.sim.jaxguns.gun_tick`).
    batch.state["hands_free_at"] = np.full((rounds, agents), NEVER_THREW, dtype=np.float32)
    batch.state["blast_rise"] = np.zeros((rounds, agents), dtype=np.float32)
    if self.features.launcher or self.policy_throws:
        # Padded areas get no rectangle (NaN), so nothing is ever over one; the grid holds only real areas.
        grid = area_grid(g.rects)
        cells = batch.padded(grid[2], -1, (0, 1))
        self._floor = (
            jnp.asarray(batch.padded(g.rects, np.nan, (0,)), f),
            jnp.asarray(batch.padded(g.heights, 0, (0,)), f),
            (jnp.asarray(grid[0], f), jnp.asarray(grid[1]), jnp.asarray(cells)),
        )
    # The caches of the stages, which only the attackers' explosives and fires damage.
    objectives = [stage.objective for stage in batch.sim_map.stages]
    caches = [o if o is not None and o.kind == "cache" else None for o in objectives]
    # Smoke and flash do nothing to a cache: with only these on, a stage has no explosive that destroys one.
    on = self.features
    self.has_cache = any(caches) and (on.frag or on.launcher or on.fire or on.c4)
    if self.has_cache:
        self._is_cache = jnp.asarray([o is not None for o in caches])
        self._cache_at = jnp.asarray([(0.0, 0.0, 0.0) if o is None else o.position for o in caches], f)
        self._cache_area = jnp.asarray([0 if o is None else g.index[o.nav_areas[0]] for o in caches], jnp.int32)
        batch.state["cache_lost"] = np.zeros((rounds, len(caches)), dtype=np.float32)
        # The health of the cache of the active stage (infinite: it cannot fall now), from the hook of its health.
        batch.state["cache_left"] = np.full((rounds, len(caches)), np.inf, dtype=np.float32)
        # The stage of the cache that was destroyed in the last tick (-1: none), from the same hook.
        batch.state["cache_blast"] = np.full(rounds, -1, dtype=np.int32)
        # Whose explosive took health from the cache of each stage last, and the command slot of it.
        table["cache_by"] = np.zeros((rounds, len(caches)), dtype=np.int32)
        table["cache_slot"] = np.zeros((rounds, len(caches)), dtype=np.int32)
    if self.features.launcher:
        rects, heights, floor_grid = self._floor
        self._flight = (rects, heights, self._sight, jnp.asarray(flight_times(), f), floor_grid)
        self._aim_spread = jnp.asarray(self.aim_spread, f)
        self._kit_flights = jnp.asarray([self.flight_values(r) for r in kit_rounds()], f)
    if "kit_explosives" in batch.state:
        table["count"] = np.array(batch.state["kit_explosives"][..., : len(self.kinds)], dtype=np.int32)
    # What each agent holds, for the observation: a resupply sets it back to the starting counts.
    self._start = jnp.asarray(table["count"][0], jnp.int32)
    batch.state["explosive_count"] = np.array(table["count"], dtype=np.int32)
    return table


def _expl_timing_columns(shape: tuple[int, ...]) -> State:
    """`local`: the grenade goes off at its holder (in the hand, or dropped); `release`: the tick it leaves the
    hand; `drop_tick`: the tick a holder's death dropped it (-1: never), `drop_at` and `drop_area`: where."""
    return {
        "local": np.zeros(shape, dtype=bool),
        "release": np.full(shape, -1, dtype=np.int32),
        "drop_tick": np.full(shape, -1, dtype=np.int32),
        "drop_at": np.zeros((*shape, 3), dtype=np.float32),
        "drop_area": np.zeros(shape, dtype=np.int32),
    }


def _expl_with_victims(self: Any, table: State, agents: int) -> State:
    """The command table with the blast-victim record added when `record_victims` is on."""
    if not self.record_victims:
        return table
    shape = (*table["command_tick"].shape, agents)
    extra = {"command_damage": np.zeros(shape, dtype=np.float32)} if self.record_damage else {}
    return {**table, "command_victims": np.zeros(shape, dtype=bool), **extra}


def _expl_with_policy_slots(table: State, agents: int, *, charges: bool = False) -> State:
    """The command table with one waiting slot per agent added after the scripted commands. With `charges` one
    more stands before them, for the charge that goes off in a tick."""
    rounds = table["command_tick"].shape[0]
    owners = np.append(np.zeros(int(charges), np.int32), np.arange(agents, dtype=np.int32))
    agents += int(charges)
    extra = {
        "command_tick": np.full((rounds, agents), -1, dtype=np.int32),
        "command_agent": np.tile(owners, (rounds, 1)),
        "command_kind": np.zeros((rounds, agents), dtype=np.int32),
        "command_target": np.zeros((rounds, agents), dtype=np.int32),
        "command_state": np.full((rounds, agents), WAITING, dtype=np.int32),
        "blast_tick": np.full((rounds, agents), -1, dtype=np.int32),
        "command_cook": np.zeros((rounds, agents), dtype=np.int32),
        "command_under": np.zeros((rounds, agents), dtype=np.int32),
        "command_cancel": np.zeros((rounds, agents), dtype=np.int32),
        "launch_point": np.zeros((rounds, agents, 3), dtype=np.float32),
        "launch_origin": np.zeros((rounds, agents, 3), dtype=np.float32),
        "launch_armed": np.zeros((rounds, agents), dtype=bool),
        "launch_speed": np.zeros((rounds, agents), dtype=np.float32),
        "launch_body": np.full((rounds, agents), -1, dtype=np.int32),
    }
    return {k: np.concatenate([table[k], extra[k]], axis=1) if k in extra else table[k] for k in table}


def blasting(xp: Any, kind: Any, radius: Any) -> Any:
    """Which kinds do damage at the end of their flight: not smoke and not a flash, not a charge (it lies until its
    trigger sets it off), and only with a radius. A fire kind does its first hit so, and then burns.
    `xp` is `numpy` or `jax.numpy`; `radius` is the table of the radius of each kind (a kind past its end has the
    last one's, as a device array reads it)."""
    reach = radius[xp.minimum(kind, radius.shape[0] - 1)]
    return (kind != SMOKE) & (kind != FLASH) & (kind != C4) & (reach > 0)
