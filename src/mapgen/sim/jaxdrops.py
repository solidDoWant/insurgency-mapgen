"""Dropped weapons and grenades as world items, and the pickup of them, on the JAX engagement model.

Switched on by `Features.drops`; with it off nothing here runs and a run is the run it was before. All
values are the engine measurements in `docs/design/game-mechanics.md` ("Drops and pickups").

`ItemTables` is one round's world items, `capacity` slots (a slot with ``kind`` `FREE` holds nothing):

* ``kind``: `FREE`, `FIREARM` or `GRENADE`;
* ``pos``: where the item lies (the death position, or where the agent stood when it swapped);
* ``gun``: for a firearm, its index in the batch's gun catalogue; ``rounds``: the rounds loaded in it. A
  dropped firearm has no reserve, so there is nothing else to keep;
* ``count``: for a grenade item, the grenades in it;
* ``grenade_kind``: for a grenade item, its kind (a column of the agents' grenade counts), else 0. An agent that
  holds several kinds drops one item per kind held.

`grenades` is the agents' counts: A rows of one count each (all of kind 0) or A x K counts, one column per kind.
The functions return it in the shape they got it.
Drop and pickup must see the same column count K: a pickup adds to column ``grenade_kind`` of the counts, and JAX
silently drops an update whose column is out of range, so an item dropped with more columns than the pickup's
counts have would vanish on pickup without an error.

The rules:

* On death each firearm that an agent carries in the primary slot, in hand or put away, becomes an item at its
  position when its clip holds a round. A gun of the secondary slot never drops, and a round in the chamber alone does
  not count. Of each kind of grenade that it holds one grenade drops, and the others are gone
  (`CINSGrenadeBase::Drop`, 0x2e3fc0). An agent in `CarryRules.keeps` drops nothing.
* An agent whose pickup intent is set takes one item that its use search finds (the rule is below). One item
  goes to one agent per tick; a tie between agents goes to the lower agent index.
* The use search is the game's `FindUseEntity` (the server library reads it so, and the measurement on
  `fixture_measure` fits it in all 54 aim cells): an item is a candidate when the eye has a clear line to it and
  either the ray from the eye along the
  view (`PICKUP_REACH` long, the box widened by `RAY_TOLERANCE`) hits the box, or the box is within
  `NEAR_AIM_RANGE` and the direction from the eye to the nearest point of the box is within `MIN_USE_DOT` of
  the view (the `player_use_tolerance` of the game, 0.82). With several candidates a ray hit beats a near
  match, the nearer hit wins, and among near matches the one nearest the view wins. So the item behind the
  agent, or off to the side at 64 units, is not taken however near, and one standing close can look away by
  35 degrees. `NEAR_AIM_RANGE` and the box size are fitted, not read (see their comments).
  `blocked`, a caller's agents x items array, marks an item with no clear line from the eye (`hand_reaches`): it is
  no candidate.
* A picked-up firearm goes into its own slot (`CarryRules.slot`, from the theater), and the agent always has it in hand
  afterwards. With room in the slot nothing drops, and the gun that was in hand is put away. In a full slot one gun of
  that slot drops: the one in hand if it is of that slot, else the last one of the list. If the slot is still full (it
  held too many), the pickup fails, and the agent has lost that gun. An empty slot always takes the gun, also when the
  gear gives the slot no place: in the game a player with the `secondary2_sling` picked a rifle up.
* The agent has the rounds loaded in the item. The magazines of a dropped gun stay with the player: the game keeps them
  by their ammunition (`CINSPlayer::GetMagazines`), and a drop takes none away. The new gun has them when they fit it
  (`CarryRules.fits`: the same ammunition, in magazines no bigger than its own). Else they wait in the pack
  (``pack_kit`` and ``pack_mags`` of the gun state, when it has them) until the player picks up a gun that takes them.
  The pack holds the magazines of one gun, the last one dropped with a round left for it. The gun is in
  the inventory after `PICKUP_SECONDS` and is then drawn: it cannot fire until its own draw time has passed too. Its
  first owner racked it, so it is not racked again. Any reload stops.
* A grenade pickup gives one grenade, up to what a player can carry of the kind (`CarryRules.most`); with that many the
  item stays. With no room for one more kind in the explosive slot, the last kind drops first.

The slot rules are a static read of the server library: ``CINSWeapon::CanBeDropped`` (0x2edb40),
``CINSPlayer::BumpWeapon`` (0x68e780), ``DropWeapon`` (0x68e6b0) and ``OnPickedUp`` (0x2f11f0).

Items leave the world by the rule of the game's weapon manager (static read of
``CINSPlayerWeaponManager::FrameUpdatePostEntityThink``, 0x6ac340, with the engine's own settings of 45 s and 50 items):

* `ITEM_SECONDS` after its drop an item goes when no player is in a place that could see it. The game asks its table of
  what each place of the map can see (`UTIL_TestAnyPlayerInPVS`), not whether anybody looks. The simulator asks the
  visibility of the nav mesh and its own rays between the areas (`could_see`), and only the living players.
* The world holds at most `ITEM_LIMIT` items. With more the game removes one a frame, seen or not, in the order of its
  list. Here the item that lies longest makes room for the new one.
"""

from __future__ import annotations

import math
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.guns import AUTO
from mapgen.sim.hullfield import CELL, _extent, _heights
from mapgen.sim.jaxguns import NONE, STOWED, put_away, takes_spares

FREE: Final = 0
FIREARM: Final = 1
GRENADE: Final = 2

# The distance the agent walks to before a use: measured, a use at 64 units picked up with the aim on the item.
PICKUP_RANGE: Final = 64.0
# Read from the server library (`player_use_radius`, default 96): the largest distance from the eye to the
# item's box. The measurement agrees: a use at 96 units on the floor missed (the eye is 69 units up).
PICKUP_REACH: Final = 96.0
# Read from the server library: the dot product of the view and the direction to the item's nearest point.
MIN_USE_DOT: Final = 0.82
# Read from the server library: the box of the item is widened by this much before the view ray tests it.
RAY_TOLERANCE: Final = 1.0
# Fitted: the box distance up to which the nearest-point rule applies. The measurement gives 66 to 82 units (the
# box at 32 units is 66 away from the eye and picks up from any yaw; the box at 64 units is 82 away and does
# not). The library reads show no such limit, so the cell at 64 units limits this value.
NEAR_AIM_RANGE: Final = 74.0
# Fitted: the half sizes of an item's box (x, y, z) in the world frame, and the height of its middle above its
# origin, taken from the aim cells with the eye 69 units up. The data fixes the half width across the view
# (3.8 to 4.2), the half height (3 to 8) and the half length (8 to 14) only in these ranges; the item's own
# turn is not known, so the box is not turned.
ITEM_HALF_SIZE: Final = (10.0, 4.0, 4.0)
ITEM_CENTRE_HEIGHT: Final = 2.0
# Measured: the time from the use press until the item is in the inventory, two ticks of the engine. The draw of a
# picked-up gun starts after it.
PICKUP_SECONDS: Final = 0.0312
# The engine's own settings `sv_weapon_manager_drop_timer` and `sv_weapon_manager_max_count` (static read).
ITEM_SECONDS: Final = 45.0
ITEM_LIMIT: Final = 50
# Measured lower bounds on the item limit (all 20 drops stayed) and on the life of an item with a player near (120 s).
MIN_ITEM_LIMIT: Final = 20
MIN_ITEM_LIFE: Final = 120.0
# How many items get a line to an eye in one tick (`hand_reaches`): more than ever lie within an arm's reach.
LINES: Final = 20


# The gun slots of `CarryRules`, in the order that the engine looks through them.
PRIMARY: Final = 0
SECONDARY: Final = 1
GUN_SLOTS: Final = ("primary", "secondary")
# More kinds of explosives than any agent carries: a slot that is never full.
NO_LIMIT: Final = 99


class CarryRules(NamedTuple):
    """What the theater says of the carried weapons. C catalogue rows, A agents."""

    slot: Any  # C: the slot of each gun (`GUN_SLOTS`), -1 for an empty hand
    fits: Any  # C x 3: what tells whether the spares of one gun load into another (`GunTables.fits`)
    chamber: Any  # C: the clip of the gun counts a round in its chamber (`GunTables.chamber`)
    capacity: Any  # A x 2: the guns that each slot of an agent holds, by its gear; it can be 0 or less
    explosives: Any  # A: the kinds of explosives that an agent can hold
    keeps: Any  # A: the agent drops nothing when it dies
    most: Any = NO_LIMIT  # K, or one number: the grenades of each kind that an agent can hold
    start_mode: Any = None  # C: the fire mode each gun starts in (`GunTables.start_mode`); None: automatic


def plain_rules(guns: int, agents: int, fits: Any = None, chamber: Any = None) -> CarryRules:
    """Every gun is a primary, and each slot holds one gun. Without `fits` no two guns share their magazines, and
    without `chamber` no gun holds a round in its chamber."""
    return CarryRules(
        slot=jnp.full(guns, PRIMARY, jnp.int32),
        fits=jnp.stack([jnp.arange(1, guns + 1), *jnp.zeros((2, guns), jnp.int32)], axis=-1) if fits is None else fits,
        chamber=jnp.zeros(guns, bool) if chamber is None else chamber,
        capacity=jnp.ones((agents, len(GUN_SLOTS)), jnp.int32),
        explosives=jnp.full(agents, NO_LIMIT, jnp.int32),
        keeps=jnp.zeros(agents, bool),
    )


class ItemTables(NamedTuple):
    kind: Any
    pos: Any
    gun: Any
    rounds: Any
    count: Any
    grenade_kind: Any
    mode: Any = -1  # the fire mode a gun lies in (-1: its own start mode)


def no_items(capacity: int = ITEM_LIMIT) -> ItemTables:
    """An empty world with `capacity` slots; refuses a capacity below the measured lower bound and above the game's."""
    if not MIN_ITEM_LIMIT <= capacity <= ITEM_LIMIT:
        raise ValueError(f"capacity must be at least {MIN_ITEM_LIMIT} and at most {ITEM_LIMIT}, not {capacity}")
    return ItemTables(
        kind=jnp.zeros(capacity, jnp.int32),
        pos=jnp.zeros((capacity, 3), jnp.float32),
        gun=jnp.zeros(capacity, jnp.int32),
        rounds=jnp.zeros(capacity, jnp.int32),
        count=jnp.zeros(capacity, jnp.int32),
        grenade_kind=jnp.zeros(capacity, jnp.int32),
        mode=jnp.full(capacity, -1, jnp.int32),
    )


def _put(items: ItemTables, new: ItemTables, when: Any) -> ItemTables:
    """Puts the rows of `new` (N) for which `when` holds in the free slots, in their order. A row that finds no free
    slot is lost."""
    free = items.kind == FREE
    # The n-th free slot takes the n-th row that is put.
    nth = jnp.cumsum(free) - 1
    order = jnp.argsort(~when, stable=True)
    take = order[jnp.clip(nth, 0, when.shape[0] - 1)]
    hit = free & (nth < when.sum())
    return ItemTables(
        *(
            jnp.where(hit.reshape(-1, *(1,) * (old.ndim - 1)), fresh[take], old)
            for old, fresh in zip(items, new, strict=True)
        )
    )


def _make_room(items: ItemTables, new: Any, age: Any) -> ItemTables:
    """Frees the slots of the items that lie longest (`age`, the ticks since each drop) until `new` items have room."""
    used = items.kind != FREE
    lacking = jnp.asarray(new) - (~used).sum()
    rank = jnp.argsort(jnp.argsort(jnp.where(used, -age, 1), stable=True), stable=True)
    return items._replace(kind=jnp.where(used & (rank < lacking), FREE, items.kind))


def _gun_items(pos: Any, gun: Any, rounds: Any, mode: Any = None) -> ItemTables:
    none = jnp.zeros(gun.shape, jnp.int32)
    return ItemTables(
        jnp.full(gun.shape, FIREARM, jnp.int32),
        pos,
        gun,
        rounds,
        count=none,
        grenade_kind=none,
        mode=none - 1 if mode is None else mode.astype(jnp.int32),
    )


def _nade_items(pos: Any, count: Any, kind: Any) -> ItemTables:
    none = jnp.zeros(count.shape, jnp.int32)
    return ItemTables(jnp.full(count.shape, GRENADE, jnp.int32), pos, none, none, count, kind, mode=none - 1)


def _listed(g: dict[str, Any]) -> dict[str, Any]:
    """The gun state with a gun list: a state without one is of agents that carry one gun each."""
    if "list_kit" in g:
        return g
    own = {f"list_{k}": g[k][:, None] for k in ("kit", *STOWED) if k in g}
    return {**g, **own, "hand": jnp.zeros(g["kit"].shape, jnp.int32)}


def drop_on_death(
    items: ItemTables,
    g: dict[str, Any],
    grenades: Any,
    positions: Any,
    died: Any,
    *,
    rules: CarryRules | None = None,
    age: Any = None,
) -> tuple[ItemTables, dict[str, Any], Any]:
    """The agents in `died` drop their loaded primaries (the clip only) and one grenade of each kind at their positions.
    Without `rules` every gun is a primary. With `age` (the ticks since the drop of each item) the items that lie
    longest make room when the world is full; without it a drop with no free slot is lost. Returns the items, the gun
    state with the dead agents' guns emptied, and their grenade counts (0)."""
    flat = grenades.ndim == 1
    held = grenades[:, None] if flat else grenades
    agents, kinds = held.shape
    names, g = tuple(g), _listed(g)
    away = put_away(g, jnp.ones(agents, bool))
    rows, clips = away["list_kit"], away["list_clip"]
    places = rows.shape[1]
    leaves = (died if rules is None else died & ~rules.keeps)[:, None]
    primary = rows >= 0 if rules is None else (rows >= 0) & (rules.slot[jnp.maximum(rows, 0)] == PRIMARY)
    # The game counts the magazine alone, and `clip` the round in the chamber too.
    chambered = 0 if rules is None else rules.chamber[jnp.maximum(rows, 0)].astype(jnp.int32)
    guns = leaves & primary & (clips > chambered)
    # One block of rows for each agent, its guns first.
    at = jnp.repeat(positions, places + kinds, axis=0).reshape(agents, places + kinds, 3)
    kind = jnp.broadcast_to(jnp.arange(kinds, dtype=jnp.int32), held.shape)
    blocks = jax.tree.map(
        lambda a, b: jnp.concatenate([a, b], axis=1).reshape(agents * (places + kinds), *a.shape[2:]),
        _gun_items(at[:, :places], rows, clips, away.get("list_fire_mode")),
        _nade_items(at[:, places:], jnp.ones(held.shape, jnp.int32), kind),
    )
    put = jnp.concatenate([guns, leaves & (held > 0)], axis=1).reshape(-1)
    if age is not None:
        items = _make_room(items, put.sum(), age)
    items = _put(items, blocks, put)
    gone = died[:, None]
    g = {
        **g,
        "clip": jnp.where(died, 0, g["clip"]),
        "mags": jnp.where(gone, 0, g["mags"]),
        "list_clip": jnp.where(gone, 0, g["list_clip"]),
        "list_mags": jnp.where(gone[..., None], 0, g["list_mags"]),
    }
    return items, {k: g[k] for k in names}, jnp.where(died if flat else gone, 0, grenades)


class UseBox(NamedTuple):
    """The box of a thing that the use search looks for."""

    half: tuple[float, float, float] = ITEM_HALF_SIZE  # half its size (x, y, z)
    middle: float = ITEM_CENTRE_HEIGHT  # the height of its middle above its origin


ITEM_BOX: Final = UseBox()


def ray_box(lo: Any, hi: Any, eye: Any, view: Any) -> tuple[Any, Any]:
    """Whether the ray from `eye` along the unit `view` meets each box from `lo` to `hi` (... x 3), and how far away it
    enters it (0 from inside)."""
    # Slab test; a ray parallel to an axis only passes inside that slab.
    parallel = jnp.abs(view) < 1e-9
    inv = jnp.where(parallel, jnp.where(view < 0, -1e9, 1e9), 1.0 / jnp.where(parallel, 1.0, view))
    t1, t2 = (lo - eye) * inv, (hi - eye) * inv
    enter = jnp.maximum(jnp.minimum(t1, t2).max(axis=-1), 0.0)
    return jnp.maximum(t1, t2).min(axis=-1) >= enter, enter


def _use_search(items: ItemTables, eye: Any, view: Any, sees: Any, box: UseBox = ITEM_BOX) -> tuple[Any, Any]:
    """Which items the use search of one agent finds, and a score for each (higher wins): a ray hit scores 2
    less its distance in thousandths, a near match its dot product with the view."""
    half = jnp.asarray(box.half, jnp.float32)
    centre = items.pos + jnp.asarray([0.0, 0.0, box.middle], jnp.float32)
    lo, hi = centre - half, centre + half
    nearest = jnp.clip(eye[None, :], lo, hi)
    to_box = nearest - eye[None, :]
    dist = jnp.sqrt((to_box**2).sum(axis=1))
    met, enter = ray_box(lo - RAY_TOLERANCE, hi + RAY_TOLERANCE, eye, view)
    hit = met & (enter <= PICKUP_REACH)
    dot = (to_box * view[None, :]).sum(axis=1) / jnp.maximum(dist, 1e-6)
    near_match = (dist <= NEAR_AIM_RANGE) & (dot >= MIN_USE_DOT)
    found = (items.kind != FREE) & (hit | near_match) & sees
    score = jnp.where(hit, 2.0 - enter / 1000.0, dot)
    return found, score


def finds_own(grid: tuple[Any, ...] | None, eye: Any, view: Any, point: Any, box: UseBox) -> Any:
    """Whether one agent's use, from `eye` along the unit `view`, finds the thing of size `box` at `point` (3), with a
    clear line to it in the hull field `grid` (None: every line is clear)."""
    things = ItemTables(jnp.full(1, FIREARM), point[None], *(None,) * (len(ItemTables._fields) - 2))
    found = _use_search(things, eye, view, jnp.bool_(True), box)[0][0]
    return found if grid is None else found & hand_reaches(grid, eye[None], things, box)[0, 0]


def use_pick(items: ItemTables, eye: Any, view: Any, sees: Any) -> tuple[Any, Any]:
    """The item one agent's use takes from `eye` along the unit `view`: whether the use search finds any item that
    `sees` allows, and the slot of the best one (the highest score of `_use_search`, of any kind)."""
    found, score = _use_search(items, eye, view, sees)
    return found.any(), jnp.argmax(jnp.where(found, score, -jnp.inf))


def pickup_tick(
    items: ItemTables,
    g: dict[str, Any],
    grenades: Any,
    positions: Any,
    *,
    eyes: Any,
    views: Any,
    alive: Any,
    want: Any,
    draw: Any,
    blocked: Any = None,
    rules: CarryRules | None = None,
) -> tuple[ItemTables, dict[str, Any], Any]:
    """`pickup_taking` without the kinds taken: the items, the gun state and the grenade counts."""
    items, g, grenades, _ = pickup_taking(
        items,
        g,
        grenades,
        positions,
        eyes=eyes,
        views=views,
        alive=alive,
        want=want,
        draw=draw,
        blocked=blocked,
        rules=rules,
    )
    return items, g, grenades


def _last(mask: Any) -> Any:
    """The last place where `mask` (N) holds."""
    return mask.shape[0] - 1 - jnp.argmax(mask[::-1])


def _take_gun(
    items: ItemTables, one: dict[str, Any], slot: Any, take: Any, *, pos: Any, draw: Any, rules: CarryRules, cap: Any
) -> tuple[ItemTables, dict[str, Any], Any]:
    """One agent (`one`: its rows of the gun state) takes the gun of item `slot` when `take` holds. `cap` is the
    capacity of its gun slots. Returns the items, its gun state and whether it has the gun."""
    # Read before the swap: the gun put down can go into the slot that this one leaves.
    new, rounds, lies = items.gun[slot], items.rounds[slot], items.mode[slot]
    away = {k: v[0] for k, v in put_away({k: v[None] for k, v in one.items()}, take[None]).items()}
    rows, place = away["list_kit"], jnp.arange(away["list_kit"].shape[0])
    kinds = jnp.where(rows >= 0, rules.slot[jnp.maximum(rows, 0)], -1)
    mine = kinds == rules.slot[new]
    held, limit = mine.sum(), jnp.maximum(cap[jnp.maximum(rules.slot[new], 0)], 1)
    drops = take & (held >= limit) & (held > 0)
    lost = jnp.where(mine[one["hand"]], one["hand"], _last(mine))
    # An empty hand counts as an empty place.
    empty = (kinds < 0) | (drops & (place == lost))
    has = take & (held - drops < limit) & empty.any()
    # The gun of the item leaves the world, and the gun that makes room lies where the agent stands.
    items = items._replace(kind=jnp.where(has & (jnp.arange(items.kind.shape[0]) == slot), FREE, items.kind))
    modes = away.get("list_fire_mode")
    dropped = _gun_items(
        pos[None], rows[lost][None], away["list_clip"][lost][None], None if modes is None else modes[lost][None]
    )
    items = _put(items, dropped, drops[None])
    before = jnp.maximum(rows[lost], 0)
    fits = drops & ((before == new) | takes_spares(rules.fits, new, before))
    mags = jnp.where(fits, away["list_mags"][lost], 0)
    pack: dict[str, Any] = {}
    if "pack_kit" in one:
        packed = jnp.maximum(one["pack_kit"], 0)
        unpacks = has & ~fits & (one["pack_kit"] >= 0) & ((packed == new) | takes_spares(rules.fits, new, packed))
        mags = jnp.where(unpacks, one["pack_mags"], mags)
        stows = drops & ~fits & (away["list_mags"][lost] > 0).any()
        pack = {
            "pack_kit": jnp.where(stows, before, jnp.where(unpacks, -1, one["pack_kit"])).astype(jnp.int32),
            "pack_mags": jnp.where(stows, away["list_mags"][lost], jnp.where(unpacks, 0, one["pack_mags"])),
        }
    rows = jnp.where(drops & (place == lost), -1, rows)
    # The picked-up gun is in hand. When the pickup fails, so is the gun from before, or the first one that is left.
    keep = jnp.where(drops & (lost == one["hand"]), jnp.argmax(~empty | (place == rows.shape[0] - 1)), one["hand"])
    hand = jnp.where(has, jnp.where(drops, lost, jnp.argmax(empty)), keep).astype(jnp.int32)
    changed = has | (hand != one["hand"]) | (drops & (lost == one["hand"]))
    row = jnp.where(has, new, jnp.maximum(rows[hand], 0))
    clip = jnp.where(has, rounds, jnp.where(rows[hand] < 0, 0, away["list_clip"][hand]))
    out = {
        **one,
        **{k: v for k, v in away.items() if k.startswith("list_")},
        **pack,
        "list_kit": jnp.where(has & (place == hand), new, rows),
        "hand": hand,
        "kit": jnp.where(changed, row, one["kit"]),
        "clip": jnp.where(changed, clip, one["clip"]),
        "mags": jnp.where(
            changed, jnp.where(has, mags, jnp.where(rows[hand] < 0, 0, away["list_mags"][hand])), one["mags"]
        ),
        "estimate": jnp.where(changed, clip.astype(jnp.float32), one["estimate"]),
        "racked": jnp.where(changed, has | away["list_racked"][hand], one["racked"]),
        "burst": jnp.where(changed, 0, one["burst"]),
        # The world does not keep whether a gun that lies there has cocked.
        "uncocked": jnp.where(changed, ~has & away["list_uncocked"][hand], one["uncocked"]),
        "kind": jnp.where(changed, NONE, one["kind"]),
        "reload": jnp.where(changed, 0.0, one["reload"]),
        "wait": jnp.where(
            changed, jnp.where(has, PICKUP_SECONDS, 0.0) + draw[row] / one.get("deploy", 1.0), one["wait"]
        ),
    }
    if "fire_mode" in one:
        # A gun keeps its fire mode where it lies; one never set starts in its highest.
        first = AUTO if rules.start_mode is None else rules.start_mode[row]
        first = jnp.where(lies >= 0, lies, first)
        mode = jnp.where(has, first, away["list_fire_mode"][hand])
        out |= {
            "fire_mode": jnp.where(changed, mode, one["fire_mode"]),
            "changing": one["changing"] & ~changed,
        }
    if "queue" in one:
        # A burst under way ends with the gun that fired it.
        out |= {"queue": jnp.where(changed, 0, one["queue"])}
    return items, out, has


def _take_nade(
    items: ItemTables, held: Any, slot: Any, take: Any, *, pos: Any, limit: Any, most: Any
) -> tuple[ItemTables, Any, Any]:
    """One agent with grenade counts `held` (K) takes one grenade from `slot` when `take`; `limit` is the kinds of
    explosives that it can hold and `most` the grenades of each kind. Returns the items, its counts and whether it has
    the grenade."""
    kind = items.grenade_kind[slot]
    take = take & (held[kind] < jnp.broadcast_to(most, held.shape)[kind])
    has_kind, carried = held[kind] > 0, held > 0
    drops = take & ~has_kind & (carried.sum() >= limit) & carried.any()
    lost = _last(carried).astype(jnp.int32)
    has = take & (has_kind | (carried.sum() - drops < limit))
    count = items.count - (has & (jnp.arange(items.kind.shape[0]) == slot)).astype(jnp.int32)
    emptied = has & (count <= 0) & (jnp.arange(items.kind.shape[0]) == slot)
    items = items._replace(count=count, kind=jnp.where(emptied, FREE, items.kind))
    # One grenade of the kind drops, as after a death.
    items = _put(items, _nade_items(pos[None], jnp.ones(1, jnp.int32), lost[None]), drops[None])
    held = jnp.where(drops & (jnp.arange(held.shape[0]) == lost), 0, held)
    return items, held.at[kind].add(has.astype(held.dtype)), has


def pickup_taking(
    items: ItemTables,
    g: dict[str, Any],
    grenades: Any,
    positions: Any,
    *,
    eyes: Any,
    views: Any,
    alive: Any,
    want: Any,
    draw: Any,
    blocked: Any = None,
    rules: CarryRules | None = None,
) -> tuple[ItemTables, dict[str, Any], Any, Any]:
    """One tick of pickups for the agents in `want` (the pickup intent) that are alive. `eyes` are the eye
    positions and `views` the unit view directions of this tick, after the turn limits, one row per agent; the
    eye includes the stance height (standing: the 69 units of the measurement). `draw` is the draw time of each gun of
    the catalogue in seconds (`GunTables.draw`). `blocked` (agents x items, optional) marks the items a wall hides
    from the eye. Without `rules` every gun is a primary (`plain_rules`). Returns the items, the gun state, the grenade
    counts and the kind of the item each agent took (`FIREARM` or `GRENADE`; -1 for none)."""
    flat = grenades.ndim == 1
    held = grenades[:, None] if flat else grenades
    agents = positions.shape[0]
    rules = plain_rules(draw.shape[0], agents) if rules is None else rules
    names, g = tuple(g), _listed(g)
    sees = jnp.ones((agents, items.kind.shape[0]), bool) if blocked is None else ~blocked

    def one_agent(loop: tuple[Any, ...]) -> tuple[Any, ...]:
        left, world, g, held, taken = loop
        a = jnp.argmax(left)
        take, slot = use_pick(world, eyes[a], views[a], sees[a])
        kind = world.kind[slot]
        mine = {k: v[a] for k, v in g.items()}
        gun_item, nade_item = take & (kind == FIREARM), take & (kind == GRENADE)
        here, cap = positions[a], rules.capacity[a]
        world, mine, gun = _take_gun(world, mine, slot, gun_item, pos=here, draw=draw, rules=rules, cap=cap)
        world, nades, nade = _take_nade(
            world, held[a], slot, nade_item, pos=here, limit=rules.explosives[a], most=rules.most
        )
        g = {k: v.at[a].set(mine[k]) for k, v in g.items()}
        return left.at[a].set(False), world, g, held.at[a].set(nades), taken.at[a].set(jnp.where(gun | nade, kind, -1))

    # The agents go one after the other: an item goes to the lowest agent that wants it. Only the agents that use take
    # a pass: in most ticks nobody does, so they cost none.
    start = (want & alive, items, g, held, jnp.full(agents, -1, jnp.int32))
    _, items, g, held, taken = jax.lax.while_loop(lambda loop: loop[0].any(), one_agent, start)
    return items, {k: g[k] for k in names}, held[:, 0] if flat else held, taken


# The prefix of the item state an engine hook keeps for the drops (`initial_items`, `play_tick`).
ITEM: Final = "item_"


def initial_items(alive: Any, capacity: int = ITEM_LIMIT) -> dict[str, np.ndarray[Any, Any]]:
    """The item state of the rounds x agents `alive` (who is alive at the start) with an empty world: the
    `ItemTables` fields with a round axis, ``item_area`` (the area index each item lies in), ``item_age`` (the ticks
    since its drop) and ``item_alive`` (who was alive at the end of the last tick, so the next tick sees who died)."""
    alive = np.asarray(alive, bool)
    rounds = alive.shape[0]
    empty = no_items(capacity)
    state = {ITEM + name: np.repeat(np.asarray(value)[None], rounds, axis=0) for name, value in empty._asdict().items()}
    state[ITEM + "area"] = np.zeros((rounds, capacity), np.int32)
    state[ITEM + "age"] = np.zeros((rounds, capacity), np.int32)
    state[ITEM + "alive"] = alive.copy()
    return state


def view_directions(view: Any) -> tuple[Any, Any]:
    """A x 3 unit view directions from A x 2 (yaw, pitch) in degrees, pitch up positive, and which rows have a view
    (a NaN row: an agent no motor turns, which cannot aim a use)."""
    yaw, pitch = jnp.radians(view[:, 0]), jnp.radians(view[:, 1])
    has = jnp.isfinite(yaw) & jnp.isfinite(pitch)
    yaw, pitch = jnp.where(has, yaw, 0.0), jnp.where(has, pitch, 0.0)
    flat = jnp.cos(pitch)
    return jnp.stack([flat * jnp.cos(yaw), flat * jnp.sin(yaw), jnp.sin(pitch)], axis=-1), has


def hand_reaches(grid: tuple[Any, ...], eyes: Any, items: ItemTables, box: UseBox = ITEM_BOX) -> jax.Array:
    """A x capacity: whether the use search has a clear line from each eye (A x 3) to each item, in the hull field
    `grid` (as `hullfield.hull_sight` takes it). The game traces to the nearest point of the item's box, then to its
    centre, and one clear line is enough. The trace stops at glass and at grates as well as at walls, and so does a
    body, so the field of the hull has all three. It also has the player clip, which does not stop the game's trace.

    A cell of the field holds one height for `CELL` units of ground, so a floor blocks a line only when it rises more
    than half a cell above it, and the last cell before the item does not count: an item can lie against a wall. An
    item farther away than the search goes is not reached. Only the `LINES` items nearest to an eye get a line."""
    count = items.kind.shape[0]
    if count > LINES:
        gap = jnp.where(items.kind == FREE, jnp.inf, jnp.square(items.pos[None] - eyes[:, None]).sum(axis=-1))
        nearest = jax.lax.top_k(-gap, LINES)[1]
        found = jax.vmap(lambda eye, row: _reaches(grid, eye[None], items.pos[row], box)[0])(eyes, nearest)
        rows = jnp.arange(len(eyes))[:, None]
        spread: jax.Array = jnp.zeros((len(eyes), count), jnp.bool_).at[rows, nearest].set(found)
        return spread
    return _reaches(grid, eyes, items.pos, box)


def _reaches(grid: tuple[Any, ...], eyes: Any, pos: Any, box: UseBox) -> jax.Array:
    """`hand_reaches` for the items at `pos` (N x 3): A x N."""
    floors, free, origin = grid[:3]
    nx, ny = _extent(floors)
    half = jnp.asarray(box.half, jnp.float32)
    centre = pos + jnp.asarray([0.0, 0.0, box.middle], jnp.float32)
    eye = eyes[:, None]
    ends = jnp.stack(
        [jnp.clip(eye, centre - half, centre + half), jnp.broadcast_to(centre, (len(eyes), *centre.shape))]
    )
    line = ends - eye
    length = jnp.linalg.norm(line, axis=-1)
    longest = PICKUP_REACH + float(np.linalg.norm(box.half)) + RAY_TOLERANCE
    samples = math.ceil(longest / CELL) + 1
    share = (jnp.arange(samples, dtype=jnp.float32) + 1.0) / (samples + 1.0)
    points = eye[..., None, :] + line[..., None, :] * share[:, None]
    cell = jnp.round((points[..., :2] - origin[:2]) / CELL).astype(jnp.int32)
    i, j = jnp.clip(cell[..., 0], 0, nx - 1), jnp.clip(cell[..., 1], 0, ny - 1)
    inside = (cell[..., 0] == i) & (cell[..., 1] == j)
    f, room = _heights(floors, free, (i, j) if len(grid) == 3 else (grid[3], i, j), origin)
    z = points[..., 2:]
    # A cell with no floor at all is not read as a wall, as in `hullfield.hull_sight`.
    solid = ~jnp.any((f - CELL / 2 <= z) & (z <= f + room), axis=-1) & jnp.any(jnp.isfinite(f), axis=-1) & inside
    solid &= length[..., None] * (1.0 - share) > CELL
    result: jax.Array = ((length <= longest) & ~solid.any(axis=-1)).any(axis=0)
    return result


def items_in_sight(sees_area: Any, area: Any, item_area: Any) -> Any:
    """... x A x capacity: whether the eye of each agent (its area index in `area`, ... x A) sees each item (its area
    index in `item_area`, ... x capacity) by the engine's sight test between areas, `sees_area`. An item in the
    agent's own area is in sight. Works on NumPy and JAX arrays, with or without a round axis."""
    mine, theirs = area[..., :, None], item_area[..., None, :]
    return sees_area[mine, theirs] | (mine == theirs)


def could_see(nav: Any, rays: Any) -> np.ndarray[Any, Any]:
    """Areas x areas: whether a player anywhere in an area could see something in another one, for `play_tick`. `nav` is
    the visibility of the nav mesh and `rays` that of the simulator, both packed as `SimMap` holds them. The union
    stands in for the game's own table, which the maps of the simulator do not have."""
    count = len(nav)
    table = np.unpackbits(np.asarray(nav), axis=1)[:, :count] | np.unpackbits(np.asarray(rays), axis=1)[:, :count]
    return (table | table.T | np.eye(count, dtype=np.uint8)).astype(bool)


def _areas_of(
    items: ItemTables, before: ItemTables, item_area: Any, item_age: Any, *, positions: Any, area: Any
) -> tuple[Any, Any]:
    """The area and the age of each item: an item that appeared or moved this tick lies where an agent stood (its death
    or its swap), so it takes the area of the agent at its position and is new; the others keep theirs."""
    changed = (items.kind != FREE) & ((before.kind == FREE) | (items.pos != before.pos).any(axis=1))
    gap = ((items.pos[:, None, :] - positions[None, :, :]) ** 2).sum(axis=-1)
    return jnp.where(changed, area[jnp.argmin(gap, axis=1)], item_area), jnp.where(changed, 0, item_age)


def _expire(items: ItemTables, item_area: Any, age: Any, *, area: Any, alive: Any, near: Any) -> ItemTables:
    """The items without those that lie longer than `ITEM_SECONDS` where no living player could see them."""
    watched = (near[area[:, None], item_area[None]] & alive[:, None]).any(axis=0)
    gone = (age * TICK > ITEM_SECONDS) & ~watched
    return items._replace(kind=jnp.where(gone, FREE, items.kind))


def play_tick(
    own: dict[str, Any],
    g: dict[str, Any],
    grenades: Any,
    *,
    positions: Any,
    eyes: Any,
    view: Any,
    alive: Any,
    live: Any,
    area: Any,
    want: Any,
    draw: Any,
    sees_area: Any,
    hull: tuple[Any, ...] | None = None,
    rules: CarryRules | None = None,
    near: Any = None,
) -> tuple[dict[str, Any], dict[str, Any], Any, Any, Any]:
    """One tick of drops and pickups for one round, on the item state of `initial_items` (`own`, without the round
    axis). The agents alive last tick and dead now (`alive`) drop at their positions; then the agents in `want` that
    are alive and `live` (the round is played) use, from `eyes` along `view` (A x 2 degrees, after the turn
    limits). `draw` is the draw time of each gun of the catalogue in seconds. An item is out of reach
    when no line of `hand_reaches` in the hull field `hull` is clear. A caller with no field has only the engine's
    sight test between areas, `sees_area`, which knows no wall inside an area and sees through glass. `near` (areas x
    areas, `could_see`) says from where a player keeps an old item in the world; without it `sees_area` does. Returns
    the item state, the gun state, the grenade counts after the drops, the grenades each agent picked up (same shape
    as `grenades`) and the kind of the item each agent took (-1 for none)."""
    items = ItemTables(*(own[ITEM + name] for name in ItemTables._fields))
    died = own[ITEM + "alive"] & ~alive
    age = own[ITEM + "age"] + live
    keeps_from = sees_area if near is None else near
    items = _expire(items, own[ITEM + "area"], age, area=area, alive=alive, near=keeps_from)
    start = items
    items, g, kept = drop_on_death(items, g, grenades, positions, died, rules=rules, age=age)
    # A slot that was freed for a new item has another place, unless two players died at one point.
    item_area, age = _areas_of(items, start, own[ITEM + "area"], age, positions=positions, area=area)
    directions, has_view = view_directions(view)
    blocked = ~(items_in_sight(sees_area, area, item_area) if hull is None else hand_reaches(hull, eyes, items))
    before = items
    items, g, got, taken = pickup_taking(
        items,
        g,
        kept,
        positions,
        eyes=eyes,
        views=directions,
        alive=alive & live,
        want=want & has_view,
        draw=draw,
        blocked=blocked,
        rules=rules,
    )
    item_area, age = _areas_of(items, before, item_area, age, positions=positions, area=area)
    new = {ITEM + name: value for name, value in items._asdict().items()}
    new[ITEM + "area"] = item_area
    new[ITEM + "age"] = age
    new[ITEM + "alive"] = alive
    return new, g, kept, got - kept, taken


__all__ = [
    "FIREARM",
    "FREE",
    "GRENADE",
    "GUN_SLOTS",
    "ITEM",
    "ITEM_CENTRE_HEIGHT",
    "ITEM_HALF_SIZE",
    "ITEM_LIMIT",
    "ITEM_SECONDS",
    "MIN_ITEM_LIFE",
    "MIN_ITEM_LIMIT",
    "MIN_USE_DOT",
    "NEAR_AIM_RANGE",
    "NO_LIMIT",
    "PICKUP_RANGE",
    "PICKUP_REACH",
    "PICKUP_SECONDS",
    "PRIMARY",
    "RAY_TOLERANCE",
    "SECONDARY",
    "CarryRules",
    "ItemTables",
    "UseBox",
    "could_see",
    "drop_on_death",
    "finds_own",
    "hand_reaches",
    "initial_items",
    "items_in_sight",
    "no_items",
    "pickup_taking",
    "pickup_tick",
    "plain_rules",
    "play_tick",
    "ray_box",
    "use_pick",
    "view_directions",
]
