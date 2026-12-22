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

* On death an agent's held firearm (with its loaded clip) and its grenades become items at its position.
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
  `blocked`, a caller's agents x items array, marks an item with a wall between it and the eye: it is no
  candidate.
* A firearm pickup puts the item's gun in slot 0 and drops the held firearm in its place, loaded rounds
  only. The agent has the rounds loaded in the item and no reserve of the new weapon, and loses the magazines
  of the weapon it dropped, unless they load into the new one: magazines of the same ammunition type and size do
  (measured: an ``mk18``'s load into an ``m4a1``, an ``m249``'s do not), and so do the spares of the same weapon.
  Magazines of one type that differ in size (a ``sterling``'s for an ``mp5``) are not measured and are lost.
  The gun is in the inventory after `PICKUP_SECONDS` and is then drawn: it cannot fire until its own draw
  time has passed too. Its first owner racked it, so it is not racked again. Any reload stops.
* A grenade pickup gives one grenade and no swap.
* Items never leave the world and the world has no limit up to `MIN_ITEM_LIMIT` items: the measurement gives
  only lower bounds (a dropped item stayed more than 120 s, and 20 drops all stayed). The simulator uses the
  bounds as given: no lifetime, and a capacity chosen by the caller of at least `MIN_ITEM_LIMIT`. A drop
  that finds no free slot is lost.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxguns import NONE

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
# Measured lower bounds on the item limit (all 20 drops stayed) and on the item life (120 s).
MIN_ITEM_LIMIT: Final = 20
MIN_ITEM_LIFE: Final = 120.0


class ItemTables(NamedTuple):
    kind: Any
    pos: Any
    gun: Any
    rounds: Any
    count: Any
    grenade_kind: Any


def no_items(capacity: int = MIN_ITEM_LIMIT) -> ItemTables:
    """An empty world with `capacity` slots; refuses a capacity below the measured lower bound."""
    if capacity < MIN_ITEM_LIMIT:
        raise ValueError(f"capacity must be at least {MIN_ITEM_LIMIT}, the measured lower bound of the item limit")
    return ItemTables(
        kind=jnp.zeros(capacity, jnp.int32),
        pos=jnp.zeros((capacity, 3), jnp.float32),
        gun=jnp.zeros(capacity, jnp.int32),
        rounds=jnp.zeros(capacity, jnp.int32),
        count=jnp.zeros(capacity, jnp.int32),
        grenade_kind=jnp.zeros(capacity, jnp.int32),
    )


def _put(
    items: ItemTables, kind: int, pos: Any, *, gun: Any, rounds: Any, count: Any, when: Any, grenade_kind: Any = 0
) -> ItemTables:
    """Put one item in the first free slot when `when` holds; with no free slot, nothing."""
    free = items.kind == FREE
    slot = jnp.argmax(free)
    ok = when & free.any()
    hit = (jnp.arange(free.shape[0]) == slot) & ok
    return ItemTables(
        kind=jnp.where(hit, kind, items.kind),
        pos=jnp.where(hit[:, None], pos[None, :], items.pos),
        gun=jnp.where(hit, gun, items.gun),
        rounds=jnp.where(hit, rounds, items.rounds),
        count=jnp.where(hit, count, items.count),
        grenade_kind=jnp.where(hit, grenade_kind, items.grenade_kind),
    )


def drop_on_death(
    items: ItemTables, g: dict[str, Any], grenades: Any, positions: Any, died: Any
) -> tuple[ItemTables, dict[str, Any], Any]:
    """The agents in `died` drop their firearm (loaded clip only) and their grenades at their positions.
    Returns the items, the gun state with the dead agents' guns emptied, and their grenade counts (0)."""
    flat = grenades.ndim == 1
    held = grenades[:, None] if flat else grenades
    for a in range(positions.shape[0]):
        has_gun = died[a]
        items = _put(items, FIREARM, positions[a], gun=g["kit"][a], rounds=g["clip"][a], count=0, when=has_gun)
        for k in range(held.shape[1]):
            items = _put(
                items,
                GRENADE,
                positions[a],
                gun=0,
                rounds=0,
                count=held[a, k],
                when=died[a] & (held[a, k] > 0),
                grenade_kind=k,
            )
    g = {
        **g,
        "clip": jnp.where(died, 0, g["clip"]),
        "mags": jnp.where(died[:, None], 0, g["mags"]),
    }
    kept = jnp.where(died if flat else died[:, None], 0, grenades)
    return items, g, kept


def _use_search(items: ItemTables, eye: Any, view: Any, sees: Any) -> tuple[Any, Any]:
    """Which items the use search of one agent finds, and a score for each (higher wins): a ray hit scores 2
    less its distance in thousandths, a near match its dot product with the view."""
    half = jnp.asarray(ITEM_HALF_SIZE, jnp.float32)
    centre = items.pos + jnp.asarray([0.0, 0.0, ITEM_CENTRE_HEIGHT], jnp.float32)
    lo, hi = centre - half, centre + half
    nearest = jnp.clip(eye[None, :], lo, hi)
    to_box = nearest - eye[None, :]
    dist = jnp.sqrt((to_box**2).sum(axis=1))
    # Ray against the widened box (slab test); a ray parallel to an axis only passes inside that slab.
    parallel = jnp.abs(view) < 1e-9
    inv = jnp.where(parallel, jnp.where(view < 0, -1e9, 1e9), 1.0 / jnp.where(parallel, 1.0, view))
    t1 = (lo - RAY_TOLERANCE - eye[None, :]) * inv[None, :]
    t2 = (hi + RAY_TOLERANCE - eye[None, :]) * inv[None, :]
    enter = jnp.maximum(jnp.minimum(t1, t2).max(axis=1), 0.0)
    leave = jnp.maximum(t1, t2).min(axis=1)
    hit = (leave >= enter) & (enter <= PICKUP_REACH)
    dot = (to_box * view[None, :]).sum(axis=1) / jnp.maximum(dist, 1e-6)
    near_match = (dist <= NEAR_AIM_RANGE) & (dot >= MIN_USE_DOT)
    found = (items.kind != FREE) & (hit | near_match) & sees
    score = jnp.where(hit, 2.0 - enter / 1000.0, dot)
    return found, score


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
    magazine_type: Any = None,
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
        magazine_type=magazine_type,
    )
    return items, g, grenades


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
    magazine_type: Any = None,
) -> tuple[ItemTables, dict[str, Any], Any, Any]:
    """One tick of pickups for the agents in `want` (the pickup intent) that are alive. `eyes` are the eye
    positions and `views` the unit view directions of this tick, after the turn limits, one row per agent; the
    eye includes the stance height (standing: the 69 units of the measurement). `draw` is the draw time of each gun of
    the catalogue in seconds (`GunTables.draw`). `blocked` (agents x items, optional) marks the items a wall hides
    from the eye. `magazine_type` is each catalogue gun's `GunTables.magazine_type`: the agent keeps its spares when
    the new gun's equals the held one's (`None`: only for the same catalogue row). Returns the items, the gun state,
    the grenade counts and the kind of the item each agent took (`FIREARM` or `GRENADE`; -1 for none)."""
    flat = grenades.ndim == 1
    if flat:
        grenades = grenades[:, None]
    taken = []
    for a in range(positions.shape[0]):
        sees = jnp.ones(items.kind.shape[0], bool) if blocked is None else ~blocked[a]
        take, slot = use_pick(items, eyes[a], views[a], sees & want[a] & alive[a])
        slot_hot = jnp.arange(items.kind.shape[0]) == slot
        taken.append(jnp.where(take, items.kind[slot], -1))
        is_gun = take & (items.kind[slot] == FIREARM)
        is_nade = take & (items.kind[slot] == GRENADE)
        # A grenade pickup: one grenade out of the item.
        grenades = grenades.at[a, items.grenade_kind[slot]].add(is_nade.astype(grenades.dtype))
        left = items.count - (slot_hot & is_nade).astype(jnp.int32)
        emptied = slot_hot & is_nade & (left <= 0)
        # A firearm pickup: swap the held firearm into the item's slot.
        held_gun, held_clip = g["kit"][a], g["clip"][a]
        new_gun, new_clip = items.gun[slot], items.rounds[slot]
        loads = new_gun == held_gun if magazine_type is None else magazine_type[new_gun] == magazine_type[held_gun]
        swap_hot = slot_hot & is_gun
        items = ItemTables(
            kind=jnp.where(emptied, FREE, items.kind),
            pos=jnp.where(swap_hot[:, None], positions[a][None, :], items.pos),
            gun=jnp.where(swap_hot, held_gun, items.gun),
            rounds=jnp.where(swap_hot, held_clip, items.rounds),
            count=left,
            grenade_kind=items.grenade_kind,
        )
        row = jnp.arange(g["kit"].shape[0]) == a
        mine = row & is_gun
        lost = mine[:, None] & ~loads
        g = {
            **g,
            "kit": jnp.where(mine, new_gun, g["kit"]),
            "clip": jnp.where(mine, new_clip, g["clip"]),
            "mags": jnp.where(lost, 0, g["mags"]),
            "estimate": jnp.where(mine, new_clip.astype(jnp.float32), g["estimate"]),
            "burst": jnp.where(mine, 0, g["burst"]),
            "kind": jnp.where(mine, NONE, g["kind"]),
            "reload": jnp.where(mine, 0.0, g["reload"]),
            "wait": jnp.where(mine, PICKUP_SECONDS + draw[new_gun], g["wait"]),
            "racked": g["racked"] | mine,
        }
    return items, g, grenades[:, 0] if flat else grenades, jnp.stack(taken).astype(jnp.int32)


# The prefix of the item state an engine hook keeps for the drops (`initial_items`, `play_tick`).
ITEM: Final = "item_"


def initial_items(alive: Any, capacity: int = MIN_ITEM_LIMIT) -> dict[str, np.ndarray[Any, Any]]:
    """The item state of the rounds x agents `alive` (who is alive at the start) with an empty world: the
    `ItemTables` fields with a round axis, ``item_area`` (the area index each item lies in) and ``item_alive`` (who
    was alive at the end of the last tick, so the next tick sees who died)."""
    alive = np.asarray(alive, bool)
    rounds = alive.shape[0]
    empty = no_items(capacity)
    state = {ITEM + name: np.repeat(np.asarray(value)[None], rounds, axis=0) for name, value in empty._asdict().items()}
    state[ITEM + "area"] = np.zeros((rounds, capacity), np.int32)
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


def items_in_sight(sees_area: Any, area: Any, item_area: Any) -> Any:
    """... x A x capacity: whether the eye of each agent (its area index in `area`, ... x A) sees each item (its area
    index in `item_area`, ... x capacity) by the engine's sight test between areas, `sees_area`. An item in the
    agent's own area is in sight. Works on NumPy and JAX arrays, with or without a round axis."""
    mine, theirs = area[..., :, None], item_area[..., None, :]
    return sees_area[mine, theirs] | (mine == theirs)


def _areas_of(items: ItemTables, before: ItemTables, item_area: Any, positions: Any, area: Any) -> Any:
    """The area of each item: an item that appeared or moved this tick lies where an agent stood (its death or its
    swap), so it takes the area of the agent at its position; the others keep theirs."""
    changed = (items.kind != FREE) & ((before.kind == FREE) | (items.pos != before.pos).any(axis=1))
    gap = ((items.pos[:, None, :] - positions[None, :, :]) ** 2).sum(axis=-1)
    return jnp.where(changed, area[jnp.argmin(gap, axis=1)], item_area)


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
    magazine_type: Any = None,
) -> tuple[dict[str, Any], dict[str, Any], Any, Any, Any]:
    """One tick of drops and pickups for one round, on the item state of `initial_items` (`own`, without the round
    axis). The agents alive last tick and dead now (`alive`) drop at their positions; then the agents in `want` that
    are alive and `live` (the round is played) use, from `eyes` along `view` (A x 2 degrees, after the turn
    limits). `draw` is the draw time of each gun of the catalogue in seconds and `magazine_type` which guns load each
    other's spares (`pickup_taking`). An item is hidden from an eye when the
    area of the eye does not see the area of the item in `sees_area`, the engine's sight test between areas. Returns
    the item state, the gun state, the grenade counts after the drops, the grenades each agent picked up (same shape
    as `grenades`) and the kind of the item each agent took (-1 for none)."""
    items = ItemTables(*(own[ITEM + name] for name in ItemTables._fields))
    died = own[ITEM + "alive"] & ~alive
    start = items
    items, g, kept = drop_on_death(items, g, grenades, positions, died)
    item_area = _areas_of(items, start, own[ITEM + "area"], positions, area)
    directions, has_view = view_directions(view)
    blocked = ~items_in_sight(sees_area, area, item_area)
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
        magazine_type=magazine_type,
    )
    item_area = _areas_of(items, before, item_area, positions, area)
    new = {ITEM + name: value for name, value in items._asdict().items()}
    new[ITEM + "area"] = item_area
    new[ITEM + "alive"] = alive
    return new, g, kept, got - kept, taken


__all__ = [
    "FIREARM",
    "FREE",
    "GRENADE",
    "ITEM",
    "ITEM_CENTRE_HEIGHT",
    "ITEM_HALF_SIZE",
    "MIN_ITEM_LIFE",
    "MIN_ITEM_LIMIT",
    "MIN_USE_DOT",
    "NEAR_AIM_RANGE",
    "PICKUP_RANGE",
    "PICKUP_REACH",
    "PICKUP_SECONDS",
    "RAY_TOLERANCE",
    "ItemTables",
    "drop_on_death",
    "initial_items",
    "items_in_sight",
    "no_items",
    "pickup_taking",
    "pickup_tick",
    "play_tick",
    "use_pick",
    "view_directions",
]
