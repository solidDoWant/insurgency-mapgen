"""The dropped items each level-1 bot knows of: up to `SLOTS` slots made only from what the bot itself saw.

With `Level1Config.contract` on, each team has R x L slot lists, one for each bot of each round, and no list is shared
between bots. A slot is made only when the bot sees an item, or sees an agent die or swap a weapon (`feed`). Teammates
do not share item sightings: no game channel carries them, so each bot's memory is fed by its own sight alone.

Everything is a compiled function of a flat dict of arrays with rounds on axis 0 (`setup`): the slots are
`item.TEAM.*` (R x L x `SLOTS`, a free slot has index -1 and stands behind the used ones), the held pickup orders
`pickup.TEAM.*`. `feed` is the part of a tick, `decide`, `hold` and `report` that of a decision and `rows` the
observation.

What a slot holds is what the bot saw, never the world's item:

- the position where the bot last saw the item. For an item it saw fall, that is where it saw the owner die or swap,
  not where the item came to rest; the position moves only when the bot sees the item itself;
- the kind (firearm or grenade), the firearm's class row (engagement class and kit numbers, never an item id) and
  the grenade kind (one-hot over the order schema's utility kinds; a firearm and a free row show none);
- the firearm's fill: exact for the bot's own drop, else `fill_prior` less the rounds the bot saw the owner fire
  since its last seen reload, over the gun's magazine, clipped to [0, 1]. An item seen lying with no drop seen
  gets the prior;
- the grenade count: exact for its own drop, else 1;
- the `not found` mark that level 0's pickup sets. A marked slot is removed at the next decision
  (`decide`) unless the bot saw the item again before it, which clears the mark. Slots re-sort on every
  sighting, so a pickup names its item by the handle of the slot it chose (`hold`, from the slot
  order the decision saw), and the mark goes to that item wherever its slot is by then.

A world index that a later item reuses is not the same item: when the bot sees the index of a slot farther than
`REUSE_DISTANCE` from where it remembered it, or holding another kind or gun, the slot's fill and count start again
from what a fresh sighting gives. Each slot carries a generation, new whenever a slot is made or starts again, and
the handle is the world index with that generation: a `not found` for a handle whose generation is gone (the index
now holds another item) marks nothing.

The slots in the observation are newest sighting first, then nearest, padded with empty slots. With more than
`SLOTS` items known, the oldest (then the farthest) is forgotten. The world's item index is the handle to match a new
sighting of the same item; it never reaches the observation.

A pickup order given at a spot where the same bot's pickup just ended `not found` is a repeated pickup: a new order
(not the held one given again at the next decision) within `PICKUP_RANGE` of the spot, at most `REPEAT_SECONDS` after
the `not found`, with no sighting of an item near the spot since. Information only: no pass rule reads the count. Each
bot keeps `SPOTS` spots; `pickup.TEAM.lost` counts those that a newer one pushed out while they still counted.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import floorsight, level1senses, level1sight
from mapgen.sim.constants import TICK
from mapgen.sim.jaxdrops import FIREARM, FREE, GRENADE, PICKUP_RANGE, items_in_sight
from mapgen.sim.level0order import PICKUP_DONE, PICKUP_NOT_FOUND
from mapgen.sim.ordercontract import UTILITY_FRAG, UTILITY_NAMES
from mapgen.sim.policy import ENGAGEMENT_CLASSES
from mapgen.sim.sightfield import RISE
from mapgen.sim.weapon_stats import LAYOUT as GUN_STATS

SLOTS: Final = 4
# Positions in the observation are relative to the bot and divided by this, in units.
POSITION_SCALE: Final = 128.0
# The item kinds a slot can show, one-hot in this order.
ITEM_KINDS: Final = ("firearm", "grenade")
# The grenade kinds a slot can show: the utility kinds of the shared order schema that are thrown, not fired.
GRENADE_KINDS: Final = tuple(k for k in UTILITY_NAMES[UTILITY_FRAG:] if k != "launcher")
# A firearm's class row: its engagement class (one-hot over `policy.ENGAGEMENT_CLASSES`), then its played stats
# (`weapon_stats.LAYOUT`).
CLASS_WIDTH: Final = len(ENGAGEMENT_CLASSES) + len(GUN_STATS)
# Units between the remembered and the seen place of a world index beyond which it is taken for another item. An item
# moves only when an agent swaps a gun into its index at the swapper's place, within the pickup range of the old one.
REUSE_DISTANCE: Final = PICKUP_RANGE
# The share of its magazine a gun dropped by another agent is believed to hold before any shot is counted. A starting
# value, not measured: the mean fill at death is to come from played rounds.
FILL_PRIOR: Final = 0.5

# The observation fields of the item slots, in order.
FIELDS: Final = (
    "item_known",
    "item_position",
    "item_seen_ago",
    "item_in_sight",
    "item_kind",
    "item_class",
    "item_fill",
    "item_grenade_kind",
    "item_count",
    "item_not_found",
)

# What a checkpoint trained with the contract on learned the item slots from: a change means retrain.
LAYOUT: Final = {
    "fields": list(FIELDS),
    "slots": SLOTS,
    "position_scale": POSITION_SCALE,
    "class_width": CLASS_WIDTH,
    "fill_prior": FILL_PRIOR,
    "item_kinds": list(ITEM_KINDS),
    "grenade_kinds": list(GRENADE_KINDS),
}
# A spot where a pickup ended `not found` counts this long, and each bot keeps so many of them.
REPEAT_SECONDS: Final = 30.0
REPEAT_TICKS: Final = round(REPEAT_SECONDS / TICK)
SPOTS: Final = 16
# How near a new item an agent must stand to be the one that dropped it, and know it as its own drop.
DROP_REACH: Final = 64.0
# The last-seen tick of a free slot and the spot tick of a free spot: older than any.
NEVER: Final = -(2**30)


class Rules(NamedTuple):
    """What the item memory follows: the same for every tick of a stage."""

    teams: tuple[tuple[int, tuple[int, ...]], ...]  # each team with its players, as agent indices
    looks: level1sight.Looks
    # Whether smoke, flash and dark are asked of a look at an item.
    obscured: bool
    stream: int  # of the draws of those looks
    fill_prior: float
    # Dropped grenades are remembered among the explosives (`level1known`), so the slots hold firearms alone.
    firearms_only: bool = False


class Tables(NamedTuple):
    """The fixed tables of a play."""

    class_rows: Any  # G x `CLASS_WIDTH`: the class row of each gun of the catalogue, at least one row
    magazines: Any  # G: each gun's magazine in rounds
    grenade_columns: Any  # for each column of the agents' grenade counts its index in `GRENADE_KINDS`, -1 for none
    grid: tuple[Any, ...] | None  # the sight grid; None to see by the areas
    boards: Any  # the breakable boards of the grid
    sight: Any  # areas x areas: the sight between areas, used without the grid
    light: Any  # areas: the light of each area


def catalogue(
    class_rows: Any, magazines: Any, columns: tuple[str | None, ...]
) -> tuple[Any, Any, np.ndarray[Any, np.dtype[np.int32]]]:
    """The first three of `Tables`, from the catalogue's class rows (G x `CLASS_WIDTH`) and magazines (G) and the kind
    of each grenade column (None: a kind a slot cannot show). An empty catalogue gets one row of zeros."""
    if any(k is not None and k not in GRENADE_KINDS for k in columns):
        raise ValueError(f"grenade columns {columns} name a kind not in {GRENADE_KINDS}")
    if not len(class_rows):
        class_rows, magazines = np.zeros((1, np.shape(class_rows)[1]), np.float32), np.zeros(1, np.int32)
    kinds = [-1 if k is None else GRENADE_KINDS.index(k) for k in columns] or [-1]
    return (
        jnp.asarray(class_rows, jnp.float32),
        jnp.asarray(magazines, jnp.int32),
        np.asarray(kinds, np.int32),
    )


# The fields of a slot in the state, with the value of a free one.
_FREE_SLOT: Final = {
    "index": -1,  # the world item index; never observed
    "seen": NEVER,  # the tick of the last sighting
    "position": 0.0,
    "kind": -1,
    "gun": 0,
    "fill": 0.0,
    "nade": -1,  # an index into `GRENADE_KINDS`, -1 for none
    "count": 0,
    "gen": 0,  # new each time the slot is made or its belief starts again; part of the handle
    "not_found": False,
}
_FLOATS: Final = ("position", "fill")


def setup(rounds: int, teams: Mapping[int, int], agents: int) -> dict[str, np.ndarray[Any, Any]]:
    """The item memory and the pickup orders of the teams `teams` (team to its number of players) in a batch of
    `agents`, before the first tick."""
    out: dict[str, np.ndarray[Any, Any]] = {}
    for team, size in teams.items():
        slots = (rounds, size, SLOTS)
        for name, free in _FREE_SLOT.items():
            kind = np.float32 if name in _FLOATS else bool if name == "not_found" else np.int32
            shape = (*slots, 3) if name == "position" else slots
            out[f"item.{team}.{name}"] = np.full(shape, free, kind)
        # The generations used up so far, and the rounds each bot saw each agent fire since it saw it reload.
        out[f"item.{team}.gens"] = np.zeros((rounds, size), np.int32)
        out[f"item.{team}.fired"] = np.zeros((rounds, size, agents), np.int32)
        # The handle and kind in each slot as the last decision saw them.
        for name in ("decided_index", "decided_gen", "decided_kind"):
            out[f"item.{team}.{name}"] = np.full(slots, -1, np.int32)
        bots = (rounds, size)
        out[f"pickup.{team}.has"] = np.zeros(bots, bool)
        out[f"pickup.{team}.point"] = np.zeros((*bots, 3), np.float32)
        for name in ("item", "gen", "kind", "counted_item", "counted_gen"):
            out[f"pickup.{team}.{name}"] = np.full(bots, -1, np.int32)
        for name in ("orders", "repeated", "lost"):
            out[f"pickup.{team}.{name}"] = np.zeros(bots, np.int32)
        out[f"pickup.{team}.spot"] = np.zeros((*bots, SPOTS, 3), np.float32)
        out[f"pickup.{team}.spot_tick"] = np.full((*bots, SPOTS), NEVER, np.int32)
    return out


def _worse(slot: Mapping[str, Any], than: Mapping[str, Any]) -> Any:
    """Whether `slot` stands behind `than`: seen longer ago, then farther, then the higher world index."""
    tie = (slot["gap"] > than["gap"]) | ((slot["gap"] == than["gap"]) & (slot["index"] > than["index"]))
    return (slot["seen"] < than["seen"]) | ((slot["seen"] == than["seen"]) & tie)


def _worst(slots: Mapping[str, Any]) -> Any:
    """The slot behind all others (a free one when there is one)."""
    order = {name: slots[name] for name in ("seen", "gap", "index")}
    behind = _worse({k: v[:, None] for k, v in order.items()}, {k: v[None] for k, v in order.items()})
    return jnp.argmax(behind.sum(axis=-1))


def _put(slots: Mapping[str, Any], at: Any, new: Mapping[str, Any], write: Any) -> dict[str, Any]:
    """`slots` with `new` in slot `at`, where `write`."""
    return {k: v.at[at].set(jnp.where(write, jnp.asarray(new[k]).astype(v.dtype), v[at])) for k, v in slots.items()}


def _see_drop(carry: tuple[dict[str, Any], Any], item: Mapping[str, Any]) -> tuple[tuple[dict[str, Any], Any], None]:
    """One dropped item that the bot saw fall (`item["takes"]`): a slot where the owner stood."""
    slots, gens = carry
    takes = item["takes"]
    # A slot of this index goes first.
    old = takes & (slots["index"] == item["index"])
    slots = {
        k: jnp.where(old.reshape(-1, *[1] * (v.ndim - 1)), _FREE_SLOT.get(k, 0.0), v).astype(v.dtype)
        for k, v in slots.items()
    }
    at = _worst(slots)
    write = takes & ~_worse(item, {k: v[at] for k, v in slots.items()})
    gens = gens + takes
    slots = _put(slots, at, {**item, "gen": gens, "not_found": False}, write)
    return (slots, gens), None


def _see_item(carry: tuple[dict[str, Any], Any], item: Mapping[str, Any]) -> tuple[tuple[dict[str, Any], Any], None]:
    """One world item that the bot sees now (`item["takes"]`): its slot is brought up to date or made."""
    slots, gens = carry
    takes = item["takes"]
    mine = slots["index"] == item["index"]
    found = mine.any()
    at = jnp.where(found, jnp.argmax(mine), _worst(slots))
    old = {k: v[at] for k, v in slots.items()}
    # A new item behind a full list would go again at once: only its generation is used up.
    skipped = ~found & _worse(item, old)
    moved = jnp.linalg.norm(item["position"] - old["position"]) > REUSE_DISTANCE
    # The index holds another item than the one remembered: the belief starts again.
    fresh = ~found | (old["kind"] != item["kind"]) | (old["gun"] != item["gun"]) | moved
    write = takes & ~skipped
    gens = gens + (takes & (fresh | skipped))
    new = {
        **item,
        "fill": jnp.where(fresh, item["fill"], old["fill"]),
        "count": jnp.where(fresh, 1, old["count"]),
        "gen": jnp.where(fresh, gens, old["gen"]),
        "not_found": False,
    }
    return (_put(slots, at, new, write), gens), None


def _bot(
    slots: Mapping[str, Any], gens: Any, here: Any, drops: Mapping[str, Any], sights: Mapping[str, Any]
) -> tuple[dict[str, Any], Any]:
    """One bot's slots after the drops it saw this tick (in the order of their owners) and then the items it sees."""
    gap = jnp.linalg.norm(slots["position"] - here, axis=-1)
    carry = ({**slots, "gap": gap}, gens)
    carry = jax.lax.scan(_see_drop, carry, {**drops, "gap": jnp.linalg.norm(drops["position"] - here, axis=-1)})[0]
    carry = jax.lax.scan(_see_item, carry, {**sights, "gap": jnp.linalg.norm(sights["position"] - here, axis=-1)})[0]
    after, gens = carry
    # Only a bot that took something in puts its slots in order again.
    order = jnp.lexsort((after["index"], after["gap"], -after["seen"]))
    changed = drops["takes"].any() | sights["takes"].any()
    order = jnp.where(changed, order, jnp.arange(SLOTS))
    return {k: after[k][order] for k in slots}, gens


def _slots(memory: Mapping[str, Any], team: int) -> dict[str, Any]:
    return {name: memory[f"item.{team}.{name}"] for name in _FREE_SLOT}


def sees_items(
    rules: Rules,
    tables: Tables,
    *,
    items: Mapping[str, Any],
    core: Mapping[str, Any],
    who: level1sight.Onlookers,
    tick: Any,
) -> Any:
    """R x A x C: which agent sees each world item now: inside its view and by the exact line from the eye when there is
    the sight grid, else by the areas, and past the dark, the smoke up and the flash blindness, as grenades are seen."""
    where, area = items["pos"], core["area_index"]
    lies = items["kind"] != FREE
    inside = jnp.ones((*area.shape, where.shape[1]), bool)
    if who.view_yaw is not None:
        inside = level1senses.in_view(where, core["positions"], who.view_yaw)
    if tables.grid is not None:
        clear = floorsight.wanted_lines(
            tables.grid,
            tables.boards,
            eyes=who.eyes,
            ends=where.astype(jnp.float32) + jnp.asarray([0.0, 0.0, RISE], jnp.float32),
            wanted=core["alive"][:, :, None] & lies[:, None, :] & inside,
            taken=core.get("breaking_taken"),
        )
    else:
        clear = items_in_sight(tables.sight, area, items["area"]) & inside
    if rules.obscured:
        level = None if rules.looks.dark is None else tables.light[items["area"]]
        clear &= level1sight.clear_of_smoke_and_flash(
            who, where.astype(jnp.float32), level, tick, stream=rules.stream, past_smoke=True, looks=rules.looks
        )
    return clear


def _dropped(items: Mapping[str, Any], before: Mapping[str, Any], positions: Any) -> dict[str, Any]:
    """One round's items that were dropped in this tick: `fresh` (C), the agent that stood nearest (`owner`, C), the
    first item of the same owner (`first`, C), the order in which the owners' drops are taken in (`order`, C) and
    which agents stand near what they dropped (`near`, A). An owner that came back to life elsewhere in this tick is no
    longer near, and then no other one is taken for it."""
    kind, pos = items["kind"], items["pos"]
    capacity = kind.shape[0]
    fresh = (kind != FREE) & ((before["kind"] == FREE) | (pos != before["pos"]).any(axis=-1))
    gap = ((positions[None] - pos[:, None]) ** 2).sum(axis=-1)  # C x A
    owner = jnp.argmin(gap, axis=-1)
    first = jnp.argmax(fresh[None] & (owner[None] == owner[:, None]), axis=-1)
    order = jnp.argsort(jnp.where(fresh, owner * capacity + jnp.arange(capacity), capacity * positions.shape[0]))
    reached = fresh & (gap.min(axis=-1) <= DROP_REACH**2)
    near = (reached[:, None] & (owner[:, None] == jnp.arange(positions.shape[0])[None])).any(axis=0)
    return {"fresh": fresh, "owner": owner, "first": first, "order": order, "near": near}


def _kinds(tables: Tables, items: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    """R x C: what a slot shows of each world item: whether it is a firearm, its gun's row (0 else) and its grenade
    kind."""
    kind, column, columns = items["kind"], items["grenade_kind"], tables.grenade_columns
    firearm = kind == FIREARM
    known = (kind == GRENADE) & (column >= 0) & (column < columns.shape[0])
    nade = jnp.where(known, columns[jnp.clip(column, 0, columns.shape[0] - 1)], -1)
    return firearm, jnp.where(firearm, items["gun"], 0), nade


def sighted(tables: Tables, items: Mapping[str, Any], visible: Any, *, tick: Any, fill_prior: float) -> dict[str, Any]:
    """What `take_in` takes of the world items (R x C) that each bot sees now (`visible`, R x L x C)."""
    kind = items["kind"]
    firearm, gun, nade = _kinds(tables, items)
    of_bot = visible.shape
    return {
        "takes": visible & (kind[:, None, :] != FREE),
        "index": jnp.broadcast_to(jnp.arange(of_bot[2]), of_bot),
        "seen": jnp.full(of_bot, tick, jnp.int32),
        "position": jnp.broadcast_to(items["pos"].astype(jnp.float32)[:, None], (*of_bot, 3)),
        "kind": jnp.broadcast_to(kind[:, None], of_bot),
        "gun": jnp.broadcast_to(gun[:, None], of_bot),
        "fill": jnp.broadcast_to(jnp.where(firearm, fill_prior, 0.0)[:, None], of_bot),
        "nade": jnp.broadcast_to(nade[:, None], of_bot),
        "count": jnp.ones(of_bot, jnp.int32),
    }


def fallen(
    tables: Tables,
    items: Mapping[str, Any],
    *,
    order: Any,
    takes: Any,
    where: Any,
    own: Any,
    fired: Any,
    tick: Any,
    fill_prior: float,
) -> dict[str, Any]:
    """What `take_in` takes of the items that each bot saw fall. `order` (R x L x C) names them in the order in which
    they are taken in, `takes` which of those the bot saw, `where` (R x L x C x 3) where their owner stood, `own`
    whether the bot dropped them itself and `fired` how many rounds it saw the owner fire. A bot knows the fill and the
    count of its own drop."""
    firearm, gun, nade = _kinds(tables, items)
    r = jnp.arange(order.shape[0])[:, None, None]
    kind, gun = items["kind"][r, order], gun[r, order]
    firearm = firearm[r, order]
    magazine = jnp.maximum(tables.magazines[gun], 1).astype(jnp.float32)
    # One division, so a whole number of rounds gives the same share as the rule's in double precision.
    left = jnp.where(own, items["rounds"][r, order], fill_prior * magazine - fired)
    return {
        "takes": takes & (kind != FREE),
        "index": order,
        "seen": jnp.full(order.shape, tick, jnp.int32),
        "position": where.astype(jnp.float32),
        "kind": kind,
        "gun": gun,
        "fill": jnp.where(firearm, jnp.clip(left / magazine, 0.0, 1.0), 0.0),
        "nade": nade[r, order],
        "count": jnp.where(own & ~firearm, items["count"][r, order], 1),
    }


@functools.partial(jax.jit, static_argnames=("team",))
def take_in(memory: Mapping[str, Any], *, team: int, here: Any, drops: Any, sights: Any) -> dict[str, Any]:
    """`memory` after each bot of `team`, standing at `here` (R x L x 3), took in the drops it saw (`fallen`) and then
    the items it sees (`sighted`)."""
    slots, gens = jax.vmap(jax.vmap(_bot))(
        _slots(memory, team), memory[f"item.{team}.gens"], here.astype(jnp.float32), drops, sights
    )
    return {**memory, **{f"item.{team}.{name}": v for name, v in slots.items()}, f"item.{team}.gens": gens}


@functools.partial(jax.jit, static_argnames=("rules",))
def feed(
    tables: Tables,
    memory: Mapping[str, Any],
    *,
    rules: Rules,
    items: Mapping[str, Any],
    before: Mapping[str, Any],
    core: Mapping[str, Any],
    who: level1sight.Onlookers,
    shots: Any,
    tick: Any,
) -> dict[str, Any]:
    """`memory` after one tick of drops: a bot that sees where an agent dropped items in this tick (a death or a swap)
    gets them as a drop it saw (its own when it dropped them), then every living bot sees the items in sight of its eye.
    Each bot counts the rounds it saw each agent fire since it last saw that agent reload, by the sight between players
    (`core["pair_sight"]`), for the fill of a gun it saw dropped. `items` are the world's items after the tick (R x C,
    with `area`), `before` their `kind` and `pos` before it, `shots` (R x A) the rounds fired in it. Also the spots of
    repeated pickups that a bot now sees an item at are no longer empty."""
    rounds, agents = core["alive"].shape
    alive, positions = core["alive"], core["positions"].astype(jnp.float32)
    if rules.firearms_only:
        items, before = (
            {**held, "kind": jnp.where(held["kind"] == GRENADE, FREE, held["kind"])} for held in (items, before)
        )
    sees = sees_items(rules, tables, items=items, core=core, who=who, tick=tick)
    drop = jax.vmap(_dropped)(dict(items), dict(before), positions)
    pos = items["pos"].astype(jnp.float32)
    reloading = core.get("reloading", jnp.zeros(alive.shape, bool))
    watches = core["pair_sight"] | jnp.eye(agents, dtype=bool)
    out = dict(memory)
    r = jnp.arange(rounds)[:, None, None]  # rounds x bots x items
    for team, players in rules.teams:
        mine = jnp.asarray(players)
        size = len(players)
        of_bot = (rounds, size, pos.shape[1])
        visible = sees[:, mine] & alive[:, mine, None]
        watch = watches[:, mine] & alive[:, mine, None]
        fired = memory[f"item.{team}.fired"] + jnp.where(watch, shots[:, None, :].astype(jnp.int32), 0)
        fired = jnp.where(watch & reloading[:, None, :], 0, fired)
        # The items in the order in which drops are taken in, for each bot.
        n = jnp.broadcast_to(drop["order"][:, None, :], of_bot)
        owner, first = drop["owner"][r, n], drop["first"][r, n]
        bot, player = jnp.arange(size)[None, :, None], mine[None, :, None]
        own = (player == owner) & drop["near"][r, owner]
        drops = fallen(
            tables,
            items,
            order=n,
            takes=drop["fresh"][r, n] & (visible[r, bot, first] | (own & alive[r, player])),
            where=pos[r, first],
            own=own,
            fired=fired[r, bot, owner],
            tick=tick,
            fill_prior=rules.fill_prior,
        )
        sights = sighted(tables, items, visible, tick=tick, fill_prior=rules.fill_prior)
        out = take_in(out, team=team, here=positions[:, mine], drops=drops, sights=sights)
        out[f"item.{team}.fired"] = fired
        out[f"pickup.{team}.spot_tick"] = seen_spots(
            memory[f"pickup.{team}.spot"], memory[f"pickup.{team}.spot_tick"], sights["takes"], pos
        )
    return out


def seen_spots(spot: Any, spot_tick: Any, visible: Any, pos: Any) -> Any:
    """`spot_tick` (R x L x `SPOTS`) without the spots that the bot sees an item near (`visible` R x L x C, the items
    at `pos`, R x C x 3)."""
    near = jnp.linalg.norm(pos[:, None, None] - spot[:, :, :, None], axis=-1) <= PICKUP_RANGE
    return jnp.where((near & visible[:, :, None]).any(axis=-1), NEVER, spot_tick)


@functools.partial(jax.jit, static_argnames=("team",))
def decide(memory: Mapping[str, Any], *, team: int) -> dict[str, Any]:
    """A decision of `team`: the slot order that the decision saw is kept for `hold`, then every slot still marked
    `not found` (the item was not seen again since the mark) is removed."""
    slots = _slots(memory, team)
    used = slots["index"] >= 0
    removed = ~used | slots["not_found"]
    order = jnp.argsort(removed, axis=-1, stable=True)
    kept: dict[str, Any] = {}
    for name, value in slots.items():
        tail = (1,) * (value.ndim - 3)
        free = jnp.where(removed.reshape(*removed.shape, *tail), _FREE_SLOT[name], value).astype(value.dtype)
        kept[f"item.{team}.{name}"] = jnp.take_along_axis(free, order.reshape(*order.shape, *tail), axis=2)
    return {
        **memory,
        **kept,
        f"item.{team}.decided_index": slots["index"],
        f"item.{team}.decided_gen": jnp.where(used, slots["gen"], -1),
        f"item.{team}.decided_kind": jnp.where(used, slots["kind"], -1),
    }


def ordered(memory: Mapping[str, Any], team: int, slot: Any) -> tuple[Any, Any, Any, Any]:
    """Of each bot of `team` (`slot` R x L), whether observation slot `slot` held an item when the last decision was
    made, and its world index, generation and kind (-1 for none). A pickup order keeps this handle, not the slot."""
    at = jnp.clip(slot, 0, SLOTS - 1)[..., None]
    index, gen, kind = (
        jnp.take_along_axis(memory[f"item.{team}.decided_{name}"], at, axis=-1)[..., 0]
        for name in ("index", "gen", "kind")
    )
    used = (slot >= 0) & (slot < SLOTS) & (index >= 0)
    return used, jnp.where(used, index, -1), jnp.where(used, gen, -1), jnp.where(used, kind, -1)


@functools.partial(jax.jit, static_argnames=("team",))
def hold(memory: Mapping[str, Any], *, team: int, slot: Any, has_pickup: Any, point: Any, tick: Any) -> dict[str, Any]:
    """Keep each bot's pickup order: the handle of the item in the slot it named, as the decision saw the slots, and the
    point level 0 goes to. A bot with no pickup holds none. A new order near a spot of an ended one is counted."""
    used, item, gen, kind = ordered(memory, team, slot)
    held = has_pickup & used
    point = point.astype(jnp.float32)
    key = f"pickup.{team}."
    new = held & ((memory[key + "counted_item"] != item) | (memory[key + "counted_gen"] != gen))
    spot, spot_tick = memory[key + "spot"], memory[key + "spot_tick"]
    live = tick - spot_tick <= REPEAT_TICKS
    near = live & (jnp.linalg.norm(point[:, :, None] - spot, axis=-1) <= PICKUP_RANGE)
    return {
        **memory,
        key + "has": held,
        key + "item": jnp.where(held, item, -1),
        key + "gen": jnp.where(held, gen, -1),
        key + "kind": jnp.where(held, kind, -1),
        key + "point": jnp.where(held[..., None], point, 0.0),
        key + "counted_item": jnp.where(new, item, memory[key + "counted_item"]),
        key + "counted_gen": jnp.where(new, gen, memory[key + "counted_gen"]),
        key + "orders": memory[key + "orders"] + new,
        key + "repeated": memory[key + "repeated"] + (new & near.any(axis=-1)),
    }


@functools.partial(jax.jit, static_argnames=("team",))
def report(memory: Mapping[str, Any], *, team: int, status: Any, tick: Any) -> dict[str, Any]:
    """Level 0's `pickup_status` (R x L, `mapgen.sim.level0order` PICKUP_*) for `team`'s bots: a `not found` marks the
    ordered item in the bot's memory (not one the bot no longer remembers, nor one whose world index now holds another
    item), so the next decision removes its slot unless the bot sees it again first; a `not found` or a `done` ends the
    bot's pickup order."""
    key = f"pickup.{team}."
    held = memory[key + "has"]
    failed = held & (status == PICKUP_NOT_FOUND)
    ended = failed | (held & (status == PICKUP_DONE))
    mine = (
        failed[..., None]
        & (memory[f"item.{team}.index"] == memory[key + "item"][..., None])
        & (memory[f"item.{team}.gen"] == memory[key + "gen"][..., None])
    )
    spot_tick = memory[key + "spot_tick"]
    at = jnp.argmin(spot_tick, axis=-1)[..., None]  # a free one, else the oldest
    oldest = jnp.take_along_axis(spot_tick, at, axis=-1)[..., 0]
    where = (jnp.arange(SPOTS) == at) & failed[..., None]
    return {
        **memory,
        f"item.{team}.not_found": memory[f"item.{team}.not_found"] | mine,
        key + "spot": jnp.where(where[..., None], memory[key + "point"][:, :, None], memory[key + "spot"]),
        key + "spot_tick": jnp.where(where, tick, spot_tick),
        key + "lost": memory[key + "lost"] + (failed & (tick - oldest <= REPEAT_TICKS)),
        key + "counted_item": jnp.where(ended, -1, memory[key + "counted_item"]),
        key + "counted_gen": jnp.where(ended, -1, memory[key + "counted_gen"]),
        key + "has": held & ~ended,
        key + "item": jnp.where(ended, -1, memory[key + "item"]),
        key + "gen": jnp.where(ended, -1, memory[key + "gen"]),
        key + "kind": jnp.where(ended, -1, memory[key + "kind"]),
        key + "point": jnp.where(ended[..., None], 0.0, memory[key + "point"]),
    }


@functools.partial(jax.jit, static_argnames=("team",))
def rows(memory: Mapping[str, Any], *, team: int, class_rows: Any, positions: Any, tick: Any) -> dict[str, Any]:
    """The observation fields (`FIELDS`) for the bots of `team` at `positions` (R x L x 3) at `tick`. An item is in
    sight when this tick's sight test saw it."""
    slots = _slots(memory, team)
    used = slots["index"] >= 0
    firearm = used & (slots["kind"] == FIREARM)
    grenade = used & (slots["kind"] != FIREARM)
    here = positions.astype(jnp.float32)[:, :, None]
    ago = (tick - slots["seen"]).astype(jnp.float32) * TICK
    f = jnp.float32
    return {
        "item_known": used.astype(f),
        "item_position": jnp.where(used[..., None], (slots["position"] - here) / POSITION_SCALE, 0.0),
        "item_seen_ago": jnp.where(used, jnp.maximum(ago, 0.0), 0.0),
        "item_in_sight": (used & (slots["seen"] >= tick)).astype(f),
        "item_kind": jnp.stack([firearm, grenade], axis=-1).astype(f),
        "item_class": jnp.where(firearm[..., None], class_rows[slots["gun"]], 0.0),
        "item_fill": jnp.where(firearm, slots["fill"], 0.0),
        "item_grenade_kind": (grenade[..., None] & (slots["nade"][..., None] == jnp.arange(len(GRENADE_KINDS)))).astype(
            f
        ),
        "item_count": jnp.where(grenade, slots["count"], 0).astype(f),
        "item_not_found": (used & slots["not_found"]).astype(f),
    }


__all__ = [
    "CLASS_WIDTH",
    "DROP_REACH",
    "FIELDS",
    "FILL_PRIOR",
    "GRENADE_KINDS",
    "ITEM_KINDS",
    "LAYOUT",
    "NEVER",
    "POSITION_SCALE",
    "REPEAT_SECONDS",
    "REUSE_DISTANCE",
    "SLOTS",
    "SPOTS",
    "Rules",
    "Tables",
    "catalogue",
    "decide",
    "fallen",
    "feed",
    "hold",
    "ordered",
    "report",
    "rows",
    "seen_spots",
    "sees_items",
    "setup",
    "sighted",
    "take_in",
]
