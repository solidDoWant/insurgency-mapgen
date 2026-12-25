"""The kit draw of `mapgen.sim.kit_draw` on the device: the same rules and shares, as arrays and a random key.

`draw` gives a finished `mapgen.sim.kit_items.Cart`, which `mapgen.sim.kit_device.kit_of` turns into what a bot wears.
Every step below names the step of the host's draw that it plays. An option is a row of the shop, which has every
explosive that the theater sells, and a share that nobody measured is NaN here."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.build.theater import WEAPON_SLOTS
from mapgen.sim import kit_device, kit_draw, kit_items, kit_table, weapon_slots
from mapgen.sim.kit_draw import DrawSettings, Pool
from mapgen.sim.kit_items import Cart, Items, Shop
from mapgen.sim.kit_table import KitTable

# Apart from the keys that the rounds of the same seed play with.
_KIT_STREAM: Final = 0x2055
_USUAL: Final = DrawSettings()
_EXPLOSIVE: Final = WEAPON_SLOTS.index("explosive")


class Shares(NamedTuple):
    """What the draw reads beside the shop. N items, C shop classes, T gun types, U upgrades, V upgrade slots. Every
    table of shares has "none" in front where none can be drawn, and a sum of all shares of the theater's document."""

    guns: Any  # 2 x N: the primary and the secondary guns
    low: Any  # N: the first and the last place that a gun fits
    high: Any  # N
    gear: Any  # 3 x N: accessory, armour, vest
    armour: Any  # N
    usual: Any  # C x N: the gear of the class's buy order
    type_of: Any  # N: the type of a gun
    primary_type: Any  # C x T + 1, none first
    primary_sum: Any  # C
    secondary_type: Any  # C x T
    secondary_sum: Any  # C
    gun: Any  # 2 x N: the share within the type
    second: Any  # 2: the chance of a secondary gun, and of one at a later place
    thrown: Any  # N: launchers and grenades
    launcher: Any  # N + 1, none first
    kinds: Any  # K: how many kinds of grenades a kit wants, by share
    kinds_wanted: Any  # K
    grenade: Any  # C x N
    counts: Any  # N x M: the usual counts of a grenade, repeated by how often they were seen
    counts_seen: Any  # N
    upgrade_slot: Any  # U
    upgrade: Any  # U
    upgrade_none: Any  # V
    upgrade_sum: Any  # V
    upgrade_named: Any  # V: whether the slot has shares
    seats: Any  # 2 x C: the squad slots of each team's classes
    budgets: Any  # 2 x 2
    measured: Any
    roster: Any


class Sizes(NamedTuple):
    """The lengths of the draw's loops: static."""

    places: tuple[int, int]  # of the primary and of the secondary slot
    explosives: int
    kinds: int
    count: int
    upgrade_slots: int


def tables(shop: Shop, settings: DrawSettings) -> tuple[Shares, Sizes]:
    pool, n = shop.pool, len(shop.names)
    row = {name: i for i, name in enumerate(shop.names)}
    legal = [pool.legal(*c) for c in shop.classes]
    sold = {name for rules in legal for name in (*rules.launchers, *rules.grenades)}
    if missing := sorted(sold - set(shop.names)):
        raise kit_draw.KitDrawError(f"the shop of the draw does not sell {missing}")
    shares = pool.shares

    def by_class(table: str) -> list[Mapping[str, float]]:
        return [shares[table].get(t, shares[table][kit_draw._ALL]) for _, t in shop.classes]

    def of_items(values: Mapping[str, float], other: float) -> np.ndarray[Any, Any]:
        out = np.full(n, other)
        for name, value in values.items():
            if name in row:
                out[row[name]] = value
        return out

    def has(names: set[str]) -> np.ndarray[Any, Any]:
        return np.asarray([name in names for name in shop.names])

    in_slot = [{g for rules in legal for g in rules.guns[slot]} for slot in ("primary", "secondary")]
    guns = sorted(in_slot[0] | in_slot[1])
    types = sorted({pool.type_of(g) for g in guns})
    type_of = np.zeros(n, np.int32)
    low, high = np.zeros(n, np.int32), np.full(n, kit_items.PLACES, np.int32)
    for g in guns:
        type_of[row[g]] = types.index(pool.type_of(g))
        cell = pool.slots["weapons"][g]
        low[row[g]] = max(int(cell["min_position"]), 0)
        if int(cell["max_position"]) >= 0:
            high[row[g]] = int(cell["max_position"])
    primary = by_class("primary_type")
    secondary = [shares["secondary_type"][kit_draw._ALL] | kinds for kinds in by_class("secondary_type")]

    def typed(rows: Sequence[Mapping[str, float]], names: Sequence[str]) -> np.ndarray[Any, Any]:
        return np.asarray([[kinds.get(t, np.nan) for t in names] for kinds in rows], float)

    withheld = shares["primary_weapon_withheld"]
    first = dict(shares["primary_weapon"]) | dict.fromkeys(
        withheld["weapons"], withheld["share"] / len(withheld["weapons"])
    )
    each = shares["secondary_weapon_withheld"]["share"] / shares["secondary_weapon_withheld"]["cells"]
    body = (kit_draw._ACCESSORY, kit_draw._ARMOUR, weapon_slots.VEST_SLOT)
    orders = [{e["value"] for e in pool.classes["classes"][t]["buy_order"]} for _, t in shop.classes]
    named = shares["launcher"]
    kinds = sorted(shares["explosive_kinds"])
    grenades = [
        of_items({g: s for g, s in cell.items() if g in rules.grenades}, 0.0)
        for rules, cell in zip(legal, by_class("explosive"), strict=True)
    ]
    counts = [list(shares["explosive_count"].get(name, [1])) or [1] for name in shop.names]
    most = max(map(len, counts))
    slots = sorted({pool.stats["upgrades"][u]["upgrade_slot"] for u in shop.upgrades})
    of_slot = [shares["upgrades"].get(s) for s in slots]
    slot_of = [slots.index(pool.stats["upgrades"][u]["upgrade_slot"]) for u in shop.upgrades]
    seats = np.asarray(shop.items.seats)
    out = Shares(
        guns=np.stack([has(names) for names in in_slot]),
        low=low,
        high=high,
        gear=np.stack([has({g for rules in legal for g in rules.gear.get(slot, ())}) for slot in body]),
        armour=np.asarray([shares["armour"]["heavy" if "heavy" in name else "light"] for name in shop.names], float),
        usual=np.asarray([[f"gear:{name}" in order for name in shop.names] for order in orders]),
        type_of=type_of,
        primary_type=typed(primary, [kit_draw.NONE, *types]),
        primary_sum=np.asarray([sum(kinds_.values()) for kinds_ in primary], float),
        secondary_type=typed(secondary, types),
        secondary_sum=np.asarray([sum(kinds_.values()) for kinds_ in secondary], float),
        gun=np.stack([of_items(first, 0.0), of_items(shares["secondary_weapon"], each)]),
        second=np.asarray([1 - shares["no_secondary"] / 100, shares["second_secondary"] / 100]),
        thrown=has(sold),
        launcher=np.concatenate([[100 - sum(named.values())], of_items(named, 0.0)]),
        kinds=np.asarray([shares["explosive_kinds"][k] for k in kinds], float),
        kinds_wanted=np.asarray([int(k) for k in kinds], np.int32),
        grenade=np.stack(grenades),
        counts=np.asarray([c + [1] * (most - len(c)) for c in counts], np.int32),
        counts_seen=np.asarray([len(c) for c in counts], np.int32),
        upgrade_slot=np.asarray(slot_of, np.int32),
        upgrade=np.asarray(
            [(of_slot[v] or {}).get(u, np.nan) for u, v in zip(shop.upgrades, slot_of, strict=True)], float
        ),
        upgrade_none=np.asarray([(s or {}).get(kit_draw.NONE, np.nan) for s in of_slot], float),
        upgrade_sum=np.asarray([sum((s or {}).values()) for s in of_slot], float),
        upgrade_named=np.asarray([s is not None for s in of_slot]),
        seats=np.stack([seats * [t == team for t, _ in shop.classes] for team in kit_draw.TEAMS]),
        budgets=np.asarray(settings.budgets, np.int32),
        measured=settings.measured_share,
        roster=settings.roster_share,
    )

    def device(x: Any) -> Any:
        x = np.asarray(x)
        return jnp.asarray(x, jnp.float32 if x.dtype == np.float64 else x.dtype)

    sizes = Sizes(
        places=(kit_device._most_places(shop, "primary"), kit_device._most_places(shop, "secondary")),
        explosives=kit_device._most_places(shop, "explosive"),
        kinds=max(int(k) for k in kinds),
        count=max(max(c) for c in counts),
        upgrade_slots=len(slots),
    )
    return jax.tree.map(device, out), sizes


# --- choices ----------------------------------------------------------------------------------------------


def _pick(key: Any, weights: Any) -> Any:
    """One option by weight; the first one when all weights are 0."""
    return jax.random.categorical(key, jnp.where(weights > 0, jnp.log(jnp.maximum(weights, 1e-30)), -jnp.inf))


def _weights(there: Any, shares: Any, total: Any) -> Any:
    """`kit_draw._weights` of the options that are `there`: those without a share divide the rest of 100."""
    missing = there & jnp.isnan(shares)
    rest = jnp.maximum(100.0 - total, 0.0) / jnp.maximum(missing.sum(), 1)
    return _or_even(there, jnp.where(missing, rest, jnp.nan_to_num(shares)))


def _or_even(there: Any, weights: Any) -> Any:
    out = jnp.where(there, weights, 0.0)
    return jnp.where(out.sum() > 0, out, there.astype(out.dtype))


def _with_none(there: Any) -> Any:
    return jnp.concatenate([jnp.ones(1, bool), there])


def _buy(items: Items, cart: Cart, item: Any, yes: Any) -> Cart:
    """The cart with one more of a fixed item."""
    gun = jnp.where(yes, items.gun[item], -1)
    place = jnp.where(gun >= 0, (cart.guns >= 0).sum(), cart.guns.shape[0])
    return cart._replace(counts=cart.counts.at[item].add(yes), guns=cart.guns.at[place].set(gun, mode="drop"))


# --- the steps of a kit -------------------------------------------------------------------------------------


def _wear(items: Items, s: Shares, cart: Cart, slot: int, key: Any, measured: Any) -> Cart:  # noqa: PLR0917
    """`_Cart.wear`."""
    there = s.gear[slot] & items.legal[cart.klass] & (items.cost <= kit_items.points_left(items, cart))
    drawn = _pick(key, _with_none(there).astype(jnp.float32)) - 1
    if (kit_draw._ACCESSORY, kit_draw._ARMOUR, weapon_slots.VEST_SLOT)[slot] == kit_draw._ARMOUR:
        usual = jnp.where(there.any(), _pick(key, _or_even(there, s.armour)), -1)
    else:
        bought = there & s.usual[cart.klass]
        usual = jnp.where(bought.any(), jnp.argmax(bought), -1)
    choice = jnp.where(measured, usual, drawn)
    return _buy(items, cart, jnp.maximum(choice, 0), choice >= 0)


def _arm(  # noqa: PLR0917
    items: Items, s: Shares, cart: Cart, which: int, position: int, key: Any, measured: Any
) -> Cart:
    """One place of `_Cart.arm`; `which`: 0 for the primary guns, 1 for the secondary ones."""
    slot = WEAPON_SLOTS.index(("primary", "secondary")[which])
    there = s.guns[which] & items.legal[cart.klass] & (cart.counts == 0) & (s.low <= position) & (position <= s.high)
    there &= items.cost <= kit_items.points_left(items, cart)
    there &= position < kit_items.capacity(items, cart)[slot]
    keys = jax.random.split(key, 3)
    drawn = _pick(keys[0], _with_none(there).astype(jnp.float32)) - 1
    types = jnp.zeros(s.secondary_type.shape[1], bool).at[s.type_of].max(there)
    if which == 0:
        # No measured kit has a second primary gun.
        weights = _weights(_with_none(types), s.primary_type[cart.klass], s.primary_sum[cart.klass])
        kind = _pick(keys[1], weights) - 1 if position == 0 else jnp.asarray(-1)
    else:
        kind = _pick(keys[1], _weights(types, s.secondary_type[cart.klass], s.secondary_sum[cart.klass]))
        kind = jnp.where(jax.random.uniform(keys[0]) < s.second[min(position, 1)], kind, -1)
    of_kind = there & (s.type_of == kind)
    usual = jnp.where(of_kind.any(), _pick(keys[2], _or_even(of_kind, s.gun[which])), -1)
    choice = jnp.where(measured, usual, drawn)
    return _buy(items, cart, jnp.maximum(choice, 0), there.any() & (choice >= 0))


def _place(items: Items, cart: Cart, item: Any, yes: Any) -> tuple[Cart, Any]:
    """`_Cart._place`. Returns also whether the explosive was bought."""
    after, within = kit_items._room(items, cart, kit_items.capacity(items, cart))
    start, inside = items.from_place[item, _EXPLOSIVE], items.inside[item, _EXPLOSIVE]
    fits = (after[_EXPLOSIVE] >= start).all() & (within[_EXPLOSIVE] >= inside).all()
    pays = items.cost[item] <= kit_items.points_left(items, cart)
    yes = yes & fits & pays & (cart.counts[item] < items.most[item])
    return _buy(items, cart, item, yes), yes


def _any_throwables(items: Items, s: Shares, size: Sizes, cart: Cart, key: Any) -> Cart:
    """`_Cart.throwables` of a kit without measured shares."""
    there = _with_none(s.thrown & items.legal[cart.klass]).astype(jnp.float32)
    places = kit_items.capacity(items, cart)[_EXPLOSIVE]

    def one(cart: Cart, x: Any) -> tuple[Cart, None]:
        i, k = x
        choice = _pick(k, there) - 1
        return _place(items, cart, jnp.maximum(choice, 0), (choice >= 0) & (i < places))[0], None

    return jax.lax.scan(one, cart, (jnp.arange(size.explosives), jax.random.split(key, size.explosives)))[0]


def _usual_throwables(items: Items, s: Shares, size: Sizes, cart: Cart, key: Any) -> Cart:
    """`_Cart.throwables` of a measured kit: one of each kind first, then the usual count of each."""
    first, second, *each = jax.random.split(key, 2 + 2 * size.kinds)
    launcher = _pick(first, _with_none(items.legal[cart.klass]) * s.launcher) - 1
    cart, _ = _place(items, cart, jnp.maximum(launcher, 0), launcher >= 0)
    wanted = s.kinds_wanted[_pick(second, s.kinds)]
    shares = s.grenade[cart.klass]
    chosen = []
    for i in range(size.kinds):
        # Once every option is drawn, none is left.
        choice, some = _pick(each[i], shares), shares.sum() > 0
        cart, bought = _place(items, cart, choice, some & (i < wanted))
        shares = shares.at[choice].set(0.0)
        chosen.append((choice, bought))
    for i, (choice, bought) in enumerate(chosen):
        seen = jax.random.randint(each[size.kinds + i], (), 0, s.counts_seen[choice])
        for count in range(1, size.count):
            cart, _ = _place(items, cart, choice, bought & (count < s.counts[choice, seen]))
    return cart


def _upgrade(items: Items, s: Shares, size: Sizes, cart: Cart, key: Any, measured: Any) -> Cart:  # noqa: PLR0917
    """`_Cart.upgrade`: the upgrade slots of every gun in a drawn order. What clashes with an upgrade of the gun is
    drawn and not bought."""
    count = cart.guns.shape[0]
    order, picks = jax.random.split(key)
    orders = jax.vmap(lambda k: jax.random.permutation(k, size.upgrade_slots))(jax.random.split(order, count))
    guns = jnp.repeat(jnp.arange(count), size.upgrade_slots)

    def one(cart: Cart, x: Any) -> tuple[Cart, None]:
        place, slot, k = x
        gun = cart.guns[place]
        there = (gun >= 0) & items.upgrade_fits[jnp.maximum(gun, 0)] & items.upgrade_legal[cart.klass]
        there &= (s.upgrade_slot == slot) & (items.upgrade_cost <= kit_items.points_left(items, cart))
        # A kit has one launcher under a gun at most.
        there &= ~(items.upgrade_launcher & (cart.upgrades & items.upgrade_launcher).any())
        options = _with_none(there)
        usual = _weights(options, jnp.concatenate([s.upgrade_none[slot][None], s.upgrade]), s.upgrade_sum[slot])
        even = options.astype(jnp.float32)
        choice = _pick(k, jnp.where(measured & s.upgrade_named[slot], usual, even)) - 1
        clash = (cart.upgrades[place] & items.upgrade_clash[choice]).any()
        bought = (choice >= 0) & ~clash
        at = jnp.where(bought, choice, cart.upgrades.shape[1])
        return cart._replace(upgrades=cart.upgrades.at[place, at].set(True, mode="drop")), None

    return jax.lax.scan(one, cart, (guns, orders.reshape(-1), jax.random.split(picks, guns.shape[0])))[0]


def draw(items: Items, s: Shares, size: Sizes, key: Any, klass: Any, budget: Any) -> Cart:  # noqa: PLR0917
    """One kit of a class for `budget` supply points, as `kit_draw.draw_kit` draws it."""
    keys = jax.random.split(key, 7)
    measured = jax.random.uniform(keys[0]) < s.measured
    # The host's draw pays for no tool.
    cart = kit_items.start(items, klass, budget + items.tool_cost[klass])
    cart = _wear(items, s, cart, 0, keys[1], measured)
    cart = _wear(items, s, cart, 1, keys[2], measured)
    at = 0
    for which, places in enumerate(size.places):
        for position in range(places):
            cart = _arm(items, s, cart, which, position, jax.random.fold_in(keys[3], at), measured)
            at += 1
    cart = _wear(items, s, cart, 2, keys[4], measured)
    usual, other = _usual_throwables(items, s, size, cart, keys[5]), _any_throwables(items, s, size, cart, keys[5])
    cart = jax.tree.map(lambda a, b: jnp.where(measured, a, b), usual, other)
    cart = _upgrade(items, s, size, cart, keys[6], measured)
    return cart._replace(filling=jnp.asarray(True), finished=jnp.asarray(True))


# --- a round ------------------------------------------------------------------------------------------------


def classes(s: Shares, key: Any, count: int) -> Any:
    """The shop classes of `count` players of one side, as `kit_draw.draw_classes` deals the squad slots."""

    def one(free: Any, k: Any) -> tuple[Any, Any]:
        first, second = jax.random.split(k)
        roster = jnp.where(jax.random.uniform(first) < s.roster, 0, 1)
        roster = jnp.where(free[roster].sum() > 0, roster, 1 - roster)
        klass = _pick(second, free[roster].astype(jnp.float32))
        return free.at[roster, klass].add(-1), klass

    return jax.lax.scan(one, s.seats, jax.random.split(key, count))[1]


def budgets(s: Shares, key: Any, most: Any = -1) -> Any:
    """The supply points of one round for each side (`kit_draw.draw_budgets`). `most` below 0: no maximum is known."""
    low, high = s.budgets[:, 0], s.budgets[:, 1]
    first, second = jax.random.split(key)
    under = jax.random.uniform(first) < kit_draw.SUPPLY_UNDER_SHARE
    below = low, jnp.maximum(low, jnp.minimum(high, most - 1))
    above = jnp.minimum(high, jnp.maximum(low, most)), high
    known = jnp.asarray(most) >= 0
    first_point = jnp.where(known, jnp.where(under, below[0], above[0]), low)
    last_point = jnp.where(known, jnp.where(under, below[1], above[1]), high)
    count = last_point - first_point + 1
    return first_point + jnp.minimum((jax.random.uniform(second) * count).astype(jnp.int32), count - 1)


def live_shop() -> Shop:
    """The shop with every explosive: the draw deals also those that a stage doesn't play, as the host's does."""
    return kit_items.live()


@functools.lru_cache(maxsize=8)
def live(settings: DrawSettings = _USUAL) -> tuple[Shares, Sizes]:
    return tables(live_shop(), settings)


# --- the kits of a batch ------------------------------------------------------------------------------------


@functools.cache
def _stock() -> tuple[kit_device.DeviceCatalogue, np.ndarray[Any, Any]]:
    """The gun catalogue with the kits of the server's bots as its only kits, and the share of each."""
    pool = Pool.live()
    names = kit_draw.stock_classes(pool)
    kits = [kit_draw.stock_kit(pool, name) for name in names]
    none = np.zeros((0, 0), np.int32)
    table = kit_table.table(pool, kits, none[..., None], none)
    share = np.asarray([pool.shares["stock_bots"][name]["share"] for name in names], np.float32)
    return kit_device.build(live_shop(), table), share


@functools.partial(jax.jit, static_argnames=("size", "sides", "stock_sides", "shape"))
def _drawn(  # noqa: PLR0917
    items: Items,
    s: Shares,
    size: Sizes,
    worn: kit_device.KitTables,
    stock: Any,
    seed: Any,
    budget: Any,
    most: Any,
    sides: tuple[int, ...],
    stock_sides: tuple[int, ...],
    shape: tuple[int, int],
) -> tuple[Any, Any, Any, Any]:
    """What every life of `shape` (rounds, lives) wears, the shop class of each bot, the server's kit of each bot and
    the budgets of the rounds. `budget` is below 0 for a drawn one, `most` as in `budgets`."""
    rounds, lives = shape

    def one_round(key: Any) -> tuple[Any, Any, Any, Any]:
        first, *of_side = jax.random.split(key, 3)
        points = jnp.where(budget < 0, budgets(s, first, most), budget)
        klass, server = jnp.zeros(len(sides), jnp.int32), jnp.zeros(len(sides), jnp.int32)
        for side in (0, 1):
            at = np.asarray([i for i, x in enumerate(sides) if x == side], np.int32)
            if not len(at):
                continue
            of_class, _ = jax.random.split(of_side[side])
            if side in stock_sides:
                server = server.at[at].set(jax.random.categorical(of_class, jnp.log(stock), shape=(len(at),)))
            else:
                klass = klass.at[at].set(classes(s, of_class, len(at)))
        mine = points[jnp.asarray(sides)]
        of_bot = jax.vmap(lambda k: jax.random.split(k, lives))(
            jax.vmap(lambda i: jax.random.fold_in(jax.random.fold_in(first, 1), i))(jnp.arange(len(sides)))
        )
        kit = lambda k, c, b: kit_device.kit_of(worn, draw(items, s, size, k, c, b))  # noqa: E731
        out = jax.vmap(jax.vmap(kit, (0, None, None)))(of_bot, klass, mine)
        return out, klass, server, mine

    key = jax.random.fold_in(jax.random.key(seed), _KIT_STREAM)
    return jax.vmap(one_round)(jax.random.split(key, rounds))  # type: ignore[no-any-return]


def plan(
    seed: int,
    rounds: int,
    sides: Sequence[int],
    *,
    settings: DrawSettings | None = None,
    budget: int | None = None,
    stock_sides: Sequence[int] = (),
    lives: int = kit_table.LIVES,
    supply_most: int | None = None,
) -> KitTable:
    """`kit_table.plan` in one call on the device: the kits of every life, over the fixed gun catalogue. The host's plan
    draws `kit_table.CELL_KITS` kits for a class and budget and deals the lives from them; here every life has a draw of
    its own, so each kit has the same chance and fewer lives share one. The rows of the table are the lives in order and
    then the kits of the server's bots. `supply_most` is `most` of `kit_draw.draw_budgets`."""
    catalogue, share = _stock()
    shares, sizes = live(settings or _USUAL)
    worn, _, server, points = jax.device_get(
        _drawn(
            live_shop().items,
            shares,
            sizes,
            catalogue.tables,
            jnp.asarray(share),
            jnp.asarray(seed, jnp.int32),
            jnp.asarray(-1 if budget is None else budget, jnp.int32),
            jnp.asarray(-1 if supply_most is None else supply_most, jnp.int32),
            tuple(sides),
            tuple(stock_sides),
            (rounds, lives),
        )
    )
    t, bots = catalogue.table, len(sides)
    count = rounds * bots * lives
    rows = np.arange(count, dtype=np.int32).reshape(rounds, bots, lives)
    at_stock = np.isin(np.asarray(sides), stock_sides)
    rows[:, at_stock] = (count + server[:, at_stock])[..., None]
    points = np.where(at_stock, 0, points).astype(np.int32)

    def field(drawn: Any, of_server: Any) -> np.ndarray[Any, Any]:
        of_server = np.asarray(of_server)
        return np.concatenate([np.asarray(drawn).reshape(count, *of_server.shape[1:]), of_server]).astype(
            of_server.dtype
        )

    return replace(
        t,
        kits=(),
        kit_guns=field(worn.guns, t.kit_guns),
        explosives=field(worn.explosives, t.explosives),
        launchers=field(worn.launcher, t.launchers),
        under=field(worn.under, t.under),
        items=field(worn.items, t.items),
        armour=field(worn.armour, t.armour),
        weights=field(worn.weight, t.weights),
        night_vision=field(worn.night_vision, t.night_vision),
        kit_class=field(worn.klass, t.kit_class),
        capacity=field(worn.capacity, t.capacity),
        lives=rows,
        budgets=points,
    )


__all__ = ["Pool", "Shares", "Sizes", "budgets", "classes", "draw", "live", "live_shop", "plan", "tables"]
