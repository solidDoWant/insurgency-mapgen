"""The kit draw on the device deals what the host's draw deals: legal kits, with the same shares of everything."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import kit_draw, kit_items, kit_sampler, kit_table, kit_values
from mapgen.sim.kit_draw import TEAMS, DrawnGun, DrawnKit, DrawSettings, Pool
from mapgen.sim.kit_items import Cart, Shop
from mapgen.sim.weapon_slots import MELEE_PLACE

if TYPE_CHECKING:
    from collections.abc import Sequence

KITS = 10000
# Standard errors of a difference between two shares. Of 400 shares of equal draws, one in 370 runs has one beyond it.
MOST = 4.5


def _kit(shop: Shop, cart: Cart) -> DrawnKit:
    """A finished cart as the host's kit."""
    team, template = shop.classes[int(cart.klass)]
    bought = [(shop.names[i], shop.kinds[i], int(c)) for i, c in enumerate(np.asarray(cart.counts)) if c]
    gun_rows = [name for name, kind in zip(shop.names, shop.kinds, strict=True) if kind == "gun"]
    order = {"primary": 0, "secondary": 1}
    guns = [
        DrawnGun(gun_rows[g], tuple(shop.upgrades[u] for u in np.flatnonzero(np.asarray(cart.upgrades)[place])))
        for place, g in enumerate(np.asarray(cart.guns))
        if g >= 0
    ]
    guns.sort(key=lambda g: order[shop.pool.slots["weapons"][g.weapon]["slot"]])
    kit = DrawnKit(
        template=template,
        team=team,
        guns=tuple(guns),
        explosives=tuple(sorted((n, c) for n, kind, c in bought if kind == "explosive")),
        gear=tuple(sorted(n for n, kind, _ in bought if kind == "gear")),
        class_tools=shop.pool.legal(team, template).tools,
    )
    return replace(kit, cost=kit_draw.kit_cost(shop.pool, kit))


def _told(pool: Pool, kits: list[DrawnKit], points: np.ndarray) -> Counter[str]:
    """How many kits have each thing: the items, how many of each sort, and what is left of the points."""
    out: Counter[str] = Counter()
    for kit, budget in zip(kits, points, strict=True):
        upgrades = [u for g in kit.guns for u in g.upgrades]
        things = {g.weapon for g in kit.guns} | set(kit.gear) | {f"{n} x{c}" for n, c in kit.explosives} | set(upgrades)
        # What goes together: the upgrades of a gun, the guns of a class, what a small or large budget buys.
        things |= {f"{kit.team} {kit.template} {len(kit.guns)} guns", f"{len(upgrades)} upgrades"}
        things |= {f"budget {budget // 10}: {(budget - kit.cost) // 4} left", f"gear {len(kit.gear)}"}
        things |= {f"{len(g.upgrades)} on gun {i}" for i, g in enumerate(kit.guns)}
        things.add(f"explosives {sum(c for _, c in kit.explosives)} of {len(kit.explosives)}")
        # The sums over the guns and over the classes: one gun alone has too few kits to tell a small difference.
        in_slot: Counter[str] = Counter(pool.slots["weapons"][g.weapon]["slot"] for g in kit.guns)
        things |= {f"{slot} guns {in_slot[slot]}" for slot in ("primary", "secondary")}
        things |= {f"{pool.slots['weapons'][g.weapon]['slot']} {pool.type_of(g.weapon)}" for g in kit.guns}
        things |= {"a launcher" for n, _ in kit.explosives if n in kit_draw.LAUNCHERS}
        out.update(things)
    return out


def _apart(one: Counter[str], other: Counter[str], n: int, m: int) -> dict[str, tuple[float, int, int]]:
    """The differences beyond `MOST` standard errors, of what at least 10 kits have."""
    found = {}
    for name in one | other:
        a, b = one[name], other[name]
        if a + b < 10:
            continue
        share = (a + b) / (n + m)
        error = np.sqrt(max(share * (1 - share), 1e-9) * (1 / n + 1 / m))
        z = (a / n - b / m) / error
        if abs(z) > MOST:
            found[name] = (round(float(z), 1), a, b)
    return found


@pytest.mark.parametrize("measured", [1.0, 0.0])
def test_the_kits_have_the_shares_of_the_hosts_draw(measured: float) -> None:
    settings = DrawSettings(measured_share=measured)
    shop = kit_sampler.live_shop()
    shares, sizes = kit_sampler.live(settings)
    rng = np.random.default_rng(5)
    low, high = settings.budgets[0]
    klass = rng.integers(len(shop.classes), size=KITS)
    points = rng.integers(low, high + 1, size=KITS)
    host = [
        kit_draw.draw_kit(shop.pool, *shop.classes[c], int(b), rng, measured=bool(measured))
        for c, b in zip(klass, points, strict=True)
    ]
    # Each class and budget more often on the device, so that most of the error is the host's.
    times = 4
    many = jax.jit(jax.vmap(lambda k, c, b: kit_sampler.draw(shop.items, shares, sizes, k, c, b)))
    all_points = np.tile(points, times)
    carts = many(
        jax.random.split(jax.random.key(7), KITS * times), jnp.asarray(np.tile(klass, times)), jnp.asarray(all_points)
    )
    carts = jax.device_get(carts)
    drawn = [_kit(shop, jax.tree.map(lambda x, i=i: x[i], carts)) for i in range(KITS * times)]
    for kit, budget in zip(drawn[:KITS], points, strict=True):
        assert kit_draw.problems(shop.pool, kit, int(budget)) == []
    apart = _apart(_told(shop.pool, host, points), _told(shop.pool, drawn, all_points), KITS, KITS * times)
    assert apart == {}


def _first_guns(pool: Pool, who: tuple[str, str], slot: str, points: int) -> dict[str, float]:
    """The share of each first gun of a slot in the host's measured draw, without drawing: its choices are answered one
    after the other, and their weights are multiplied."""
    cart = kit_draw._Cart(pool, who, points, np.random.default_rng(0), measured=True)
    options = [n for n in cart.legal.guns[slot] if cart.fits(n, 0) and pool.cost("weapon", n) <= points]
    # A second gun asks first whether there is one. That share is a number of its own in the draw, not compared here.
    vars(cart)["rng"] = SimpleNamespace(random=lambda: 0.0)
    asked: list[tuple[list[str], np.ndarray]] = []
    answers: list[int] = []

    def pick(names: Sequence[str], weights: np.ndarray) -> str:
        asked.append((list(names), weights / weights.sum()))
        return names[answers[len(asked) - 1]]

    vars(cart)["pick"] = pick
    if not options:
        return {kit_draw.NONE: 1.0}
    answers[:] = [0, 0]
    cart._gun(slot, 0, options)
    kinds, kind_shares = asked[0]
    out: dict[str, float] = {}
    for i, kind in enumerate(kinds):
        answers[:] = [i, 0]
        asked.clear()
        cart._gun(slot, 0, options)
        if kind == kit_draw.NONE:
            out[kind] = float(kind_shares[i])
        else:
            out |= {name: float(kind_shares[i] * share) for name, share in zip(*asked[1], strict=True)}
    return out


@pytest.mark.parametrize("slot", ["primary", "secondary"])
def test_the_first_gun_of_every_class_has_the_hosts_exact_shares(slot: str) -> None:
    """Every gun and gun type of every class against the shares of the host's own code, so all of the error is that of
    the device's many draws: whole kits are too few to tell the share of a rare type."""
    shop, draws, points = kit_sampler.live_shop(), 40000, 40
    pool = shop.pool
    which = ("primary", "secondary").index(slot)
    shares, _ = kit_sampler.live(DrawSettings(measured_share=1.0))
    shares = shares._replace(second=jnp.ones_like(shares.second))

    def gun(key: jax.Array, klass: jax.Array) -> jax.Array:
        cart = kit_items.start(shop.items, klass, points + shop.items.tool_cost[klass])
        bought = kit_sampler._arm(shop.items, shares, cart, which, 0, key, jnp.asarray(True)).counts - cart.counts
        return jnp.where(bought.any(), jnp.argmax(bought), -1)

    keys = jax.random.split(jax.random.key(11), draws)
    many = jax.jit(lambda klass: jax.lax.map(lambda key: gun(key, klass), keys, batch_size=2000))
    apart, compared = {}, 0
    for klass, who in enumerate(shop.classes):
        expected = _first_guns(pool, who, slot, points)
        assert sum(expected.values()) == pytest.approx(1.0)
        rows, counts = np.unique(np.asarray(many(jnp.asarray(klass))), return_counts=True)
        found = Counter({shop.names[r] if r >= 0 else kit_draw.NONE: int(n) for r, n in zip(rows, counts, strict=True)})
        assert set(found) <= {name for name, share in expected.items() if share > 0}, who
        kinds: dict[str, float] = {}
        of_kind: Counter[str] = Counter()
        for name, share in expected.items():
            kind = "none" if name == kit_draw.NONE else f"type {pool.type_of(name)}"
            kinds[kind] = kinds.get(kind, 0.0) + share
            of_kind[kind] += found[name]
        for name, share, count in [
            *((n, p, found[n]) for n, p in expected.items()),
            *((k, p, of_kind[k]) for k, p in kinds.items()),
        ]:
            compared += 0 < share < 1
            # Three draws more, for the shares that expect less than a few.
            error = MOST * np.sqrt(max(share * (1 - share), 0.0) / draws) + 3 / draws
            if abs(count / draws - share) > error:
                apart[f"{who} {name}"] = (count / draws, share)
    assert compared > len(shop.classes)
    assert apart == {}


@pytest.mark.parametrize("count", [6, 24])
def test_the_classes_and_budgets_have_the_shares_of_the_hosts_draw(count: int) -> None:
    shop = kit_sampler.live_shop()
    settings = DrawSettings(roster_share=0.3, budgets=((10, 13), (20, 27)))
    shares, _ = kit_sampler.live(settings)
    rounds = 3000
    rng = np.random.default_rng(3)
    keys = jax.random.split(jax.random.key(1), rounds)
    dealt = np.asarray(jax.vmap(lambda k: kit_sampler.classes(shares, k, count))(keys))

    def told(teams: list[list[tuple[str, str]]]) -> Counter[str]:
        out: Counter[str] = Counter()
        for team in teams:
            out.update(f"{who} x{times}" for who, times in Counter(team).items())
            out[f"{sum(t == TEAMS[0] for t, _ in team)} of the first list"] += 1
        return out

    host = told([kit_draw.draw_classes(shop.pool, count, rng, settings) for _ in range(rounds)])
    device = told([[shop.classes[c] for c in team] for team in dealt])
    assert _apart(host, device, rounds, rounds) == {}

    points = Counter(str(kit_draw.draw_budgets(rng, settings)) for _ in range(rounds))
    given = np.asarray(jax.vmap(lambda k: kit_sampler.budgets(shares, k))(keys))
    assert _apart(points, Counter(str((int(a), int(b))) for a, b in given), rounds, rounds) == {}


@pytest.mark.parametrize("most", [1, 15, 30, 45, 200, 250])
def test_the_budgets_below_and_above_the_supply_maximum_are_those_of_the_hosts_draw(most: int) -> None:
    shares, _ = kit_sampler.live()
    rounds, times = 6000, 4
    host = np.asarray([kit_draw.draw_budgets(np.random.default_rng(seed), None, most) for seed in range(rounds)])
    keys = jax.random.split(jax.random.key(4), rounds * times)
    device = np.asarray(jax.vmap(lambda k: kit_sampler.budgets(shares, k, jnp.asarray(most)))(keys))
    assert (device[:, 0] == device[:, 1]).all()

    def told(points: np.ndarray) -> Counter[str]:
        first = points[:, 0]
        out = Counter(f"{p} points" for p in first.tolist())
        out.update(f"tens {p // 10}" for p in first.tolist())
        out["below"] = int((first < most).sum())
        return out

    assert _apart(told(host), told(device), rounds, rounds * times) == {}
    assert set(device[:, 0]) <= set(range(kit_draw.BUDGET_RANGE[0], kit_draw.BUDGET_RANGE[1] + 1))


def test_a_plan_splits_its_rounds_at_the_supply_maximum() -> None:
    points = kit_sampler.plan(1, 400, (0, 1), supply_most=20).budgets
    low, high = points[points < 20], points[points >= 20]
    # Four standard errors of 400 rounds.
    assert abs((points[:, 0] < 20).mean() - kit_draw.SUPPLY_UNDER_SHARE) < 0.1
    assert low.min() < 5
    assert high.max() > 180


def _shares(t: kit_table.KitTable) -> Counter[str]:
    """What the lives of a table have, as shares."""
    out: Counter[str] = Counter()
    rows = t.lives.reshape(-1)
    points = np.repeat(t.budgets.reshape(-1), t.lives.shape[2])
    for k, budget in zip(rows.tolist(), points.tolist(), strict=True):
        guns = [t.names[g].weapon for g in t.kit_guns[k] if g >= 0]
        things = {g for g in guns if g != kit_values.NO_WEAPON} | {f"{len(guns)} guns", f"class {t.kit_class[k]}"}
        things |= {f"weighs {int(t.weights[k]) // 10}", f"armour {t.armour[k].tolist()}", f"budget {budget // 5}"}
        things |= {f"explosives {t.explosives[k].tolist()}", f"holds {t.capacity[k].tolist()}"}
        things |= {f"launcher {t.launchers[k]}", f"night {t.night_vision[k]}"}
        # Magazines and upgrades of the first gun, as the engagement plays them.
        first = t.guns[max(int(t.kit_guns[k, 0]), 0)]
        things |= {f"magazine {first.magazine}", f"spares {first.spares}", f"pellets {first.pellets}"}
        out.update(things)
    return Counter({name: count / len(rows) for name, count in out.items()})


def test_the_plan_of_a_batch_has_the_shares_of_the_hosts_plan() -> None:
    """The old plan against the new one, as the tables that a batch plays. The host's lives share kits, so the error is
    that between seeds."""
    seeds, sides = 14, (0,) * 6 + (1,) * 6
    for stock in ((), (1,)):
        host = [_shares(kit_table.plan(Pool.live(), s, 4, sides, stock_sides=stock)) for s in range(seeds)]
        device = [_shares(kit_sampler.plan(s, 4, sides, stock_sides=stock)) for s in range(4 * seeds)]
        apart = {}
        for name in set().union(*host, *device):
            a, b = (np.asarray([shares[name] for shares in plans]) for plans in (host, device))
            if np.count_nonzero(a) + np.count_nonzero(b) < 10:
                continue
            error = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            if abs(a.mean() - b.mean()) > 5 * max(error, 0.002):
                apart[name] = (a.mean(), b.mean(), error)
        assert apart == {}


def test_a_plan_deals_every_life_a_kit_of_its_own_and_every_seed_others() -> None:
    sides = (0, 0, 1, 1)
    one, again, other = (kit_sampler.plan(s, 2, sides, budget=12) for s in (1, 1, 2))
    assert len({*one.lives.reshape(-1).tolist()}) == one.lives.size
    np.testing.assert_array_equal(one.kit_guns, again.kit_guns)
    assert (one.kit_guns != other.kit_guns).any()
    assert (one.budgets == 12).all()
    # The same objects for every seed, so what is worked out from the guns is worked out once.
    assert one.names is other.names
    assert one.bullets is other.bullets
    print("CATALOGUE", len(one.guns), "guns,", len(one.kit_guns), "kits")


def test_the_stats_of_the_catalogues_guns_are_those_of_each_gun() -> None:
    kits = kit_sampler.plan(1, 2, (0, 1))
    stats = kit_table.gun_stats(kits)
    assert kit_table.gun_stats(kit_sampler.plan(2, 2, (0, 1))) is stats
    held = kits.kit_guns[:, MELEE_PLACE]
    knives = sorted({*held[held >= 0].tolist()})
    rows = [0, len(kits.names) - 1, *knives, *np.random.default_rng(0).integers(len(kits.names), size=300).tolist()]
    np.testing.assert_array_equal(stats[rows], np.stack([kit_table._stats_of(kits.names[i]) for i in rows]))
    assert stats[knives].any(axis=1).all()
