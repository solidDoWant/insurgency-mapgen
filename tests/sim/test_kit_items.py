"""The rules of buying a kit as arrays give the choices of the rules on the host, and the kit head follows them."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import kit_draw, kit_head, kit_items, level2kits, thrown
from mapgen.sim.kit_items import DONE, Shop
from mapgen.sim.weapon_slots import MAX_GUNS

ROUNDS, PLAYERS = 2, 6
WIDTH = 16


@pytest.fixture(scope="module")
def shop() -> Shop:
    return kit_items.live()


def _name(shop: Shop, choice: int) -> tuple[str, str, int]:
    """A choice as `kit_head.Item` names it."""
    if choice < len(shop.names):
        return shop.kinds[choice], shop.names[choice], -1
    place, upgrade = divmod(choice - len(shop.names), len(shop.upgrades))
    return "upgrade", shop.upgrades[upgrade], place


@pytest.mark.parametrize("budget", [2, 7, 35, 120])
def test_every_step_of_a_kit_has_the_choices_that_the_rules_on_the_host_give(shop: Shop, budget: int) -> None:
    mask, take = jax.jit(kit_items.mask), jax.jit(kit_items.take)
    rng = np.random.default_rng(budget)
    # The classes of both teams in turn, so that all four budgets together play every class.
    for klass in range(budget % 4, len(shop.classes), 4):
        host = kit_head.start(shop.pool, *shop.classes[klass], budget)
        cart, choices = kit_items.start(shop.items, klass, budget), list[int]()
        while not host.finished:
            theirs = {
                (item.kind, item.name, item.gun): i
                for i, (item, legal) in enumerate(zip(host.items, host.input().mask, strict=False))
                if legal
            }
            theirs = {("done", "done", -1) if i == kit_head.DONE else k: i for k, i in theirs.items()}
            mine = {_name(shop, int(i)): int(i) for i in np.flatnonzero(np.asarray(mask(shop.items, cart)))}
            assert mine.keys() == theirs.keys()
            # "Done" now and then, so that short kits and kits without slings come up as well.
            pick = ("done", "done", -1) if rng.random() < 0.1 else sorted(mine)[int(rng.integers(len(mine)))]
            host, cart = host.take(theirs[pick]), take(shop.items, cart, mine[pick])
            choices.append(mine[pick])
        assert bool(cart.finished)
        assert not np.asarray(mask(shop.items, cart)).any()
        assert len(choices) <= kit_items.MAX_CHOICES
        assert shop.kit(klass, choices) == host.kit()


def test_a_shop_sells_no_explosive_that_the_stage_does_not_play() -> None:
    small = kit_items.build(kit_draw.Pool.live(), ("smoke",))
    sold = {n for n, kind in zip(small.names, small.kinds, strict=True) if kind == "explosive"}
    assert sold
    assert {thrown.kinds()[n] for n in sold} == {"smoke"}


@pytest.fixture(scope="module")
def asked(shop: Shop) -> tuple[Any, Any, dict[str, Any], level2kits.Chosen]:
    net = level2kits.KitNet(WIDTH)
    params = {"params": level2kits.initial(net, shop.items, jax.random.key(1), kit_stats=False)}
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.normal(size=(ROUNDS, PLAYERS, level2kits.seen_width(kit_stats=False))), jnp.float32)
    budget = jnp.asarray(np.repeat([[3], [60]], PLAYERS, axis=1), jnp.int32)
    # Only as many Security places as bots that ask, so that the last bot has one class left.
    seats = np.asarray(shop.items.seats) * np.asarray([team == "security" for team, _ in shop.classes])
    free = np.zeros((ROUNDS, len(seats)), np.int32)
    free[:, np.flatnonzero(seats)[:3]] = 2
    ask = jnp.ones((ROUNDS, PLAYERS), bool)
    out = level2kits.choose(net, params, shop.items, x, budget, ask, free, jax.random.key(2), True)
    return net, params, {"seen": x, "budget": budget, "seats": free}, out


def test_the_head_picks_legal_kits_within_the_points_and_the_free_squad_slots(shop: Shop, asked: Any) -> None:
    _, _, given, out = asked
    for r in range(ROUNDS):
        taken = np.bincount(np.asarray(out.klass[r]), minlength=len(shop.classes))
        assert (taken == given["seats"][r]).all()
        for p in range(PLAYERS):
            kit = shop.kit(int(out.klass[r, p]), np.asarray(out.choices[r, p]).tolist())
            assert kit_draw.problems(shop.pool, kit, int(given["budget"][r, p])) == []


def test_the_update_sees_the_probabilities_of_the_rollout_and_every_weight_learns(shop: Shop, asked: Any) -> None:
    net, params, given, out = asked

    def flat(value: Any) -> Any:
        return np.asarray(value).reshape(ROUNDS * PLAYERS, *np.shape(value)[2:])

    names = ("klass", "choices", "free", "logp")
    rows = {**{k: flat(given[k]) for k in ("seen", "budget")}, **{k: flat(getattr(out, k)) for k in names}}
    logp, _, value = level2kits.evaluate(net, params, shop.items, rows)
    np.testing.assert_allclose(logp, rows["logp"], rtol=1e-5)
    np.testing.assert_allclose(value, flat(out.value), rtol=1e-5)
    rng = np.random.default_rng(3)
    rows["advantage"] = rng.normal(size=len(logp)).astype(np.float32)
    rows["target"] = rng.normal(size=len(logp)).astype(np.float32)
    rows["weight"] = np.ones(len(logp), np.float32)
    batch = level2kits.training_batch([rows, rows])
    assert float(batch["weight"].sum()) == len(batch["logp"]) == 2 * len(logp)

    def objective(p: Any) -> Any:
        return level2kits.loss(net, p, shop.items, batch, 0.2, 0.5, 0.01)[0]

    grads = jax.grad(objective)(params)
    assert all(np.isfinite(g).all() and np.abs(g).max() > 0 for g in jax.tree.leaves(grads))


def test_a_decision_is_worth_the_rewards_until_the_next_one_and_then_that_one() -> None:
    gamma = 0.5
    rewards = np.asarray([1.0, 2.0, 4.0, 8.0]).reshape(4, 1, 1)
    asked = np.asarray([True, False, True, False]).reshape(4, 1, 1)
    value = np.asarray([10.0, 0.0, 20.0, 0.0]).reshape(4, 1, 1)
    last = np.full((1, 1), 100.0)
    # The second decision: 4 + 8/2 + 100/4 = 33. The first: 1 + 2/2 + 20/4 = 7.
    one, target = level2kits.returns(rewards, asked, value, last, gamma, 0.0)
    assert one[:, 0, 0].tolist() == [7.0 - 10.0, 0.0, 33.0 - 20.0, 0.0]
    assert target[:, 0, 0].tolist() == [7.0, 0.0, 33.0, 0.0]
    # With lambda 1 the first one is worth the whole discounted sum: 1 + 2/2 + (4 + 8/2 + 100/4)/4.
    whole, _ = level2kits.returns(rewards, asked, value, last, gamma, 1.0)
    assert whole[0, 0, 0] == pytest.approx(1.0 + 1.0 + 33.0 / 4.0 - 10.0)


def test_a_finished_kit_stays_as_it_is(shop: Shop) -> None:
    cart = kit_items.start(shop.items, 0, 120)
    for _ in range(2):
        cart = kit_items.take(shop.items, cart, DONE)
    gun = next(i for i, kind in enumerate(shop.kinds) if kind == "gun")
    after = kit_items.take(shop.items, cart, gun)
    assert all((np.asarray(a) == np.asarray(b)).all() for a, b in zip(cart, after, strict=True))
    assert (np.asarray(after.guns) == -1).all()
    assert len(after.guns) == MAX_GUNS
