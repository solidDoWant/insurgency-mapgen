"""A kit of `mapgen.sim.kit_device` is what `mapgen.sim.kit_table` makes of the same choices, by bytes."""

import time

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import kit_device, kit_items, kit_table, weightmotion

CARTS = 600


def _random_choices(items: kit_items.Items, klass: jax.Array, budget: jax.Array, key: jax.Array) -> jax.Array:
    def step(cart: kit_items.Cart, k: jax.Array) -> tuple[kit_items.Cart, jax.Array]:
        legal = kit_items.mask(items, cart)
        # "Done" comes less often than any other choice, so that the carts are full.
        logits = jnp.where(legal, 0.0, -jnp.inf).at[kit_items.DONE].add(-3.0)
        choice = jnp.where(cart.finished, kit_items.DONE, jax.random.categorical(k, logits))
        return kit_items.take(items, cart, choice), choice

    keys = jax.random.split(key, kit_items.MAX_CHOICES)
    return jax.lax.scan(step, kit_items.start(items, klass, budget), keys)[1]


def test_a_chosen_kit_on_the_device_is_the_kit_table_s() -> None:
    shop = kit_items.live()
    drawn = kit_table.plan(shop.pool, 0, 2, (0, 0, 1, 1))
    began = time.monotonic()
    catalogue = kit_device.build(shop, drawn)
    print("build", round(time.monotonic() - began, 1), "s", len(catalogue.table.guns), "rows")
    rng = np.random.default_rng(0)
    klass = jnp.asarray(rng.integers(len(shop.classes), size=CARTS), jnp.int32)
    budget = jnp.asarray(rng.integers(3, 16, size=CARTS), jnp.int32)
    keys = jax.random.split(jax.random.key(0), CARTS)
    choices = jax.jit(jax.vmap(_random_choices, in_axes=(None, 0, 0, 0)))(shop.items, klass, budget, keys)
    cart = jax.jit(jax.vmap(kit_device.cart_of, in_axes=(None, 0, 0, 0)))(shop.items, klass, budget, choices)
    got = jax.device_get(jax.jit(jax.vmap(kit_device.kit_of, in_axes=(None, 0)))(catalogue.tables, cart))

    kits = [shop.kit(int(k), row.tolist()) for k, row in zip(np.asarray(klass), np.asarray(choices), strict=True)]
    none = np.zeros((1, 1, 1), np.int32)
    want = kit_table.table(shop.pool, kits, none, none[0])
    blocks, armour_classes = kit_table.kit_blocks(want), kit_table.armour_classes(want)
    assert len(set(want.items[:, 0][want.items[:, 0] >= 0].tolist())) > 1, "the carts hold one frag item at most"
    full = catalogue.table

    def gun(table: kit_table.KitTable, row: int) -> tuple[str, str, str, bytes] | None:
        if row < 0:
            return None
        rows = kit_table.of_guns(table, [row])
        leaves = jax.tree.leaves((vars(rows.bullets.damage), vars(rows.bullets.pierce), rows.bullets.suppression))
        data = b"".join(np.asarray(a).tobytes() for a in leaves) + rows.slots.tobytes()
        return rows.names[0].weapon, repr(rows.guns[0]), rows.ammo[0], data

    for i, kit in enumerate(kits):
        assert [gun(full, int(r)) for r in got.guns[i]] == [gun(want, int(r)) for r in want.kit_guns[i]], kit
        for name, value, expected in (
            ("explosives", got.explosives[i], want.explosives[i]),
            ("launcher", got.launcher[i], want.launchers[i]),
            ("items", got.items[i], want.items[i]),
            ("launcher under a gun", got.under[i], want.under[i]),
            ("armour", got.armour[i], want.armour[i]),
            ("armour class", got.armour_class[i], armour_classes[i]),
            ("weight", got.weight[i], want.weights[i]),
            ("motion", got.motion[i], np.asarray(weightmotion.curves_at(float(want.weights[i])), np.float32)),
            ("night vision", got.night_vision[i], want.night_vision[i]),
            ("class", got.klass[i], want.kit_class[i]),
            ("capacity", got.capacity[i], want.capacity[i]),
            ("block", got.block[i], blocks[i]),
        ):
            assert np.asarray(value).tobytes() == np.asarray(expected, np.asarray(value).dtype).tobytes(), (name, kit)
