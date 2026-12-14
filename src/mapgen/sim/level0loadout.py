"""The shooter's ammo and the target's armour of a level-0 episode, and what the learner sees of them.

Each episode draws the shooter's ammo (the damage curve and hit-group factors of one of the theater's kit
primaries) and the target's armour class from the episode's key. The shooter knows its own weapon exactly. It sees
the target's armour class only through a noisy glance: the chance of reading the wrong class grows with the range.
The target's ammo is never observed.

The learner never reads a weapon or armour name or index. It reads the weapon's stat vector and the armour vector
of the class it reads (`mapgen.sim.weapon_stats.vector` and `armour_vector` on the committed stat table), so a gun
it has not trained with reads as its stats.
"""

from __future__ import annotations

from functools import cache
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import kits, weapon_stats

# The armour classes the stock theater models, and the `player_gear` item each stands for ("none": no armour).
# The theater has no helmet item.
ARMOUR_CLASSES: Final = ("none", "light", "heavy")
ARMOUR_ITEMS: Final = ("none", "ins_light_armor", "ins_heavy_armor")
# The class index the observation holds when the target is not in sight.
NOT_SEEN: Final = -1
# INTERIM value, to be replaced by a measurement: the chance of reading the target's armour class wrong is 0 up to
# the first number (units), rises in a straight line to the last number at the second, and stays there. A wrong
# reading is one of the two other classes, with equal chance.
MISREAD_CURVE: Final = (300.0, 2000.0, 0.5)
# Streams of an episode's key.
_AMMO_STREAM: Final = 1
_ARMOUR_STREAM: Final = 2
_GLANCE_STREAM: Final = 3


def ammo_types() -> list[str]:
    """The ammo each episode may draw: the primaries of the stock class kits, as the weapon of each."""
    return kits.kit_primaries()


@cache
def weapon_vectors() -> np.ndarray:
    """The stat vector of each weapon of `ammo_types()`, one row each, in `weapon_stats.LAYOUT` order."""
    doc = weapon_stats.load()
    # The first call may come while a step is traced; the table is constant, so compute it as plain numbers.
    with jax.ensure_compile_time_eval():
        return np.stack([weapon_stats.vector(doc, weapon) for weapon in ammo_types()])


@cache
def armour_vectors() -> np.ndarray:
    """The armour vector of each class of `ARMOUR_CLASSES`, one row each, in `weapon_stats.ARMOUR_LAYOUT` order."""
    doc = weapon_stats.load()
    return np.stack([weapon_stats.armour_vector(doc, None if item == "none" else item) for item in ARMOUR_ITEMS])


def own_weapon(ammo: Any) -> Any:
    """The stat vector of the drawn weapon `ammo` (an index of `ammo_types()`)."""
    return jnp.asarray(weapon_vectors())[ammo]


def armour_seen(read: Any) -> Any:
    """The armour vector of the class `read` off the target, all 0 when it reads `NOT_SEEN`."""
    rows = jnp.asarray(armour_vectors())[jnp.maximum(read, 0)]
    return jnp.where((read != NOT_SEEN)[..., None], rows, 0.0).astype(jnp.float32)


def draw(key: jax.Array, batch: int, ammo_count: int) -> tuple[jax.Array, jax.Array]:
    """The ammo index and the armour class index of each of `batch` episodes: the same key gives the same draws."""
    ammo = jax.random.randint(jax.random.fold_in(key, _AMMO_STREAM), (batch,), 0, ammo_count, jnp.int32)
    armour = jax.random.randint(jax.random.fold_in(key, _ARMOUR_STREAM), (batch,), 0, len(ARMOUR_CLASSES), jnp.int32)
    return ammo, armour


def misread_chance(distance: Any) -> Any:
    """The chance of reading the target's armour class wrong at `distance` units."""
    near, far, most = MISREAD_CURVE
    return most * jnp.clip((distance - near) / (far - near), 0.0, 1.0)


def glance(key: jax.Array, armour: Any, distance: Any, in_sight: Any) -> Any:
    """The class index the learner reads off a target of class `armour` at `distance` units, or `NOT_SEEN` when
    the target is not in sight. `key` is the glance's own key (one per episode and step)."""
    k_wrong, k_which = jax.random.split(jax.random.fold_in(key, _GLANCE_STREAM))
    wrong = jax.random.uniform(k_wrong) < misread_chance(distance)
    # One of the two other classes: shift the true class by 1 or 2 places round the ring.
    shift = jax.random.randint(k_which, (), 1, len(ARMOUR_CLASSES), jnp.int32)
    read = jnp.where(wrong, (armour + shift) % len(ARMOUR_CLASSES), armour)
    return jnp.where(in_sight, read, NOT_SEEN).astype(jnp.int32)
