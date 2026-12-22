"""A bot's second gun fires bullets with the damage and the power of its own weapon."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.bullet_pierce import pierce_table
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.kits import kit_guns, secondary_guns, secondary_of

pytestmark = pytest.mark.xdist_group("heavy-sim-files")

# A round of the m14 goes through the first body and hits the second; a round of the mp5 stops at the first.
STRONG = "weapon_m14"
WEAK = "weapon_mp5"
# Far enough that a round no longer takes full health, so the two guns' damage differs.
RANGE = 3000.0


def _fire(bullets: BulletHits, rows: Any = None) -> np.ndarray[Any, Any]:
    """The health lost by three agents when agent 0 fires one round at agent 1, with agent 2 in line behind it."""
    lost, _, _ = bullets.tick(
        key=jax.random.key(0),
        shots=jnp.asarray([1, 0, 0], jnp.int32),
        target=jnp.asarray([1, 0, 0], jnp.int32),
        distance=jnp.asarray([RANGE, 1.0, 1.0]),
        stance=jnp.zeros(3, jnp.int32),
        aim_group=jnp.full(3, HIT_GROUPS.index("stomach"), jnp.int32),
        spread_tan=jnp.zeros(3),
        positions=jnp.asarray([[0.0, 0.0, 0.0], [RANGE, 0.0, 0.0], [RANGE + 100.0, 0.0, 0.0]], jnp.float32),
        bodies=jnp.asarray([[False, True, True], [False] * 3, [False] * 3]),
        weapon_rows=rows,
    )
    return np.asarray(lost)


def test_a_round_of_the_gun_in_hand_takes_that_guns_damage_and_power() -> None:
    held = BulletHits([WEAK] * 3, [0.1] * 3, aim_spread=[0.0] * 3, spare_weapons=[STRONG], spare_cycles=[0.1])
    own = BulletHits([STRONG] * 3, [0.1] * 3, aim_spread=[0.0] * 3)
    # Row 3 is the spare gun, after the three agents' own rows.
    switched = _fire(held, jnp.asarray([3, 1, 2], jnp.int32))
    assert switched.tolist() == _fire(own).tolist()
    assert switched[2] > 0
    # Without a row, each shooter fires its own gun, which stops at the first body.
    primary = _fire(held)
    assert 0 < primary[1] < switched[1]
    assert primary[2] == 0


def test_secondary_guns_with_bullet_damage_need_the_name_of_each_secondary() -> None:
    weapons = ["weapon_mk18", "weapon_akm"]
    guns, secondaries = kit_guns(weapons), secondary_guns(weapons)
    with pytest.raises(ValueError, match="weapon name of each secondary"):
        JaxEngagement(["rifle"] * 2, guns=guns, secondaries=secondaries, bullet_weapons=weapons)
    names = [secondary_of(w) for w in weapons]
    engagement = JaxEngagement(
        ["rifle"] * 2, guns=guns, secondaries=secondaries, bullet_weapons=weapons, secondary_weapons=names
    )
    assert engagement._bullets is not None
    assert set(names) <= set(engagement._bullets.weapons)
    # A gun without values stays refused, for its damage and for its power.
    with pytest.raises(ValueError, match="no damage curve for weapon_none_such"):
        JaxEngagement(
            ["rifle"] * 2,
            guns=guns,
            secondaries=secondaries,
            bullet_weapons=weapons,
            secondary_weapons=["weapon_none_such", names[1]],
        )
    with pytest.raises(ValueError, match="no penetration power for weapon_m9"):
        pierce_table(["weapon_m9"], theater="stock")
