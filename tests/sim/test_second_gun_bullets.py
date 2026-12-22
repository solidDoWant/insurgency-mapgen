"""A bot's second gun fires bullets with the damage and the power of its own weapon."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.bullet_pierce import BODY_SHARE_FRONT, pierce_table
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.kits import kit_guns, secondary_guns, secondary_of

pytestmark = pytest.mark.xdist_group("heavy-sim-files")

# The m14 does more damage than the mp5.
STRONG = "weapon_m14"
WEAK = "weapon_mp5"
# Far enough that a round no longer takes full health, so the two guns' damage differs.
RANGE = 3000.0


def _fire(bullets: BulletHits, rows: Any = None, *, alone: bool = False) -> np.ndarray[Any, Any]:
    """The health lost by three agents when agent 0 fires one round at agent 1, with agent 2 in line behind it. With
    `alone`, agent 1 is away and the round is fired at agent 2."""
    lost, *_ = bullets.tick(
        key=jax.random.key(0),
        shots=jnp.asarray([1, 0, 0], jnp.int32),
        target=jnp.asarray([2 if alone else 1, 0, 0], jnp.int32),
        distance=jnp.asarray([RANGE + 100.0 if alone else RANGE, 1.0, 1.0]),
        stance=jnp.zeros(3, jnp.int32),
        aim_group=jnp.full(3, HIT_GROUPS.index("stomach"), jnp.int32),
        spread_tan=jnp.zeros(3),
        positions=jnp.asarray([[0.0, 0.0, 0.0], [RANGE, 0.0, 0.0], [RANGE + 100.0, 0.0, 0.0]], jnp.float32),
        bodies=jnp.asarray([[False, not alone, True], [False] * 3, [False] * 3]),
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
    # Without a row, each shooter fires its own gun.
    primary = _fire(held)
    assert 0 < primary[1] < switched[1]
    assert 0 < primary[2] < switched[2]
    # The first body leaves the second one its share of what the round takes with nobody in front. Both numbers are
    # rounded to whole points of health, so they agree to one point.
    alone = _fire(held, alone=True)
    assert alone[1] == 0
    assert primary[2] == pytest.approx(BODY_SHARE_FRONT * alone[2], abs=1.0)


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
