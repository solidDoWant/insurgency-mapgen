"""The draw time of each weapon: the measured ready time of a switch back to it, with a stand-in's for a weapon
with no measurement, and the level-0 hook's use of it after a throw."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import pytest

from mapgen.sim.guns import GUNS
from mapgen.sim.kits import kit_guns
from mapgen.sim.level0hook import Level0Carry, level0_carry, under_order_rules
from mapgen.sim.level0order import DRAW_SECONDS, Order
from tests.sim.test_level0hook import _order, _own, _seen

MEASURED_DRAWS = {
    "weapon_akm": 0.7187,
    "weapon_fal": 0.7187,
    "weapon_galil_sar": 0.7187,
    "weapon_l1a1": 0.7187,
    "weapon_m4a1": 0.7187,
    "weapon_mk18": 0.7187,
    "weapon_m16a4": 0.7187,
    "weapon_m14": 0.7187,
    "weapon_mini14": 0.7187,
    "weapon_sks": 0.7187,
    "weapon_aks74u": 0.7187,
    "weapon_m40a1": 0.7187,
    "weapon_m590": 0.7187,
    "weapon_m1a1": 0.7343,
    "weapon_sterling": 0.7343,
    "weapon_mp40": 0.7031,
    "weapon_mp5": 0.6562,
    "weapon_ump45": 0.6562,
    "weapon_m249": 0.9062,
    "weapon_rpk": 0.9375,
}


@pytest.mark.parametrize(("weapon", "seconds"), sorted(MEASURED_DRAWS.items()))
def test_a_measured_weapon_draws_in_its_measured_time(weapon: str, seconds: float) -> None:
    assert GUNS[weapon].draw == seconds
    assert kit_guns([weapon])[0].draw == seconds


def test_a_weapon_with_no_measured_draw_takes_its_stand_ins_time() -> None:
    table = {**GUNS, "weapon_akm": GUNS["weapon_akm"].__class__(**{**GUNS["weapon_akm"].__dict__, "draw": None})}
    assert table["weapon_akm"].draw is None
    (gun,) = kit_guns(["weapon_akm"], table)
    assert gun.draw == GUNS["weapon_m4a1"].draw
    # No stand-in and no measurement: nothing is invented here.
    assert kit_guns(["weapon_mosin"])[0].draw is None


def _after_a_throw(seconds: float) -> Level0Carry:
    fire = _order(fire=True)
    throw: Order = fire._replace(throw_kind=jnp.int32(0), throw_area=jnp.int32(5))
    ruled: Any = under_order_rules(_seen)
    own = _own()._replace(draw_seconds=jnp.float32(seconds))
    _, carry = ruled(None, level0_carry(), own._replace(now=jnp.float32(0.0)), throw)
    _, carry = ruled(None, carry, own._replace(now=jnp.float32(0.1)), fire)
    return carry  # type: ignore[no-any-return]


@pytest.mark.parametrize("seconds", [0.6562, 0.9375])
def test_fire_comes_back_exactly_the_drawn_weapons_time_after_the_throw(seconds: float) -> None:
    carry = _after_a_throw(seconds)
    assert float(carry.draw_ready_at) == pytest.approx(0.1 + seconds, abs=1e-6)
    assert seconds != DRAW_SECONDS
