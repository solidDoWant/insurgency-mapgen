import math

import jax.numpy as jnp
import pytest

from mapgen.sim import kit_values
from mapgen.sim import weightmotion as wm

LIGHT, HEAVY = 60.0, 640.0


def test_curves_are_linear_between_the_theater_points_and_held_past_them() -> None:
    assert wm.curves_at(LIGHT) == pytest.approx((4.2, 300.0, 4.2))
    assert wm.curves_at(HEAVY) == pytest.approx((4.1, 450.0, 5.0))
    assert wm.curves_at(350.0) == pytest.approx((4.15, 375.0, 4.6))
    assert wm.curves_at(0.0) == pytest.approx(wm.curves_at(LIGHT))
    assert wm.curves_at(900.0) == pytest.approx(wm.curves_at(HEAVY))


def _step(weight: float, v: float, wish: float, dt: float) -> tuple[float, float]:
    speed, dist = wm.step(jnp.float32(v), jnp.float32(wish), jnp.asarray(wm.curves_at(weight), jnp.float32), dt)
    return float(speed), float(dist)


def test_a_heavy_kit_gains_speed_slower_from_a_stop() -> None:
    a_l, _, f_l = wm.curves_at(LIGHT)
    a_h, _, f_h = wm.curves_at(HEAVY)
    wish, t = 170.0, 0.2
    for weight, a, f in ((LIGHT, a_l, f_l), (HEAVY, a_h, f_h)):
        top = a * wish / f
        expected = min(wish, top * (1 - math.exp(-f * t)))
        assert _step(weight, 0.0, wish, t)[0] == pytest.approx(expected, rel=1e-4)
    assert _step(HEAVY, 0.0, wish, t)[0] < _step(LIGHT, 0.0, wish, t)[0]


def test_a_heavy_kit_stops_in_a_shorter_distance() -> None:
    for weight in (LIGHT, HEAVY):
        decel = wm.curves_at(weight)[1]
        speed, dist = _step(weight, 170.0, 0.0, 5.0)
        assert speed == 0.0
        assert dist == pytest.approx(170.0**2 / (2 * decel), rel=1e-4)
    assert _step(HEAVY, 170.0, 0.0, 5.0)[1] < _step(LIGHT, 170.0, 0.0, 5.0)[1]


def test_a_stop_loses_the_deceleration_each_second() -> None:
    decel = wm.curves_at(LIGHT)[1]
    speed, dist = _step(LIGHT, 170.0, 0.0, 0.1)
    assert speed == pytest.approx(170.0 - decel * 0.1, rel=1e-5)
    assert dist == pytest.approx(170.0 * 0.1 - decel * 0.1**2 / 2, rel=1e-4)


def test_a_bot_over_its_wish_speed_slows_by_the_deceleration() -> None:
    decel = wm.curves_at(HEAVY)[1]
    speed, _ = _step(HEAVY, 288.0, 170.0, 0.1)
    assert speed == pytest.approx(288.0 - decel * 0.1, rel=1e-5)


def test_the_distance_does_not_depend_on_how_the_time_is_split() -> None:
    v, d = 0.0, 0.0
    for _ in range(4):
        v, step_d = _step(HEAVY, v, 170.0, 0.05)
        d += step_d
    assert _step(HEAVY, 0.0, 170.0, 0.2)[1] == pytest.approx(d, rel=1e-3)


def test_the_kit_weight_input_is_the_weight_over_the_heaviest_kit() -> None:

    weight = kit_values.weapon_kit_weight(kit_values.load(), "weapon_m4a1")
    assert float(wm.weight_input(weight)) == pytest.approx(weight / 640.0)
