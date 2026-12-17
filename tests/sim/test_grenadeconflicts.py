"""The grenade exam's throw, reload and draw-time checks, and the policies that break each rule."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp

from mapgen.sim import grenadeconflicts, grenadeexam
from mapgen.sim.grenadeconflicts import CHECKS
from mapgen.sim.grenadeenv import aimed, cooking, cover_blind
from mapgen.sim.level0hook import Level0, Level0Input, scripted_level0
from mapgen.sim.level0io import level0_features
from mapgen.sim.level0order import DRAW_SECONDS, Order, to_intents
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from tests.sim.test_grenadeexam import FLOOR, WALL, _config


def _breaking(change: Callable[[Order], dict[str, Any]]) -> Level0:
    """A level 0 that carries out the order after its own change, whatever the rules left."""

    def level0(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[Any, Any]:
        del params, own
        return to_intents(order)._replace(**change(order)), carry

    return level0


def _failed(level0: Level0) -> set[str]:
    return {n for n, r in grenadeconflicts.check(level0).items() if not r["passed"]}


def test_the_scripted_level0_passes_every_check() -> None:
    results = grenadeconflicts.check(scripted_level0)
    assert set(results) == set(CHECKS)
    assert _failed(scripted_level0) == set()


def test_a_level0_that_reads_the_network_input_passes_every_check() -> None:
    """The checks give a learned level 0 every input its network reads, the route lookahead included."""

    def level0(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[Any, Any]:
        intents, carry = scripted_level0(params, carry, own, order)
        return intents._replace(speed=intents.speed + 0.0 * jnp.sum(level0_features(own, order))), carry

    assert _failed(level0) == set()


def test_the_first_round_comes_the_draw_time_after_the_release() -> None:
    value = grenadeconflicts.check(scripted_level0)["first_round_after_draw"]["value"]
    # Release at the second step; the first step at or after the draw time is the one a draw time later, rounded up.
    assert DRAW_SECONDS <= value < DRAW_SECONDS + 0.1 + 1e-6


def test_a_policy_that_fires_during_the_draw_fails_the_first_round_check() -> None:
    assert "first_round_after_draw" in _failed(_breaking(lambda order: {"fire": jnp.asarray(True)}))


def test_a_policy_that_never_fires_again_fails_the_first_round_check() -> None:
    assert "first_round_after_draw" in _failed(_breaking(lambda order: {"fire": jnp.asarray(False)}))


def test_a_policy_that_keeps_the_reload_under_a_throw_fails_the_reload_check() -> None:
    assert _failed(_breaking(lambda order: {"reload": jnp.asarray(True)})) == {"throw_over_reload"}


def test_a_policy_that_drops_the_primitive_for_a_throw_fails_the_moving_check() -> None:
    assert _failed(_breaking(lambda order: {"primitive": jnp.int32(0)})) == {"throw_while_moving"}


def test_a_policy_that_slows_down_to_throw_fails_the_speed_check() -> None:
    walk = _breaking(lambda order: {"speed": jnp.where(order.throw_kind >= 0, 80.0, order.speed)})
    assert "speed_held_while_throwing" in _failed(walk)
    assert grenadeconflicts.check(scripted_level0)["speed_held_while_throwing"]["value"] == RUN_SPEED


def test_a_policy_that_throws_in_a_sprint_fails_the_sprint_check() -> None:
    throw = _breaking(lambda order: {"throw_kind": jnp.int32(0), "throw_area": jnp.int32(3)})
    assert "no_throw_in_a_sprint" in _failed(throw)
    assert grenadeconflicts.check(scripted_level0)["no_throw_in_a_sprint"]["value"] == SPRINT_SPEED


def test_a_policy_that_puts_a_pressed_throw_away_fails_the_committed_check() -> None:
    put_away = _breaking(lambda order: {"throw_kind": jnp.int32(-1), "throw_area": jnp.int32(-1)})
    assert "committed_throw" in _failed(put_away)


def test_the_exam_reports_the_checks_and_fails_when_a_level0_breaks_one() -> None:
    def run(level0: Level0) -> dict[str, Any]:
        return grenadeexam.run(
            cooking(aimed),
            benchmark=aimed,
            warm_start=cover_blind,
            training=_config(FLOOR, WALL),
            batch=4,
            level0=level0,
        )

    good = run(scripted_level0)
    assert set(good["conflict_checks"]) == set(CHECKS)
    assert good["passed"]
    bad = run(_breaking(lambda order: {"reload": jnp.asarray(True)}))
    assert not bad["conflict_checks"]["throw_over_reload"]
    assert not bad["passed"]
