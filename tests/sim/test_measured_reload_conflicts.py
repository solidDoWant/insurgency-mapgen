"""The engine's measured reload, throw and sprint conflicts: fire during a magazine reload, a throw that cancels a
reload, a throw refused in a sprint and a reload pressed in a sprint under each theater."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import pytest

from mapgen.sim import level0guns, level0order
from mapgen.sim.constants import TICK
from mapgen.sim.guns import GUNS, Gun
from mapgen.sim.jaxguns import NONE, gun_tick
from mapgen.sim.level0hook import Level0Carry, level0_carry, under_order_rules
from mapgen.sim.limits import SPRINT_ABOVE
from tests.sim.test_level0hook import _order, _own, _seen

RELOAD = 2.0
GAP = 1.0
RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=RELOAD, empty=3.0, reload_fire_gap=GAP)


def _episode(gun: Gun) -> tuple[Any, dict[str, Any]]:
    """The gun's tables and one episode's state (one agent), with 20 rounds in the gun."""
    tables, g = level0guns.initial(gun, 1)
    g = {k: v[0] for k, v in g.items()}
    return tables, {**g, "clip": jnp.full_like(g["clip"], 20), "estimate": jnp.full_like(g["estimate"], 20.0)}


def _first_shot_seconds(gun: Gun, fire_from: float) -> float:
    """Seconds from the reload press to the first round, with the trigger held from `fire_from` seconds on."""
    tables, g = _episode(gun)
    key = jax.random.PRNGKey(0)
    sees = jnp.bool_(True)
    for step in range(int(10.0 / TICK)):
        now = step * TICK
        g, shots = level0guns.tick(
            tables,
            g,
            unlimited=False,
            firing=jnp.bool_(now >= fire_from),
            reload=jnp.bool_(step == 0),
            sees=sees,
            key=key,
        )
        if int(shots) > 0:
            return now
    raise AssertionError("the gun never fired")


@pytest.mark.parametrize("fire_from", [0.5, 1.5])
def test_fire_pressed_during_a_magazine_reload_shoots_the_measured_gap_after_it_ends(fire_from: float) -> None:
    measured = _first_shot_seconds(RIFLE, fire_from)
    plain = _first_shot_seconds(replace(RIFLE, reload_fire_gap=None), fire_from)
    assert measured - plain == pytest.approx(GAP, abs=2 * TICK)
    assert plain >= RELOAD - 2 * TICK
    # Neither an earlier press nor one after the reload brings the shot forward.
    assert measured == pytest.approx(_first_shot_seconds(RIFLE, RELOAD + 0.5), abs=TICK)
    assert measured == pytest.approx(_first_shot_seconds(RIFLE, 1.0), abs=TICK)


def test_the_measured_weapons_carry_the_measured_gaps() -> None:
    assert [GUNS[w].reload_fire_gap for w in ("weapon_m4a1", "weapon_ak74", "weapon_mp5")] == [1.03, 0.92, 0.86]
    # The m249's comes from its model.
    assert GUNS["weapon_m249"].reload_fire_gap == 1.8906


def _cancelled(cancel_at: float) -> tuple[Any, Any]:
    tables, g = _episode(RIFLE)
    one = jnp.ones(1, jnp.bool_)
    key = jax.random.PRNGKey(0)
    kinds = []
    for step in range(int(3.0 / TICK)):
        now = step * TICK
        g = gun_tick(
            tables,
            g,
            alive=one,
            aiming=~one,
            sees=~one,
            live=one,
            tick=jnp.int32(1),
            target=jnp.zeros(1, jnp.int32),
            key=key,
            reload_request=jnp.asarray([step == 0]),
            auto_reload=~one,
            cancel_reload=jnp.asarray([now >= cancel_at]),
        )
        kinds.append(int(g["kind"][0]))
    return g, kinds


@pytest.mark.parametrize("cancel_at", [0.5, 1.5])
def test_a_cancelled_reload_stops_at_once_and_loads_nothing(cancel_at: float) -> None:
    g, kinds = _cancelled(cancel_at)
    assert int(g["clip"][0]) == 20
    assert int(g["kind"][0]) == NONE
    # Under way before the cancel, none from the cancel on.
    first = round(cancel_at / TICK)
    assert kinds[first - 1] != NONE
    assert set(kinds[first:]) == {NONE}


def test_a_reload_not_cancelled_loads_the_magazine() -> None:
    g, _ = _cancelled(1e9)
    assert int(g["clip"][0]) >= 30


def _step(allow: bool, **fields: Any) -> tuple[Any, Level0Carry]:
    order = _order()._replace(**{k: jnp.asarray(v) for k, v in fields.items()})
    out, carry = under_order_rules(_seen, allow_reload_sprint=allow)(
        None, level0_carry(), _own()._replace(now=jnp.float32(0.0)), order
    )
    return out, carry


def test_the_theater_switch_decides_whether_a_reload_pressed_in_a_sprint_runs() -> None:
    sprint = SPRINT_ABOVE + 100.0
    stock, carry = _step(False, reload=True, speed=sprint)
    assert (bool(stock.reload), int(carry.flag)) == (False, level0order.DROPPED)
    assert float(stock.speed) == pytest.approx(sprint)
    tug, carry = _step(True, reload=True, speed=sprint)
    assert (bool(tug.reload), float(tug.speed), int(carry.flag)) == (True, 216.0, level0order.CHANGED)


def test_a_throw_pressed_in_a_sprint_is_refused_under_both_theaters() -> None:
    sprint = SPRINT_ABOVE + 100.0
    for allow in (False, True):
        out, carry = _step(allow, throw_kind=0, throw_area=5, speed=sprint)
        assert (int(out.throw_kind), bool(carry.throwing)) == (-1, False)
        assert float(out.speed) == pytest.approx(sprint)


def test_a_gun_fired_empty_with_the_trigger_held_does_not_reload_by_itself() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
    left = next(
        row["expected"] for row in golden["values"] if row["name"] == "held_attack.weapon_m4a1.clip_after_empty"
    )
    tables, g = _episode(GUNS["weapon_m4a1"])
    fired = 0
    for step in range(100):
        # The trigger is down until three seconds after the last round, then nothing is pressed for three seconds.
        g, shots = level0guns.tick(
            tables, g, unlimited=False, firing=jnp.bool_(step < 70), reload=jnp.bool_(False), sees=jnp.bool_(True),
            key=jax.random.PRNGKey(0),
        )  # fmt: skip
        fired += int(shots)
    assert fired == 20
    assert int(g["clip"][0]) == left
    assert int(g["kind"][0]) == NONE
