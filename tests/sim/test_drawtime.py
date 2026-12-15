"""The draw time of each weapon: the measured ready time of a switch back to it, with a stand-in's for a weapon
with no measurement, and the level-0 hook's use of it after a throw."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1env
from mapgen.sim.guns import GUNS
from mapgen.sim.kits import kit_guns
from mapgen.sim.level0hook import Level0Carry, level0_carry, scripted_level0, under_order_rules
from mapgen.sim.level0order import Order
from mapgen.sim.level1env import Level0Plug, Level1Env
from tests.sim.test_level0hook import _fixture_field, _order, _own, _seen
from tests.sim.test_level1env import _config, _region_map, _tables, no_action_batch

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
    table = {**GUNS, "weapon_akm": replace(GUNS["weapon_akm"], draw=None)}
    assert table["weapon_akm"].draw is None
    (gun,) = kit_guns(["weapon_akm"], table)
    assert gun.draw == GUNS["weapon_m4a1"].draw
    # No stand-in and no measurement: nothing is invented here.
    unmeasured = {**GUNS, "weapon_mosin": replace(GUNS["weapon_mosin"], draw=None)}
    assert kit_guns(["weapon_mosin"], unmeasured)[0].draw is None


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


def test_the_batch_gives_each_learner_the_draw_time_of_its_own_weapon_after_a_throw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    weapons = ["weapon_mp5", "weapon_rpk", "weapon_m590", "weapon_m249"]
    monkeypatch.setattr(level1env, "attacker_weapons", lambda count: [weapons[i % len(weapons)] for i in range(count)])
    env = Level1Env(
        _region_map(),
        _config(1, opponents="shooting", bullet_damage=True),
        3,
        explosive_tables=_tables(),
        level0=Level0Plug(scripted_level0),
        hull_field=_fixture_field(),
    )
    for _ in range(2):
        env.step(no_action_batch(env))
    hook = env._level0_hook
    assert hook is not None
    # Put every learner in the middle of a throw: the next hook tick releases it.
    state = env.batch.hook_state[0]
    tree = jax.tree_util.tree_unflatten(hook._tree, [state[n] for n in hook._names])
    carry = tree["carry"]
    tree["carry"] = carry._replace(throwing=np.ones_like(np.asarray(carry.throwing)))
    for name, leaf in zip(hook._names, jax.tree_util.tree_flatten(tree)[0], strict=True):
        state[name] = np.asarray(leaf)
    env.step(no_action_batch(env))
    state = env.batch.hook_state[0]
    after = jax.tree_util.tree_unflatten(hook._tree, [state[n] for n in hook._names])["carry"]
    ready = np.asarray(after.draw_ready_at)
    released = np.asarray(after.throwing)
    assert not released.any()
    expected = np.asarray([GUNS[weapons[k % len(weapons)]].draw for k in range(env.learners)], np.float32)
    assert env.learners >= 2
    assert len(set(expected.tolist())) >= 2
    # Every learner released its throw at the same tick, so ready minus its own weapon's draw time is the same
    # for all of them, and after the start.
    release = ready - expected[None, :]
    assert (release > 0).all()
    np.testing.assert_allclose(release, release[:, :1] * np.ones_like(release), atol=1e-4)
