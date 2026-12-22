"""What a level 0 that turns its own view does in level 1: where its rounds go, and when a wall lowers its weapon."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.level0hook import (
    LEARNED_ACTION,
    Level0Switches,
    frozen_level0,
    learned_carry,
    learned_level0,
)
from mapgen.sim.level1env import (
    Level0Plug,
    Level1Env,
)
from tests.sim.test_level0hook import (
    EAST_FIRING,
    _dealt_by_step,
    _env_of,
    _learner_xy,
    _linear,
    _order,
    _own,
    _params,
    _play,
    _plug,
)
from tests.sim.test_level1env import no_action_batch


def _rounds_fired(env: Level1Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.observation().ammo)


def test_learned_level0_moves_and_fires_the_learners_in_level1env() -> None:
    # Longer than the first draw of the guns, so that they fire.
    east, west = (_play(_plug(name), ticks=25, goes=True) for name in ("learned east", "learned west"))
    # The scripted level 0 stays: with an order to go, it would walk one of the two ways too.
    scripted = _play(_plug("scripted"), ticks=25)
    gap = np.linalg.norm(_learner_xy(east) - _learner_xy(west), axis=-1)
    assert (gap > 50.0).all(), gap
    assert not np.array_equal(_rounds_fired(east), _rounds_fired(west))
    for learned in (east, west):
        moved = np.linalg.norm(_learner_xy(learned) - _learner_xy(scripted), axis=-1)
        assert (moved > 50.0).all(), moved


def _bytes(env: Level1Env) -> bytes:
    obs = env.observation()
    return b"".join(np.asarray(leaf).tobytes() for leaf in (*obs, env.batch.positions) if leaf is not None)


def test_a_learned_level0_in_level1env_gives_the_same_bytes_twice_and_no_gradient_to_its_params() -> None:
    assert _bytes(_play(_plug("learned east"))) == _bytes(_play(_plug("learned east")))
    level0 = learned_level0(_linear)
    own = _own()._replace(rays=jnp.zeros((0, 3)))

    def moved(params: Any, freeze: bool) -> jax.Array:
        play = frozen_level0(level0, params) if freeze else lambda c, o, r: level0(params, c, o, r)
        out, _ = play(learned_carry(LEARNED_ACTION), own, _order())
        return jnp.sum(out.move_point)

    params = _params(EAST_FIRING)
    assert float(jnp.abs(jax.grad(moved)(params, False)["b"]).sum()) > 0.0
    frozen = jax.grad(moved)(params, True)
    assert all(float(jnp.abs(g).sum()) == 0.0 for g in jax.tree.leaves(frozen))


def _dealt(plug: Level0Plug, ticks: int = 30) -> float:
    return sum(_dealt_by_step(plug, ticks))


def test_a_learners_view_off_target_lands_fewer_rounds_than_on_target() -> None:
    on_target = _dealt(_plug("scripted"))
    off_target = _dealt(_plug("off target"))
    assert on_target > 0.0
    assert off_target < on_target, (on_target, off_target)


def _looks_down(switches: Level0Switches | None = None) -> Level1Env:
    """Learners that look down and hold the trigger, in a round long enough for each to draw and rack its gun. Their
    opponents do not shoot."""
    return _env_of(_plug("looks down", switches), opponents="passive", episode_seconds=9.0)


def test_a_learner_whose_weapon_meets_a_wall_fires_no_rounds_with_weapon_lowering() -> None:
    # The view points 18 degrees down, so the floor is about 200 units from the eye along it. With a reach past
    # that, the floor is the wall the weapon meets and the weapon lowers.
    lowered = _looks_down(Level0Switches(weapon_lowering=True, weapon_reach=300.0))
    raised = _looks_down()
    # `_rounds_fired` reads the ammunition left, so a learner that fired no round still has what it started with.
    start = _rounds_fired(raised)
    for _ in range(70):
        lowered.step(no_action_batch(lowered))
        raised.step(no_action_batch(raised))
    assert (_rounds_fired(raised) < start).all(), (start, _rounds_fired(raised))
    assert (_rounds_fired(lowered) == start).all(), (start, _rounds_fired(lowered))


def test_a_long_attachment_meets_the_wall_sooner_than_the_bare_gun() -> None:
    from mapgen.sim.jaxbatch import JaxEngagement  # noqa: PLC0415

    # The same view as above, about 200 units from the floor: the bare gun has no reach, 300 units of upgrades do.
    bare, long = (_looks_down(Level0Switches(weapon_lowering=True)) for _ in range(2))
    start = _rounds_fired(bare)
    engagement = next(h for h in long.batch.hooks if isinstance(h, JaxEngagement))
    assert engagement._guns is not None
    engagement._guns = engagement._guns._replace(length=jnp.full_like(engagement._guns.length, 300.0))
    for _ in range(70):
        bare.step(no_action_batch(bare))
        long.step(no_action_batch(long))
    assert (_rounds_fired(bare) < start).all(), (start, _rounds_fired(bare))
    assert (_rounds_fired(long) == start).all(), (start, _rounds_fired(long))
