"""The charge exam: a bot that never sets its charge off and one that sets it off beside itself fail."""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np

from mapgen.sim.explosive_use import C4
from mapgen.sim.level1env import Action, Level1Env, Observation
from mapgen.sim.level1exam import Task, scripted_benchmark
from tests.sim.test_level1_charge_exam import charge_exam


def never_sets_off(env: Level1Env, task: Task) -> Callable[[Observation], Action]:
    """The scripted bot without its trigger."""
    scripted = scripted_benchmark(env, task)

    def play(obs: Observation) -> Action:
        action = scripted(obs)
        assert action.orders is not None
        return action._replace(orders=action.orders._replace(detonate=jnp.zeros_like(action.orders.detonate)))

    return play


def sets_off_at_once(env: Level1Env, task: Task) -> Callable[[Observation], Action]:
    """The scripted bot that throws its charge where it stands and presses the trigger from then on."""
    scripted = scripted_benchmark(env, task)
    areas = sorted(env.sim_map.areas, key=lambda a: a.id)
    ids, centers = np.asarray([a.id for a in areas]), np.asarray([a.center for a in areas])

    def play(obs: Observation) -> Action:
        action = scripted(obs)
        assert action.orders is not None
        assert obs.explosives_held is not None
        here = np.asarray(obs.position)
        own = ids[np.linalg.norm(centers - here[:, :, None], axis=-1).argmin(axis=-1)]
        holds = np.asarray(obs.explosives_held)[..., C4] > 0
        on = jnp.ones(holds.shape, jnp.bool_)
        orders = action.orders._replace(
            throw_kind=jnp.where(holds, C4, -1), throw_area=jnp.where(holds, own, -1), detonate=on, throw_only=on
        )
        return action._replace(area=jnp.asarray(own, jnp.int32), orders=orders)

    return play


def test_a_bot_that_never_sets_its_charge_off_fails() -> None:
    report = charge_exam(never_sets_off)
    assert report["policy"]["unguarded"]["done_rate"] == 0.0
    assert not report["rules"]["sets_its_charge_off_near_an_unguarded_area"]


def test_a_bot_that_sets_its_charge_off_beside_itself_fails() -> None:
    # Nothing keeps its trigger back, so the bot dies.
    report = charge_exam(sets_off_at_once)
    assert report["policy"]["unguarded"]["deaths_per_bot"] > 0.5
    assert not report["rules"]["survives_its_own_charge"]
