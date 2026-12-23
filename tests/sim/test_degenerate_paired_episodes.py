"""In the move-and-shoot stage a bot that does both of its jobs earns more than one that does a single job, on the same
episodes (tests/sim/degenerate_shared.py)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, scripted_policy
from mapgen.sim.level0exam import exam_config
from mapgen.sim.level0reference import walks, walks_and_shoots
from mapgen.sim.shootstage import MoveAndShootEnvironment
from tests.sim import degenerate_shared as ds


def _stand_and_shoot(obs: Observation, key: jax.Array) -> IntentArrays:
    still = jnp.zeros(obs.time.shape[0], jnp.bool_)
    return walks_and_shoots(obs, key)._replace(has_move_point=still, move_point=obs.position)


PAIRED_EPISODES = 1024
# What a bot can do in the move-and-shoot stage without doing both of its jobs. The first is the best of them: a bot
# that looks where it goes walks faster than one that looks at the target.
ONE_JOB_ONLY: dict[str, ds.Policy] = {
    "look ahead and hold fire": walks,
    "never fire": ds.with_fields(walks_and_shoots, fire=False),
    "look away": ds.with_fields(walks, fire=True),
    "track the route and hold fire": ds.track_the_route_and_hold_fire(scripted_policy),
    "fire continuously": ds.with_fields(scripted_policy, fire=True, reload=False),
    "stand and shoot": _stand_and_shoot,
}


@functools.cache
def _config(skill: str) -> Level0Config:
    config = exam_config(MoveAndShootEnvironment(ds.gate_config()).train_config, skill, PAIRED_EPISODES)
    return ds.pinned_spread(config, ds.SPREAD_FACTOR["move-and-shoot"]) if skill == "low" else config


@functools.cache
def _paired_returns(policy: ds.Policy, skill: str) -> tuple[np.ndarray, np.ndarray]:
    """Each episode's return in the gate's move-and-shoot stage, and whether its order is to be prone."""
    played = level0env.rollout(jax.random.key(7), _config(skill), policy)
    order = played.observations.order
    assert order is not None
    return np.asarray(played.rewards, np.float64).sum(axis=0), np.asarray(order.prone[0], bool)


@pytest.mark.parametrize("skill", ["low", "high"])
@pytest.mark.parametrize("name", ONE_JOB_ONLY)
def test_shooting_on_the_way_to_the_goal_earns_more_than_idling(name: str, skill: str) -> None:
    """The exam's own scripted bot against each policy that leaves out a job, on the same episodes. A prone bot that
    fires stands still, so its episodes are where holding fire pays best: they are also judged alone."""
    scripted, prone = _paired_returns(walks_and_shoots, skill)
    got, prone_too = _paired_returns(ONE_JOB_ONLY[name], skill)
    np.testing.assert_array_equal(prone, prone_too)
    more = scripted - got
    error = more.std(ddof=1) / len(more) ** 0.5
    summary = f"{more.mean():.3f} +- {error:.3f}, prone {more[prone].mean():.3f}"
    assert more.mean() > max(ds.MARGIN, 2.0 * error), summary
    assert more[prone].mean() > ds.MARGIN, summary
