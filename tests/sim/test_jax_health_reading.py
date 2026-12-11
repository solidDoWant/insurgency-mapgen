"""The health a player believes it has: exact at a showing, uncertain after a hit until the next showing."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim.core import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.settings import HealthNoise
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map


def _batch(noise: HealthNoise | None, rounds: int = 64) -> JaxBatch:
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(["rifle", "rifle"], reactions=[0.1, 0.1], rate_scales=[0.0, 0.0], health_noise=noise)
    return JaxBatch(
        corridor_map(), agents, seed=3, rounds=rounds, time_limit=30.0, hooks=(engagement,), ends_on_arrival=False
    )


def _own(batch: JaxBatch) -> dict[str, np.ndarray[Any, Any]]:
    return {k: np.asarray(v) for k, v in batch.hook_state[-1].items()}


def _hit(batch: JaxBatch, to: float) -> None:
    health = np.asarray(batch.state["health"]).copy()
    health[:, 0] = to
    batch.state["health"] = health


def test_the_reading_is_the_true_health_at_a_showing_and_off_after_a_hit_until_the_next() -> None:
    batch = _batch(HealthNoise(interval=5.0, hit_sigma=0.3, per_second=4.0))
    batch.step()
    assert np.all(_own(batch)["health_belief"] == 100.0)
    _hit(batch, 60.0)
    batch.step()
    wrong = _own(batch)["health_belief"][:, 0]
    assert np.mean(wrong != 60.0) > 0.9
    assert np.std(wrong) > 0.0
    assert abs(np.mean(wrong) - 60.0) < 8.0
    # The error grows with the seconds since the hit,
    for _ in range(20):
        batch.step()
    later = np.std(_own(batch)["health_belief"][:, 0] - 60.0)
    assert later > np.std(wrong - 60.0)
    # and the next showing gives the true value back.
    for _ in range(100):
        batch.step()
        if np.all(_own(batch)["health_belief"][:, 0] == 60.0):
            break
    assert np.all(_own(batch)["health_belief"][:, 0] == 60.0)


def test_the_reading_is_absent_and_the_state_is_the_same_without_the_switch() -> None:
    off, again = _batch(None), _batch(None)
    assert JaxEngagement(["rifle"]).trace_key() == JaxEngagement(["rifle"], health_noise=None).trace_key()
    assert JaxEngagement(["rifle"]).trace_key() != JaxEngagement(["rifle"], health_noise=HealthNoise()).trace_key()
    for _ in range(10):
        off.step()
        again.step()
    assert "health_belief" not in _own(off)
    assert "health_estimate" not in off.state
    assert np.array_equal(np.asarray(off.state["positions"]), np.asarray(again.state["positions"]))
