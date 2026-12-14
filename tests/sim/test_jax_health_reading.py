"""The health a player knows it has: full, with only the seconds since the last hit (the flash) as a sign."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim.core import TICK, AgentSpec
from mapgen.sim.jaxbatch import NO_HIT_AGO, JaxBatch, JaxEngagement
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


def test_two_hits_of_different_size_give_the_same_reading() -> None:
    small, large = _batch(HealthNoise()), _batch(HealthNoise())
    for batch in (small, large):
        batch.step()
    _hit(small, 95.0)
    _hit(large, 50.0)
    small.step()
    large.step()
    for name in ("health_estimate",):
        assert np.array_equal(np.asarray(small.state[name]), np.asarray(large.state[name]))
    assert np.array_equal(_own(small)["health_age"], _own(large)["health_age"])
    assert np.all(_own(small)["health_age"][:, 0] == TICK)


def test_health_alone_changes_nothing_between_hits() -> None:
    batch = _batch(HealthNoise())
    batch.step()
    before = {k: v.copy() for k, v in _own(batch).items() if k.startswith("health_")}
    assert np.all(np.asarray(batch.state["health_estimate"]) == 100.0)
    assert np.all(before["health_age"] == NO_HIT_AGO)
    batch.step()
    assert np.all(np.asarray(batch.state["health_estimate"]) == 100.0)
    assert np.all(_own(batch)["health_age"] == NO_HIT_AGO)


def test_the_hit_age_counts_on_after_the_hit_and_a_new_life_clears_it() -> None:
    batch = _batch(HealthNoise())
    batch.step()
    _hit(batch, 70.0)
    for _ in range(5):
        batch.step()
    assert np.allclose(_own(batch)["health_age"][:, 0], 5 * TICK)
    _hit(batch, 100.0)
    batch.step()
    assert np.all(_own(batch)["health_age"][:, 0] == NO_HIT_AGO)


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
