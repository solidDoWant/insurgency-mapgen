"""A rollout of a scripted policy runs as one compiled scan and plays what the step-by-step loop plays."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from mapgen.sim import level0env
from mapgen.sim.level0env import Level0Config, rollout, scripted_policy

CONFIG = Level0Config(batch=4, episode_seconds=0.5, map_seeds=2)


def _wrapped(obs: Any, key: Any) -> Any:
    return scripted_policy(obs, key)


def _leaves(played: object) -> list[np.ndarray]:
    return [np.asarray(x) for x in jax.tree.leaves(played)]


def test_scanned_rollout_matches_the_step_by_step_loop() -> None:
    def unscanned(obs, key):  # type: ignore[no-untyped-def]
        return scripted_policy(obs, key)  # a new function: not in the scan set, so it takes the loop

    scanned = _leaves(rollout(jax.random.key(3), CONFIG, scripted_policy))
    looped = _leaves(rollout(jax.random.key(3), CONFIG, unscanned))
    assert len(scanned) == len(looped)
    for a, b in zip(scanned, looped, strict=True):
        assert a.shape == b.shape
        np.testing.assert_allclose(a.astype(np.float64), b.astype(np.float64), rtol=1e-6, atol=1e-4)


def test_scanned_rollout_is_byte_identical_across_runs() -> None:
    first = _leaves(rollout(jax.random.key(5), CONFIG, scripted_policy))
    second = _leaves(rollout(jax.random.key(5), CONFIG, scripted_policy))
    assert all(a.tobytes() == b.tobytes() for a, b in zip(first, second, strict=True))


def test_scripted_rollout_compiles_one_scan_and_a_custom_policy_does_not() -> None:
    scan: Any = level0env._scan_steps
    scan.clear_cache()
    rollout(jax.random.key(1), CONFIG, _wrapped)
    assert scan._cache_size() == 0
    rollout(jax.random.key(1), CONFIG, scripted_policy)
    assert scan._cache_size() == 1
