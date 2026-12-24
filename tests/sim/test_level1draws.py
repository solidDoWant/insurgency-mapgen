"""The draws of level 1's memory and perception (`mapgen.sim.level1draws`): they have the distributions that the NumPy
streams had before them (standard normals and uniforms on [0, 1)), and a round's draws do not depend on how many rounds
play beside it."""

from __future__ import annotations

from statistics import NormalDist
from typing import Any

import numpy as np
import pytest

from mapgen.sim import level1draws

SEED = 7
ROUNDS = 64
AGENTS = 32
TICKS = range(0, 640, 64)
SHARES = 10
# Standard errors that a figure may be off by: one of the ~100 figures here misses this once in 20,000 seeds.
SIGMAS = 5.0


def _normals(rounds: int, tick: int) -> dict[str, Any]:
    keys = level1draws.round_keys(SEED, rounds)
    record = level1draws.record_draws(keys, tick, tick // 64, agents=AGENTS)
    return {
        # Between two looks, where the value is a mix of two draws.
        "slow": level1draws.slow_errors(keys, tick + 17, team=2, shape=(AGENTS, AGENTS, 3), look_ticks=64),
        "call error": level1draws.call_draws(keys, tick, agents=AGENTS)[:, 2:5],
        "spoken": record.spoken,
        "seen": record.seen,
    }


def _uniforms(rounds: int, tick: int) -> dict[str, Any]:
    keys = level1draws.round_keys(SEED, rounds)
    record = level1draws.record_draws(keys, tick, tick // 64, agents=AGENTS)
    call = level1draws.call_draws(keys, tick, agents=AGENTS)
    return {
        "call chance": call[:, 0],
        "call delay": call[:, 1],
        "mark chance": call[:, 5],
        "glance": record.glance,
        "tracker": level1draws.tracker_draws(keys, tick, team=2, shape=(AGENTS, AGENTS)),
    }


def _many(draws: Any, name: str) -> np.ndarray[Any, Any]:
    return np.concatenate([np.asarray(draws(ROUNDS, tick)[name], np.float64).ravel() for tick in TICKS])


def _check(
    values: np.ndarray[Any, Any], mean: float, variance: float, spread_of_square: float, edges: list[float]
) -> None:
    """The mean, the variance and the share of each of the `SHARES` equally likely parts, within `SIGMAS` standard
    errors of a sample of this size."""
    n = values.size
    assert n > 10_000
    assert abs(values.mean() - mean) < SIGMAS * np.sqrt(variance / n)
    assert abs(((values - mean) ** 2).mean() - variance) < SIGMAS * np.sqrt(spread_of_square / n)
    shares = np.bincount(np.searchsorted(edges, values, side="right"), minlength=SHARES) / n
    p = 1.0 / SHARES
    assert np.abs(shares - p).max() < SIGMAS * np.sqrt(p * (1 - p) / n), shares


@pytest.mark.parametrize("name", ["slow", "call error", "spoken", "seen"])
def test_the_errors_are_standard_normals(name: str) -> None:
    edges = [NormalDist().inv_cdf(k / SHARES) for k in range(1, SHARES)]
    # A standard normal: E x^2 = 1 and Var x^2 = 2.
    for values in (_many(_normals, name), np.random.default_rng(SEED).standard_normal(1_000_000)):
        _check(values, 0.0, 1.0, 2.0, edges)


@pytest.mark.parametrize("name", ["call chance", "call delay", "mark chance", "glance", "tracker"])
def test_the_chances_are_uniform(name: str) -> None:
    edges = [k / SHARES for k in range(1, SHARES)]
    for values in (_many(_uniforms, name), np.random.default_rng(SEED).random(1_000_000)):
        assert values.min() >= 0.0
        assert values.max() < 1.0
        # A uniform on [0, 1): variance 1/12, and Var (x - 1/2)^2 = 1/180.
        _check(values, 0.5, 1 / 12, 1 / 180, edges)


@pytest.mark.parametrize("draws", [_normals, _uniforms])
def test_a_round_draws_the_same_beside_any_number_of_rounds(draws: Any) -> None:
    alone, few, many = (draws(rounds, 128) for rounds in (1, 3, 8))
    for name, value in alone.items():
        a, b, c = (np.asarray(x) for x in (value, few[name], many[name]))
        assert a.tobytes() == b[:1].tobytes() == c[:1].tobytes(), name
        assert b.tobytes() == c[:3].tobytes(), name
        # Two rounds do not draw the same.
        assert b[0].tobytes() != b[1].tobytes(), name
