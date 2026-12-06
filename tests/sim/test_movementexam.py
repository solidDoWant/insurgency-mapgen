"""The movement exam: terrain kinds of routes, per-kind scores and the pass rule."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import movementexam
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, scripted_policy
from mapgen.sim.regions import Region

TRAINING = Level0Config(episode_seconds=5.0)
SEED = 3


def _line(name: str, rises: list[float], kind: str = "walk") -> Region:
    """Six areas 100 units apart in a line; area i+1 is `rises[i]` higher than area i."""
    z = np.concatenate([[0.0], np.cumsum(rises)])
    centers = np.array([[100.0 * i, 0.0, z[i]] for i in range(len(z))], np.float32)
    n = len(z)
    neighbors = tuple(tuple(j for j in (i - 1, i + 1) if 0 <= j < n) for i in range(n))
    kinds = {(i, i + 1): kind for i in range(n - 1)} | {(i + 1, i): kind for i in range(n - 1)}
    return Region(name, 0, tuple(range(n)), centers, neighbors, np.ones((n, n), np.bool_), kinds)


def _maps() -> tuple[Region, ...]:
    return (
        _line("flat", [0.0] * 5),
        _line("slope", [10.0] * 5),
        _line("stairs", [60.0] * 5),
        _line("ladder", [120.0] * 5, "ladder"),
        _line("drop", [-120.0] * 5, "drop"),
    )


def _stands_still(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_policy(obs, key)._replace(has_move_point=jnp.zeros_like(obs.time, dtype=jnp.bool_))


def _never_climbs(obs: Observation, key: jax.Array) -> IntentArrays:
    """The scripted mover, but it stops when the next waypoint is more than a slope step above it."""
    action = scripted_policy(obs, key)
    flat = (obs.waypoint[:, 2] - obs.position[:, 2]) < 30.0
    return action._replace(has_move_point=action.has_move_point & flat)


def _sit(policy: object) -> dict[str, float]:
    return movementexam.sit(policy, TRAINING, SEED, _maps())  # type: ignore[arg-type]


def test_each_edge_kind_gives_its_terrain_kind() -> None:
    assert movementexam.edge_terrain("walk", 0.0, 100.0) == "flat"
    assert movementexam.edge_terrain("walk", 20.0, 100.0) == "slope"
    assert movementexam.edge_terrain("walk", 60.0, 100.0) == "stairs"
    assert movementexam.edge_terrain("walk", -60.0, 100.0) == "stairs"
    assert movementexam.edge_terrain("jump", 0.0, 100.0) == "stairs"
    assert movementexam.edge_terrain("ladder", 0.0, 10.0) == "ladder"
    assert movementexam.edge_terrain("drop", -90.0, 10.0) == "drop"


def test_a_route_takes_the_hardest_kind_on_it() -> None:
    region = _line("mixed", [0.0, 60.0, 10.0])
    assert movementexam.route_terrain(region, [0, 1]) == "flat"
    assert movementexam.route_terrain(region, [0, 1, 2, 3]) == "stairs"
    assert movementexam.route_terrain(region, [2, 3]) == "slope"


def test_the_exam_has_episodes_of_every_terrain_kind() -> None:
    scores = _sit(scripted_policy)
    for kind in movementexam.TERRAIN_KINDS:
        assert scores[f"episodes_{kind}"] >= movementexam.MIN_EPISODES


def test_the_exam_is_the_same_bytes_for_a_seed() -> None:
    assert _sit(scripted_policy) == _sit(scripted_policy)


def test_a_mover_that_follows_the_route_passes_against_the_scripted_mover() -> None:
    def follows(obs: Observation, key: jax.Array) -> IntentArrays:
        return scripted_policy(obs, key)._replace(move_point=obs.waypoint)

    assert movementexam.verdict_all(_sit(follows), _sit(scripted_policy))


def test_a_mover_that_never_climbs_fails_on_the_climbing_kinds() -> None:
    verdict = movementexam.passes(_sit(_never_climbs), _sit(scripted_policy))
    assert verdict["flat"]
    assert not all(verdict[k] for k in ("stairs", "ladder"))
    assert not movementexam.verdict_all(_sit(_never_climbs), _sit(scripted_policy))


def test_a_mover_that_stands_still_fails_every_kind() -> None:
    scripted = _sit(scripted_policy)
    assert scripted["reach_rate_flat"] > 0.5
    verdict = movementexam.passes(_sit(_stands_still), scripted)
    assert not any(verdict.values())


def test_a_kind_with_too_few_episodes_is_not_passed() -> None:
    scores = {f"episodes_{k}": 0.0 for k in movementexam.TERRAIN_KINDS}
    assert not any(movementexam.passes(scores, scores).values())


def _scores(reach: float, time: float, fall: float) -> dict[str, float]:
    return {
        key: value
        for k in movementexam.TERRAIN_KINDS
        for key, value in (
            (f"episodes_{k}", 10.0),
            (f"reach_rate_{k}", reach),
            (f"time_{k}", time),
            (f"fall_rate_{k}", fall),
        )
    }


def test_the_pass_rule_margins_hold_at_the_edge_and_fail_just_past_it() -> None:
    base = _scores(0.8, 3.0, 0.1)
    assert movementexam.verdict_all(_scores(0.75, 3.25, 0.15), base)
    assert not movementexam.verdict_all(_scores(0.7, 3.0, 0.1), base)
    assert not movementexam.verdict_all(_scores(0.8, 3.3, 0.1), base)
    assert not movementexam.verdict_all(_scores(0.8, 3.0, 0.2), base)
