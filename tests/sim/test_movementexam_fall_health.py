"""The movement exam reports the health a learner's falls cost on routes with a drop, and the rules judge it."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import movementexam
from mapgen.sim.curriculum import LEVEL0_MOVEMENT, movement_stage
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, scripted_policy
from mapgen.sim.map import SimEdge
from mapgen.sim.movementexam import DROP_CASES
from mapgen.sim.regions import RegionSource, region_around
from tests.sim.test_hullfall import PLATEAU, _ledge_yard
from tests.sim.test_movementexam import SEED, _line

CASE_RULES = tuple(f"fall_health_{case}" for case in DROP_CASES)

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")


def _drop_yard() -> RegionSource:
    """The ledge yard with its way down the plateau edge marked as a drop edge (and no edge back up)."""
    source = _ledge_yard(top=PLATEAU)
    nav = source.sim
    height = {a.id: a.center[2] for a in nav.areas}
    edges = tuple(
        SimEdge(e.source, e.target, e.distance, e.seconds, "drop" if height[e.source] > height[e.target] else e.kind)
        for e in nav.edges
        if height[e.source] >= height[e.target]
    )
    return RegionSource(replace(nav, edges=edges), source.mesh)


def _exam(policy: Any, seed: int = SEED) -> dict[str, float]:
    source = _drop_yard()
    region = region_around(source, 5)
    assert region is not None
    config = replace(Level0Config(batch=64, episode_seconds=9.0, falling=True), region_sources={"ledge_coop": source})
    return movementexam.scores(
        movementexam.play(policy, movementexam.exam_config(config, (region,), 64, holdout=False), seed)
    )


def _walks_off_the_ledge(obs: Observation, key: jax.Array) -> IntentArrays:
    """Heads for the ground 500 units ahead along x, whatever the route says."""
    action = scripted_policy(obs, key)
    point = obs.position.at[:, 0].add(500.0).at[:, 2].set(0.0)
    return action._replace(move_point=point, has_move_point=jnp.ones_like(action.has_move_point))


def _rule(scores: dict[str, float], scripted: dict[str, float], metric: str) -> dict[str, Any]:
    exam = {"holdout": {"policy": scores, "scripted": scripted, "spread": {}}}
    return next(r for r in movement_stage(falling=True).rule_results(exam, None) if r["metric"] == metric)


@pytest.mark.parametrize(
    ("rises", "kind", "case"),
    [
        ([-196.0] * 5, "drop", "safe_drop"),
        ([-197.0] * 5, "drop", "damaging_drop"),
        ([-323.0] * 5, "drop", "damaging_drop"),
        ([-324.0] * 5, "drop", None),
        ([0.0] * 5, "walk", None),
    ],
)
def test_a_route_is_sorted_by_the_biggest_drop_it_takes(rises: list[float], kind: str, case: str | None) -> None:
    assert movementexam.drop_case(_line("line", rises, kind), [0, 1, 2, 3]) == case


def test_a_route_that_passes_a_damaging_drop_without_taking_it_goes_around() -> None:
    region = _line("line", [0.0] * 5)
    region = replace(region, edge_kinds={**region.edge_kinds, (2, 3): "drop"})
    region.centers[2][2] = 250.0
    assert movementexam.drop_case(region, [0, 1, 2]) == "around_drop"
    assert movementexam.drop_case(region, [0, 1]) is None


def test_a_learner_that_keeps_to_a_route_around_a_damaging_drop_loses_no_fall_health() -> None:
    scores = _exam(scripted_policy)
    assert scores["episodes_fall_around_drop"] > 0
    assert scores["fall_health_around_drop"] == 0.0
    assert scores["fall_health"] == 0.0


def test_a_learner_that_walks_off_the_damaging_drop_the_route_goes_around_fails_the_rule() -> None:
    scripted, walker = _exam(scripted_policy), _exam(_walks_off_the_ledge)
    assert walker["fall_health_around_drop"] > 40.0
    result = _rule(walker, scripted, "fall_health_around_drop")
    assert result["status"] == "measured"
    assert result["ok"] is False
    assert _rule(scripted, scripted, "fall_health_around_drop")["ok"] is True


def test_the_fall_health_numbers_are_the_same_bytes_for_a_seed() -> None:
    assert _exam(_walks_off_the_ledge) == _exam(_walks_off_the_ledge)


def test_a_run_without_falling_has_no_numbers_by_drop_case() -> None:
    region = _line("drop", [-120.0] * 5, "drop")
    config = movementexam.exam_config(Level0Config(batch=16, episode_seconds=5.0), (region,), 16)
    scores = movementexam.scores(movementexam.play(scripted_policy, config, SEED))
    assert not [k for k in scores if k.startswith("episodes_fall_") or k.removeprefix("fall_health_") in DROP_CASES]
    assert np.isfinite(scores["reach_rate"])


def test_the_fall_health_rules_are_not_measured_without_falling_episodes() -> None:
    exam = {"holdout": {"policy": {"episodes_flat": 3.0}, "scripted": {}, "spread": {}}}
    results = [r for r in movement_stage(falling=True).rule_results(exam, None) if r["metric"] in CASE_RULES]
    assert [r["status"] for r in results] == ["not_measured"] * 3


def test_the_movement_stage_has_the_fall_health_rules_only_when_asked() -> None:
    names = [r.metric for r in movement_stage(falling=True).rules if r.metric in CASE_RULES]
    assert names == ["fall_health_safe_drop", "fall_health_around_drop", "fall_health_damaging_drop"]
    assert not [r for r in LEVEL0_MOVEMENT.rules if r.metric in CASE_RULES]
