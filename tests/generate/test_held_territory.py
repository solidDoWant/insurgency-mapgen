"""Defender spawns stay out of the ground the attackers already hold."""

import copy
from typing import Any

import pytest

from mapgen.generate.solvers import solve
from mapgen.spec import parse_spec
from mapgen.spec.lint import lint_data, lint_spec
from tests.generate.held_territory_plans import PLAN_A, PLAN_B

PLANS = [
    pytest.param(PLAN_A, "spawn_yard", {"beyond_room", "beyond_room_hall_a", "beyond_room_hall_b"}, id="barracks"),
    pytest.param(PLAN_B, "entry_yard", {"beyond_room", "beyond_room_hall_a", "beyond_room_hall_b"}, id="yard"),
]


def held_ids(data: dict[str, Any]) -> set[tuple[str, ...]]:
    return {f.ids for f in lint_data(data) if f.code == "defender-spawn-in-held-territory"}


@pytest.mark.parametrize(("plan", "area", "beyond"), PLANS)
def test_final_stage_defenders_in_the_attackers_first_spawn_are_reported(
    plan: dict[str, Any], area: str, beyond: set[str]
) -> None:
    assert ("s3", area) in held_ids(copy.deepcopy(plan))


@pytest.mark.parametrize(("plan", "area", "beyond"), PLANS)
def test_solver_moves_final_stage_defenders_beyond_the_objective(
    plan: dict[str, Any], area: str, beyond: set[str]
) -> None:
    spec, findings = parse_spec(copy.deepcopy(plan))
    assert spec is not None, findings
    fixed, _ = solve(spec)
    stage = next(s for s in fixed.stages if s.id == "s3")
    assert stage.defenders is not None
    assert stage.defenders.area in beyond
    assert "defender-spawn-in-held-territory" not in {f.code for f in lint_spec(fixed)}


@pytest.mark.parametrize(("plan", "area", "beyond"), PLANS)
def test_defenders_outside_held_territory_get_no_finding(plan: dict[str, Any], area: str, beyond: set[str]) -> None:
    data = copy.deepcopy(plan)
    spec, _ = parse_spec(copy.deepcopy(plan))
    assert spec is not None
    fixed, _ = solve(spec)
    assert held_ids(fixed.model_dump(mode="json")) == set()
    assert held_ids(data) != set()
    for stage in data["stages"]:
        stage["defenders"]["area"] = "beyond_room"
    assert held_ids(data) == set()
